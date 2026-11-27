"""Update one Qwen output row, or load a published row and generate continuations."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import torch
from torch import nn


class OneRowHead(nn.Module):
    """Keep the original head frozen and replace one effective output row."""

    def __init__(self, base, token_id):
        super().__init__()
        self.base = base.requires_grad_(False)
        original_row = base.weight[token_id].detach().float().clone()
        self.register_buffer("original_row", original_row)
        self.row = nn.Parameter(original_row.clone())
        columns = torch.arange(base.out_features, device=base.weight.device)
        self.register_buffer("target_column", (columns == token_id).float())

    def update_logits(self, base_logits, hidden):
        delta = torch.matmul(hidden.float(), self.row - self.original_row)
        return base_logits.float() + delta.unsqueeze(-1) * self.target_column

    def forward(self, hidden):
        return self.update_logits(self.base(hidden), hidden)


def fixed_logprob(logits, kept, token_id, temperature):
    scaled = (logits / temperature).masked_fill(~kept, -torch.inf)
    return scaled.log_softmax(dim=-1)[token_id]


def one_step(head, hidden, base_logits, kept, token_id, old_logprob, advantage, temperature, lr,
             *, check_initial=True):
    optimizer = torch.optim.SGD([head.row], lr=lr, foreach=False)
    optimizer.zero_grad(set_to_none=True)
    row_before_step = head.row.detach().clone()
    before = fixed_logprob(head.update_logits(base_logits, hidden), kept, token_id, temperature)
    ratio = (before - old_logprob).exp()
    initial_ratio = ratio.item()
    if not math.isfinite(initial_ratio):
        raise RuntimeError(f"Non-finite ratio: {initial_ratio}")
    if check_initial and abs(initial_ratio - 1.0) > 0.05:
        raise SystemExit(f"Replay ratio {initial_ratio:.6f} is too far from 1; check the model and sampling settings.")

    loss = -torch.minimum(ratio * advantage, ratio.clamp(0.80, 1.28) * advantage)
    loss.backward()
    grad_norm = head.row.grad.norm().item()
    if not math.isfinite(grad_norm) or (check_initial and grad_norm == 0.0):
        raise RuntimeError(f"Unexpected gradient norm for this step: {grad_norm}")
    optimizer.step()

    with torch.no_grad():
        after_logits = head.update_logits(base_logits, hidden)
        after = fixed_logprob(after_logits, kept, token_id, temperature).item()
        step_weight_change = (head.row - row_before_step).norm().item()
        weight_change = (head.row - head.original_row).norm().item()
    if check_initial and (step_weight_change == 0.0 or (after - before.item()) * advantage <= 0.0):
        raise RuntimeError("The output row or selected token probability did not move as expected")
    return {
        "old_sampled_logprob": old_logprob,
        "logprob_before": before.item(),
        "logprob_after_fixed_top_p_support": after,
        "ratio_before": initial_ratio,
        "ratio_after_fixed_top_p_support": math.exp(after - old_logprob),
        "loss_before": loss.item(),
        "grad_norm": grad_norm,
        "weight_delta_l2": weight_change,
        "step_weight_delta_l2": step_weight_change,
        "target_logit_delta": (after_logits[token_id] - base_logits[token_id]).item(),
        "other_logits_unchanged": bool(torch.equal(after_logits[~head.target_column.bool()],
                                                  base_logits[~head.target_column.bool()])),
    }


def policy_context(row, prefix_ids, head, kept, token_id, token_index):
    initial = head.original_row.cpu().tolist()
    row_hash = hashlib.sha256(struct.pack(f"<{len(initial)}f", *initial)).hexdigest()
    return {
        "format": "one-row-policy-v1",
        "model": row["model"],
        "group_id": row["group_id"],
        "rollout_id": row["rollout_id"],
        "token_id": token_id,
        "token_index": token_index,
        "prefix_ids": prefix_ids,
        "temperature": row["temperature"],
        "top_p": row["top_p"],
        "fixed_support_ids": kept.nonzero(as_tuple=True)[0].cpu().tolist(),
        "original_row_sha256": row_hash,
    }


def publish_policy(path, context, head, version, before, after):
    payload = {
        **context,
        "policy_version": version,
        "trainer_logprob_before": before,
        "trainer_logprob_after": after,
        "updated_row": head.row.detach().cpu().tolist(),
    }
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8") as target:
        target.write(data + "\n")


def read_policy(path, context, head):
    with path.open(encoding="utf-8") as source:
        payload = json.load(source)
    for key, value in context.items():
        if payload.get(key) != value:
            raise SystemExit(f"Published row does not match the generator's {key}")
    updated = torch.tensor(payload["updated_row"], dtype=head.row.dtype, device=head.row.device)
    if updated.shape != head.row.shape or not torch.isfinite(updated).all().item():
        raise SystemExit("Published row has the wrong shape or a non-finite value")
    return payload, updated


@torch.no_grad()
def sample_suffixes(model, tokenizer, prefix, row, watched):
    seed = row["seed"]
    torch.manual_seed(seed)
    if prefix.device.type == "npu":
        torch.npu.manual_seed_all(seed)
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else (eos or [])
    if not eos_ids and tokenizer.eos_token_id is not None:
        eos_ids = [tokenizer.eos_token_id]
    pad = tokenizer.pad_token_id
    if pad is None and eos_ids:
        pad = eos_ids[0]
    output = model.generate(
        input_ids=prefix, attention_mask=torch.ones_like(prefix), do_sample=True,
        temperature=row["temperature"], top_p=row["top_p"], top_k=0,
        num_return_sequences=4, max_new_tokens=16, eos_token_id=eos_ids or None,
        pad_token_id=pad, return_dict_in_generate=True, output_scores=True,
    )
    generated = output.sequences[:, prefix.shape[1]:].cpu().tolist()
    first_scores = output.scores[0].float().log_softmax(dim=-1)
    first_watched_probs = first_scores[:, watched].exp().cpu().tolist()
    suffixes = []
    for index, ids in enumerate(generated):
        end = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), len(ids))
        ids = ids[:end]
        suffixes.append({
            "sample_id": index,
            "first_token_id": ids[0],
            "first_token_is_watched": ids[0] == watched,
            "suffix_token_ids": ids,
            "suffix": tokenizer.decode(ids, skip_special_tokens=True),
        })
    return first_watched_probs, suffixes


@torch.no_grad()
def replay_generation(path, context, model, tokenizer, prefix, row, head, hidden, base_logits, kept):
    payload, updated = read_policy(path, context, head)
    versioned = []
    for version, expected, weights in (
        (0, payload["trainer_logprob_before"], head.original_row),
        (payload["policy_version"], payload["trainer_logprob_after"], updated),
    ):
        head.row.copy_(weights)
        # Run the actual Generator head on the saved prefix representation.
        logits = head.update_logits(base_logits, hidden)
        actual = fixed_logprob(logits, kept, context["token_id"], row["temperature"]).item()
        if not math.isclose(actual, expected, abs_tol=1e-4):
            raise RuntimeError(f"Generator version {version} logprob {actual} != trainer reference {expected}")
        probs, samples = sample_suffixes(model, tokenizer, prefix, row, context["token_id"])
        versioned.append({
            "policy_version": version,
            "checkpoint_logprob_fixed_top_p_support": expected,
            "generator_logprob_fixed_top_p_support": actual,
            "generator_probability_fixed_top_p_support": math.exp(actual),
            "first_token_probability_dynamic_top_p_by_sample": probs,
            "samples": samples,
        })
    print(json.dumps({"prefix_tail": tokenizer.decode(context["prefix_ids"][-8:]),
                      "watched_token_id": context["token_id"],
                      "versions": versioned}, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, default=Path("first_rollout_950pr.jsonl"))
    parser.add_argument("--model", help="Local directory for the same checkpoint used in the rollout")
    parser.add_argument("--steps", type=int, choices=(1, 2), default=1,
                        help="Repeat the update with the same rollout and frozen reference")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", type=Path, help="Write the updated row with its policy version to a new JSON file")
    mode.add_argument("--generate-from", type=Path, help="Start a fresh Generator and compare versions 0 and the published row")
    args = parser.parse_args()
    if args.publish and args.publish.exists():
        parser.error(f"{args.publish} already exists; select a new file")
    if args.generate_from and args.steps != 1:
        parser.error("--steps applies to the update path")

    import torch_npu
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.generation.logits_process import TemperatureLogitsWarper, TopPLogitsWarper

    with args.jsonl.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    matches = [row for row in rows if row["group_id"] == 0 and row["rollout_id"] == 2]
    if len(matches) != 1 or len(matches[0]["completion_token_ids"]) <= 8:
        raise SystemExit("Expected group 0 / rollout 2 with at least 9 completion tokens from the original JSONL")
    row = matches[0]
    token_index = 8
    token_id = row["completion_token_ids"][token_index]
    advantage = row["advantage_mean_centered"]
    old_logprob = row["completion_logprobs"][token_index]
    if token_id != 92 or advantage != 0.75 or not math.isfinite(old_logprob):
        raise SystemExit("Expected the original mixed-reward rollout: token ID 92 and advantage +0.75")

    model_dir = str(Path(args.model).expanduser().resolve()) if args.model else snapshot_download(
        row["model"], local_files_only=True
    )
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device).eval().requires_grad_(False)
    prefix_ids = tokenizer(row["prompt"], return_tensors="pt").input_ids[0].tolist()
    prefix_ids += row["completion_token_ids"][:token_index]
    prefix = torch.tensor([prefix_ids], device=device, dtype=torch.long)
    head = OneRowHead(model.get_output_embeddings(), token_id)
    model.set_output_embeddings(head)

    with torch.no_grad():
        hidden_seq = model.model(
            input_ids=prefix, attention_mask=torch.ones_like(prefix), use_cache=False
        ).last_hidden_state
        hidden = hidden_seq[0, -1]
        base_logits = head.base(hidden_seq)[0, -1].float()
        # Reproduce rollout support at the starting weights, then keep it fixed for all steps.
        temperature = row["temperature"]
        scaled = TemperatureLogitsWarper(temperature)(prefix.cpu(), base_logits[None].cpu())
        filtered = TopPLogitsWarper(row["top_p"])(prefix.cpu(), scaled)
        kept = torch.isfinite(filtered[0]).to(device)
    if not kept[token_id].item() or kept.sum().item() < 2:
        raise SystemExit("Original top-p support must contain the selected token and at least one alternative")

    if args.publish or args.generate_from:
        context = policy_context(row, prefix_ids, head, kept, token_id, token_index)
    if args.generate_from:
        replay_generation(args.generate_from, context, model, tokenizer, prefix, row,
                          head, hidden, base_logits, kept)
        return

    result = one_step(head, hidden, base_logits, kept, token_id, old_logprob, advantage,
                      temperature, lr=0.0001)
    final_step = result
    if args.steps == 2:
        final_step = one_step(
            head, hidden, base_logits, kept, token_id, old_logprob, advantage, temperature,
            lr=0.0001, check_initial=False
        )
        result["second_step_same_reference"] = final_step
    if args.publish:
        publish_policy(args.publish, context, head, args.steps, result["logprob_before"],
                       final_step["logprob_after_fixed_top_p_support"])
        result["published_policy"] = str(args.publish)
        result["published_policy_version"] = args.steps
    print(json.dumps({
        "model": row["model"], "device": str(device), "rollout_id": 2, "token_index": token_index,
        "token_id": token_id, "decoded": tokenizer.decode([token_id]), "advantage": advantage,
        "trainable": [name for name, p in model.named_parameters() if p.requires_grad],
        "learning_rate": 0.0001, **result,
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
