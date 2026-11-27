"""Sample one mixed-reward Qwen3 rollout group and take one TitanRL DAPO loss step."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from torchtitan.components.loss import compute_logprobs
from torchtitan.rl.trainer.losses.dapo import DAPOLoss
from transformers import AutoModelForCausalLM, AutoTokenizer

from first_rollout_950pr import GROUND_TRUTH, MODEL, PROMPT, QUESTION, TEMPERATURE, trim_after_eos


def score_group(answers):
    import math_verify_pool

    # The standalone scorer's process pool uses Linux prctl. A short-lived subprocess
    # lets the same scoring function run with a deadline on Linux and macOS.
    worker = r"""
import json
import sys

sys.path.insert(0, sys.argv[1])
from math_verify_pool import score_math_response

answers, gold = json.load(sys.stdin)
if score_math_response(r"Answer: \boxed{323}", gold) != 1.0:
    raise RuntimeError("Math-Verify failed its positive control")
if score_math_response(r"Answer: \boxed{322}", gold) != 0.0:
    raise RuntimeError("Math-Verify failed its negative control")
print(json.dumps([score_math_response(answer, gold) for answer in answers]))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", worker, str(Path(math_verify_pool.__file__).resolve().parent)],
            input=json.dumps([answers, GROUND_TRUTH]),
            text=True,
            capture_output=True,
            timeout=30,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr.strip()) from error
    return json.loads(result.stdout)


@torch.no_grad()
def sample_group(model, tokenizer, prompt, args, seed):
    torch.manual_seed(seed)
    if prompt.device.type == "npu":
        torch.npu.manual_seed_all(seed)
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else (eos or [])
    output = model.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        do_sample=True,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        num_return_sequences=args.samples,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=True,
        output_scores=True,
    )
    sampled_logprobs = model.compute_transition_scores(
        output.sequences, output.scores, normalize_logits=True
    )
    completions = []
    for ids, scores in zip(
        output.sequences[:, prompt.shape[1]:].tolist(), sampled_logprobs.tolist(), strict=True
    ):
        ids, scores = trim_after_eos(ids, scores, eos_ids)
        if not ids or len(ids) != len(scores) or not all(map(math.isfinite, scores)):
            raise RuntimeError("Generated tokens and sampling logprobs do not align")
        completions.append((ids, scores, tokenizer.decode(ids, skip_special_tokens=True)))
    rewards = score_group([text for _, _, text in completions])
    mean_reward = sum(rewards) / len(rewards)
    rows = [
        {
            "group_id": seed - args.seed,
            "rollout_id": index,
            "question": QUESTION,
            "prompt": PROMPT,
            "ground_truth": GROUND_TRUTH,
            "seed": seed,
            "temperature": args.temperature,
            "top_p": 1.0,
            "max_new_tokens": args.max_new_tokens,
            "reward": reward,
            "advantage_mean_centered": reward - mean_reward,
            "completion": text,
            "completion_token_ids": ids,
            "completion_logprobs": scores,
        }
        for index, ((ids, scores, text), reward) in enumerate(zip(completions, rewards, strict=True))
    ]
    return rows, rewards


def evaluate_group(model, prompt, rows, loss_fn, *, backward):
    token_count = sum(len(row["completion_token_ids"]) for row in rows)
    denominator = torch.tensor(token_count, device=prompt.device)
    results = []
    for row in rows:
        labels = torch.tensor(row["completion_token_ids"], device=prompt.device)
        old = torch.tensor(row["completion_logprobs"], device=prompt.device, dtype=torch.float32)
        temperature = torch.full_like(old, row["temperature"])
        advantage = torch.full_like(old, row["advantage_mean_centered"])
        # Feed the full causal context, then project only positions predicting response tokens.
        input_ids = torch.cat((prompt, labels[None, :-1]), dim=1)
        with torch.set_grad_enabled(backward):
            hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            logits = model.get_output_embeddings()(hidden[0, prompt.shape[1] - 1:]).float()
            loss, metrics = loss_fn(
                logits,
                labels,
                denominator,
                generator_logprobs=old,
                temperature=temperature,
                advantages=advantage,
                loss_mask=torch.ones_like(labels, dtype=torch.bool),
            )
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite DAPO loss for rollout {row['rollout_id']}")
            if backward:
                loss.backward()
        with torch.no_grad():
            current = compute_logprobs(
                logits.detach(), labels, vocab_parallel_group=None, temperature=temperature
            )
            delta = current - old
            results.append({
                "rollout_id": row["rollout_id"],
                "tokens": labels.numel(),
                "advantage": row["advantage_mean_centered"],
                "mean_logprob": current.mean().item(),
                "mean_ratio": delta.exp().mean().item(),
                "max_abs_logprob_diff": delta.abs().max().item(),
                "loss_contribution": loss.item(),
                "group_clipped_fraction_contribution": metrics["loss/ratio_clipped_frac"].item(),
            })
    return {
        "effective_tokens": token_count,
        "loss": sum(result["loss_contribution"] for result in results),
        "ratio_mean": sum(result["tokens"] * result["mean_ratio"] for result in results) / token_count,
        "ratio_clipped_fraction": sum(result["group_clipped_fraction_contribution"] for result in results),
        "max_abs_logprob_diff": max(result["max_abs_logprob_diff"] for result in results),
        "rollouts": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help=f"Local checkpoint directory; default: cached {MODEL}")
    parser.add_argument("--device", choices=("npu:0", "cpu"), default="npu:0")
    parser.add_argument("--check-only", action="store_true", help="Check local cache, scorer and DAPO backward")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--max-groups", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--trainable", choices=("last-block", "all"), default="last-block")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--output-dir", type=Path, help="New output directory; default: results/run.<id>")
    parser.add_argument("--save-update", action="store_true", help="Save the trainable parameters as safetensors")
    args = parser.parse_args()
    if not (2 <= args.samples <= 16 and 1 <= args.max_new_tokens <= 512 and args.max_groups >= 1):
        parser.error("Use 2–16 samples, 1–512 new tokens and at least one group attempt")
    if not all(math.isfinite(value) and value > 0 for value in (args.temperature, args.learning_rate)):
        parser.error("Temperature and learning rate must be finite and positive")
    if args.device == "npu:0":
        import torch_npu

        torch_npu.npu.set_device(torch.device(args.device))
    else:
        torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.model is None:
        try:
            model_path = snapshot_download(MODEL, local_files_only=True)
        except LocalEntryNotFoundError as error:
            raise SystemExit(f"{MODEL} was not found in the local HF cache. Pass --model /path/to/checkpoint.") from error
    else:
        model_path = str(args.model.resolve())
    checkpoint = Path(model_path)
    if not (checkpoint / "config.json").is_file():
        raise SystemExit(f"A local Qwen3 config.json was not found at {model_path}")
    if not any(path.is_file() for path in checkpoint.glob("model*.safetensors")):
        if not any(path.is_file() for path in checkpoint.glob("pytorch_model*.bin")):
            raise SystemExit(f"Model weights were not found at {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    loss_fn = DAPOLoss.Config(ratio_clip_low=0.20, ratio_clip_high=0.28).build()
    if args.check_only:
        logits = torch.zeros((2, 2), device=device, requires_grad=True)
        labels = torch.tensor([0, 1], device=device)
        loss, metrics = loss_fn(
            logits,
            labels,
            torch.tensor(2, device=device),
            generator_logprobs=torch.full((2,), -math.log(2), device=device),
            temperature=torch.full((2,), args.temperature, device=device),
            advantages=torch.tensor([1.0, -1.0], device=device),
            loss_mask=torch.ones(2, device=device, dtype=torch.bool),
        )
        loss.backward()
        grad_norm = logits.grad.norm().item()
        if not (math.isfinite(grad_norm) and grad_norm > 0):
            raise RuntimeError(f"DAPOLoss backward produced an unexpected norm: {grad_norm}")
        if score_group([r"Answer: \boxed{323}", r"Answer: \boxed{322}"]) != [1.0, 0.0]:
            raise RuntimeError("Math-Verify preflight failed")
        print(f"OK device={device} torch={torch.__version__} DAPOLoss ratio={metrics['loss/ratio_mean'].item():.6f}")
        print(f"Local checkpoint directory: {model_path}")
        return

    if args.output_dir is None:
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        args.output_dir = Path(mkdtemp(dir=results_dir, prefix="run."))
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    print(f"device={device} checkpoint={model_path} output_dir={args.output_dir}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).to(device).eval()
    prompt = torch.tensor([tokenizer(PROMPT).input_ids], device=device)

    attempts = []
    for seed in range(args.seed, args.seed + args.max_groups):
        rows, rewards = sample_group(model, tokenizer, prompt, args, seed)
        attempts.append({"seed": seed, "rewards": rewards})
        print(f"seed={seed} rewards={rewards}", flush=True)
        if len(set(rewards)) > 1:
            break
    else:
        raise RuntimeError("All attempted groups had zero reward variance; try another seed or temperature")

    with (args.output_dir / "rollout.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    if args.trainable == "last-block":
        model.requires_grad_(False)
        model.model.layers[-1].requires_grad_(True)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    witness = model.model.layers[-1].mlp.down_proj.weight
    witness_before = witness.detach().clone()
    optimizer = torch.optim.SGD(trainable.values(), lr=args.learning_rate, foreach=False)
    optimizer.zero_grad(set_to_none=True)
    before = evaluate_group(model, prompt, rows, loss_fn, backward=True)
    if before["max_abs_logprob_diff"] > 0.05:
        raise RuntimeError(f"Initial generator/trainer logprob mismatch: {before['max_abs_logprob_diff']:.4g}")

    param_grad_norm = torch.stack([
        parameter.grad.detach().norm() for parameter in trainable.values() if parameter.grad is not None
    ]).norm().item()
    if not math.isfinite(param_grad_norm) or param_grad_norm == 0:
        raise RuntimeError(f"Unexpected parameter gradient norm: {param_grad_norm}")
    print(f"effective_tokens={before['effective_tokens']} loss={before['loss']:.6f} grad_norm={param_grad_norm:.6f}", flush=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    witness_delta = (witness.detach() - witness_before).norm().item()
    if not math.isfinite(witness_delta) or witness_delta == 0:
        raise RuntimeError(f"The last-block down projection did not move: delta={witness_delta}")
    after = evaluate_group(model, prompt, rows, loss_fn, backward=False)
    result = {
        "checkpoint": model_path,
        "torch": torch.__version__,
        "device": str(device),
        "prompt_tokens": prompt.shape[1],
        "temperature": args.temperature,
        "top_p": 1.0,
        "attempts": attempts,
        "trainable": args.trainable,
        "trainable_parameters": sum(p.numel() for p in trainable.values()),
        "learning_rate": args.learning_rate,
        "optimizer_steps": 1,
        "parameter_grad_norm": param_grad_norm,
        "witness": f"model.layers.{len(model.model.layers) - 1}.mlp.down_proj.weight",
        "witness_weight_delta_l2": witness_delta,
        "before": before,
        "after_same_rollouts": after,
    }
    if args.save_update:
        from safetensors.torch import save_file

        update_path = args.output_dir / "updated_parameters.safetensors"
        save_file({name: parameter.detach().cpu().contiguous() for name, parameter in trainable.items()},
                  update_path, metadata={"scope": args.trainable, "model_type": "qwen3"})
        result["saved_parameters"] = str(update_path)
    summary = json.dumps(result, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
