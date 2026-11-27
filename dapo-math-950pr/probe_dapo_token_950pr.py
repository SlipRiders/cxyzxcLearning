"""Inspect one sampled token and the scalar DAPO objective, without an optimizer."""

import argparse
import json
import math
from pathlib import Path


def dapo_terms(ratio, advantage):
    clipped_ratio = min(1.28, max(0.80, ratio))
    unclipped = ratio * advantage
    clipped = clipped_ratio * advantage
    return {
        "ratio": ratio,
        "clipped_ratio": clipped_ratio,
        "unclipped_surrogate": unclipped,
        "clipped_surrogate": clipped,
        "token_loss": -min(unclipped, clipped),
    }


def load_rollout(path, rollout_id, token_index):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    matches = [row for row in rows if row["rollout_id"] == rollout_id]
    if len(matches) != 1:
        raise SystemExit(f"Expected exactly one rollout with id {rollout_id}")
    row = matches[0]
    if row["backend"] != "transformers_torch_npu":
        raise SystemExit("This probe expects data from first_rollout_950pr.py")
    if not 0 <= token_index < len(row["completion_token_ids"]):
        raise SystemExit("--token-index is outside the recorded answer")
    if len(row["completion_token_ids"]) != len(row["completion_logprobs"]):
        raise SystemExit("Token IDs and logprobs are not aligned")
    return row


def resolve_local_model(model):
    model_dir = Path(model).expanduser()
    if model_dir.is_dir():
        return str(model_dir.resolve())
    if model_dir.is_absolute() or model.startswith((".", "~")):
        raise SystemExit(f"Model directory does not exist: {model_dir}")

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    # A Hub ID can trigger a tokenizer metadata request even with local_files_only=True.
    try:
        return snapshot_download(model, local_files_only=True)
    except LocalEntryNotFoundError:
        raise SystemExit(
            f"No cached snapshot found for {model}. "
            "Pass --model /path/to/model with the directory used for the rollout."
        ) from None


def recompute_logprobs(row, token_index, model_path):
    import torch
    import torch_npu
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.generation.logits_process import TemperatureLogitsWarper, TopPLogitsWarper

    if not torch_npu.npu.is_available():
        raise SystemExit("TorchNPU cannot see npu:0")
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device).eval()

    # The last prefix position predicts the selected token, so do not feed that token.
    prompt_ids = tokenizer(row["prompt"], return_tensors="pt").input_ids[0].tolist()
    context = prompt_ids + row["completion_token_ids"][:token_index]
    target_id = row["completion_token_ids"][token_index]
    prefix = torch.tensor([context], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids=prefix, attention_mask=torch.ones_like(prefix), use_cache=False)
        scores = logits.logits[:, -1, :].float().cpu()
        prefix_cpu = prefix.cpu()
        raw = scores.log_softmax(dim=-1)[0, target_id].item()
        tempered = TemperatureLogitsWarper(row["temperature"])(prefix_cpu, scores)
        tempered_logprob = tempered.log_softmax(dim=-1)[0, target_id].item()
        filtered = TopPLogitsWarper(row["top_p"])(prefix_cpu, tempered)
        matched = filtered.log_softmax(dim=-1)[0, target_id].item()
    return tokenizer.decode([target_id]), raw, tempered_logprob, matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, default=Path("first_rollout_950pr.jsonl"))
    parser.add_argument("--rollout-id", type=int, default=2)
    parser.add_argument("--token-index", type=int, default=8, help="Zero-based completion index")
    parser.add_argument("--model", help="Local snapshot directory, or a cached Hugging Face ID")
    args = parser.parse_args()
    row = load_rollout(args.jsonl, args.rollout_id, args.token_index)
    old_logprob = row["completion_logprobs"][args.token_index]
    advantage = row["advantage_mean_centered"]
    model_path = resolve_local_model(args.model or row["model"])
    print(f"local_model={model_path}", flush=True)
    decoded, raw, tempered, matched = recompute_logprobs(row, args.token_index, model_path)
    print(f"rollout={args.rollout_id} token_index={args.token_index} "
          f"token_id={row['completion_token_ids'][args.token_index]} decoded={decoded!r}")
    print(f"advantage={advantage:+.6f} old_sampled_logprob={old_logprob:.6f}")
    print(f"same_weights_raw_logprob={raw:.6f}")
    print(f"same_weights_temperature_only_logprob={tempered:.6f}")
    print(f"same_weights_temperature_and_top_p_logprob={matched:.6f}")
    if math.isfinite(matched) and math.isfinite(old_logprob):
        ratio = math.exp(matched - old_logprob)
        print("same_weights_replay", json.dumps(dapo_terms(ratio, advantage), sort_keys=True))
    else:
        print("The token fell outside replay top-p support, or a logprob was non-finite. "
              "Inspect sampling support before comparing ratios.")
    for ratio in (1.0, 1.2, 1.4):
        print("illustrative_ratio", json.dumps(dapo_terms(ratio, advantage), sort_keys=True))


if __name__ == "__main__":
    main()
