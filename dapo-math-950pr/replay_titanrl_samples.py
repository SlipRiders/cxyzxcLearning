"""Replay the first 950PR rollout group through TitanRL's builder, batcher and loss."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder


def make_group(rows, prompt_ids, rewards):
    rollouts = []
    for row, reward in zip(rows, rewards, strict=True):
        ids = np.asarray(row["completion_token_ids"], dtype=np.int32)
        logprobs = np.asarray(row["completion_logprobs"], dtype=np.float32)
        if ids.size == 0 or ids.shape != logprobs.shape or not np.isfinite(logprobs).all():
            raise ValueError(f"Invalid token/logprob pair in rollout {row['rollout_id']}")

        turn_id = RolloutTurnID(
            group_id=row["group_id"], rollout_id=row["rollout_id"], turn_id=0
        )
        turn = RolloutTurn(
            rollout_id=turn_id,
            prompt_prefix_len=0,
            prompt_delta_token_ids=prompt_ids,
            completion_token_ids=ids,
            completion_logprobs=logprobs,
            min_policy_version=0,
            max_policy_version=0,
        )
        status = (
            RolloutStatus.TRUNCATED_LENGTH
            if len(ids) == row["max_new_tokens"]
            else RolloutStatus.COMPLETED
        )
        rollouts.append(
            Rollout(
                group_id=turn_id.group_id,
                rollout_id=turn_id.rollout_id,
                status=status,
                turns=[turn],
                reward=reward,
            )
        )

    group = RolloutGroup(group_id=rows[0]["group_id"], rollouts=rollouts)
    estimate = AdvantageEstimator.Config(should_std_normalize=False).build()
    for rollout, advantage in zip(rollouts, estimate(group), strict=True):
        rollout.advantage = advantage
    return group


def summarize_group(group, samples, prompt_len, *, drop_zero_std):
    advantages = {rollout.rollout_id: rollout.advantage for rollout in group.rollouts}
    counts = {}
    for sample in samples.training_samples:
        rollout_id = sample.rollout_id.rollout_id
        if sample.loss_mask[:prompt_len].any() or not sample.loss_mask[prompt_len:].all():
            raise RuntimeError(f"Unexpected loss mask in rollout {rollout_id}")
        if not np.all(sample.advantage[sample.loss_mask] == advantages[rollout_id]):
            raise RuntimeError(f"Advantage is misaligned in rollout {rollout_id}")
        valid = sample.loss_mask[1:] & np.isfinite(sample.logprobs[1:])
        counts[rollout_id] = int(valid.sum())

    dropped = next(
        (
            metric.value.value
            for metric in samples.metrics
            if metric.key == "training_sample_builder/num_groups_dropped_zero_std"
        ),
        0,
    )
    return {
        "rewards": [rollout.reward for rollout in group.rollouts],
        "advantages": list(advantages.values()),
        "drop_zero_std_reward_groups": drop_zero_std,
        "groups_dropped_zero_std": int(dropped),
        "training_samples": len(samples.training_samples),
        "effective_response_tokens_by_rollout": counts,
        "effective_response_tokens": sum(counts.values()),
    }


def inspect_target(samples, original, prompt_len):
    token_index = 8
    sample = next(s for s in samples.training_samples if s.rollout_id.rollout_id == 2)
    row = next(r for r in original if r["rollout_id"] == 2)
    sample_index = prompt_len + token_index
    prediction_index = sample_index - 1

    # Use the same slices as Batcher for the single-sample view of the prediction.
    input_ids = sample.token_ids[:-1]
    labels = sample.token_ids[1:]
    old_logprobs = sample.logprobs[1:]
    advantages = sample.advantage[1:]
    mask = sample.loss_mask[1:]
    label = int(labels[prediction_index])
    old_logprob = float(old_logprobs[prediction_index])
    advantage = float(advantages[prediction_index])
    if (
        label != row["completion_token_ids"][token_index]
        or not math.isclose(old_logprob, row["completion_logprobs"][token_index], abs_tol=1e-6)
        or advantage != row["advantage_mean_centered"]
        or not mask[prediction_index]
    ):
        raise RuntimeError("The watched token's label, old logprob, or advantage is misaligned")
    return {
        "rollout_id": 2,
        "answer_token_index": token_index,
        "sample_token_index": sample_index,
        "prediction_index_in_sample": prediction_index,
        "input_token_id": int(input_ids[prediction_index]),
        "label_token_id": label,
        "generator_logprob": old_logprob,
        "advantage": advantage,
        "loss_mask": bool(mask[prediction_index]),
    }


def pack_group(samples, temperature, pad_id):
    from torchtitan.rl.trainer.batcher import Batcher

    # Leave room for a few padding tokens so both real and padded positions can be checked.
    capacity = sum(len(sample.token_ids) - 1 for sample in samples.training_samples) + 8
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=capacity,
        max_context_length=capacity,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=pad_id,
        temperature=temperature,
    )
    batch, trainable = batcher.add_training_samples(training_sample_group=samples)
    if batch is None or not trainable:
        raise RuntimeError("The trainer step batch was not produced")
    [[[microbatch]]] = batch.microbatch_groups
    return microbatch, batch.global_loss_token_counts


def inspect_packed(microbatch, count, watched, prompt_len, sample_count):
    mask = microbatch.loss_mask
    positive = mask & (microbatch.advantages > 0)
    negative = mask & (microbatch.advantages < 0)
    masked_prompt = (~mask) & (~microbatch.padding_mask)
    if masked_prompt.sum().item() != sample_count * (prompt_len - 1):
        raise RuntimeError("Some packed prompt prediction targets are misaligned")
    if (microbatch.padding_mask & mask).any():
        raise RuntimeError("Padding entered the loss mask")
    match = (
        positive
        & (microbatch.positions == watched["prediction_index_in_sample"])
        & (microbatch.labels == watched["label_token_id"])
    )
    [packed_index] = match.nonzero(as_tuple=True)[0].tolist()
    if (
        microbatch.input[packed_index].item() != watched["input_token_id"]
        or microbatch.generator_logprobs[packed_index].item() != watched["generator_logprob"]
        or microbatch.advantages[packed_index].item() != watched["advantage"]
    ):
        raise RuntimeError("The watched token changed during packing")
    return {
        "effective_loss_tokens": int(count.reshape(-1)[0].item()),
        "positive_advantage_tokens": int(positive.sum()),
        "negative_advantage_tokens": int(negative.sum()),
        "masked_prompt_targets": int(masked_prompt.sum()),
        "masked_padding_targets": int(microbatch.padding_mask.sum()),
        "watched_token_packed_index": packed_index,
        "negative_token_packed_index": int(negative.nonzero(as_tuple=True)[0][0]),
    }


def run_loss_probe(microbatch, count, selected_indices, ratios):
    from torchtitan.rl.trainer.losses.dapo import DAPOLoss

    # A small uniform distribution over the packed labels gives a controlled current policy.
    vocab, labels = torch.unique(microbatch.labels, return_inverse=True)
    logits = torch.zeros((labels.numel(), vocab.numel()), requires_grad=True)
    reference = torch.full_like(microbatch.generator_logprobs, -math.log(vocab.numel()))
    # Give the selected tokens known ratios, independently of the recorded top-p distribution.
    for index, ratio in zip(selected_indices, ratios, strict=True):
        reference[index] -= math.log(ratio)
    loss_fn = DAPOLoss.Config(ratio_clip_low=0.2, ratio_clip_high=0.28).build()
    loss, metrics = loss_fn(
        logits,
        labels,
        count,
        generator_logprobs=reference,
        temperature=microbatch.temperature,
        advantages=microbatch.advantages,
        loss_mask=microbatch.loss_mask,
    )
    loss.backward()
    return {
        "loss": loss.item(),
        "ratio_mean": metrics["loss/ratio_mean"].item(),
        "ratio_clipped_fraction": metrics["loss/ratio_clipped_frac"].item(),
        "logits_grad_norm": logits.grad.norm().item(),
        "masked_logits_grad_norm": logits.grad[~microbatch.loss_mask].norm().item(),
        "selected_ratios": ratios,
        "selected_target_logit_gradients": [
            logits.grad[index, labels[index]].item() for index in selected_indices
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, default=Path("first_rollout_950pr.jsonl"))
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local Qwen tokenizer.json")
    args = parser.parse_args()
    with args.jsonl.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if (
        [row["rollout_id"] for row in rows] != [0, 1, 2, 3]
        or [row["reward"] for row in rows] != [0, 0, 1, 0]
        or len({(row["group_id"], row["prompt"]) for row in rows}) != 1
    ):
        parser.error("Expected the four original 950PR rollout rows in order")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prompt_ids = np.asarray(tokenizer.encode(rows[0]["prompt"]).ids, dtype=np.int32)
    if not prompt_ids.size:
        raise ValueError("The original prompt must tokenize to at least one token")
    pad_id = tokenizer.token_to_id("<|endoftext|>")
    if pad_id is None:
        raise ValueError("The Qwen tokenizer must contain <|endoftext|>")

    # Reuse the observed offline rescore while keeping the original token data fixed.
    original = make_group(rows, prompt_ids, [row["reward"] for row in rows])
    rescored = make_group(rows, prompt_ids, [1.0] * len(rows))
    default_builder = TrainingSampleBuilder.Config().build()
    unfiltered_builder = TrainingSampleBuilder.Config(drop_zero_std_reward_groups=False).build()
    original_samples = default_builder.build_from_group(rollout_group=original)
    filtered = default_builder.build_from_group(rollout_group=rescored)
    unfiltered = unfiltered_builder.build_from_group(rollout_group=rescored)

    watched = inspect_target(original_samples, rows, len(prompt_ids))
    microbatch, count = pack_group(original_samples, rows[0]["temperature"], pad_id)
    packed = inspect_packed(microbatch, count, watched, len(prompt_ids), len(rows))
    selected = [packed["watched_token_packed_index"], packed["negative_token_packed_index"]]
    zero_adv_microbatch, zero_adv_count = pack_group(unfiltered, rows[0]["temperature"], pad_id)
    result = {
        "prompt_tokens": len(prompt_ids),
        "original": summarize_group(original, original_samples, len(prompt_ids), drop_zero_std=True),
        "rescored": summarize_group(rescored, filtered, len(prompt_ids), drop_zero_std=True),
        "rescored_filter_off": summarize_group(rescored, unfiltered, len(prompt_ids), drop_zero_std=False),
        "watched_token": watched,
        "packed": packed,
        "controlled_dapo_loss": {
            "same_policy": run_loss_probe(microbatch, count, selected, [1.0, 1.0]),
            "two_clipped_tokens": run_loss_probe(microbatch, count, selected, [1.4, 0.7]),
            "zero_advantage": run_loss_probe(zero_adv_microbatch, zero_adv_count, [], []),
        },
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
