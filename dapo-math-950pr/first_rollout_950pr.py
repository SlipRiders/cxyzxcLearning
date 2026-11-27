"""Generate one group on Ascend and score it with TitanRL's standalone math scorer."""

import argparse
import asyncio
import json
import math
from pathlib import Path

MODEL = 'Qwen/Qwen3-0.6B-Base'
QUESTION = 'What is 17 times 19?'
GROUND_TRUTH = '323'
PROMPT = (
    'Solve the problem. Write your final answer on its own line as Answer: \\boxed{...}.\n\n'
    'Question: What is 8 times 7?\nAnswer: \\boxed{56}\n\n'
    f'Question: {QUESTION}\n'
)
TEMPERATURE = 0.8
TOP_P = 0.95


def check_npu(torch, torch_npu):
    if not torch_npu.npu.is_available():
        raise SystemExit('TorchNPU cannot see an NPU. Check container device allocation and CANN.')
    device = torch.device('npu:0')
    torch_npu.npu.set_device(device)
    value = torch.tensor([2.0], device=device, requires_grad=True)
    value.square().sum().backward()
    if value.grad.item() != 4.0:
        raise RuntimeError('Unexpected NPU backward result')
    print(f'torch={torch.__version__} torch_npu={torch_npu.__version__} device={device}')
    print(f'NPU backward OK: {torch_npu.npu.get_device_name(0)} grad={value.grad.item()}')
    return device


def trim_after_eos(token_ids, logprobs, eos_ids):
    for index, token in enumerate(token_ids):
        if token in eos_ids:
            return token_ids[:index + 1], logprobs[:index + 1]
    return token_ids, logprobs


def generate(args, torch, torch_npu, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    torch_npu.npu.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation='eager'
    ).to(device).eval()
    inputs = tokenizer(PROMPT, return_tensors='pt').to(device)
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else (eos or [])
    if not eos_ids and tokenizer.eos_token_id is not None:
        eos_ids = [tokenizer.eos_token_id]
    pad = tokenizer.pad_token_id
    if pad is None and eos_ids:
        pad = eos_ids[0]
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=0,
            num_return_sequences=args.samples,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_ids or None,
            pad_token_id=pad,
            return_dict_in_generate=True,
            output_scores=True,
        )
        logprobs = model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        ).cpu().tolist()
    new_tokens = outputs.sequences[:, inputs.input_ids.shape[1]:].cpu().tolist()
    if len(new_tokens) != args.samples:
        raise RuntimeError('Generator returned an unexpected number of samples')
    rows = []
    for token_ids, scores in zip(new_tokens, logprobs, strict=True):
        token_ids, scores = trim_after_eos(token_ids, scores, eos_ids)
        if not token_ids or len(token_ids) != len(scores) or not all(map(math.isfinite, scores)):
            raise RuntimeError('Token IDs and finite sampled logprobs must align')
        rows.append((token_ids, scores, tokenizer.decode(token_ids, skip_special_tokens=True)))
    return rows


async def score_rollouts(rows, args):
    from math_verify_pool import MathVerifyPool

    scorer = MathVerifyPool(num_processes=1, timeout_seconds=30.0)
    expected = await scorer.score(r'Answer: \boxed{323}', GROUND_TRUTH)
    incorrect = await scorer.score(r'Answer: \boxed{322}', GROUND_TRUTH)
    if (expected.status, expected.score, incorrect.status, incorrect.score) != ('scored', 1.0, 'scored', 0.0):
        raise RuntimeError(f'Math-Verify self-check failed: {expected!r}; {incorrect!r}')
    results = []
    for rollout_id, (token_ids, logprobs, answer) in enumerate(rows):
        result = await scorer.score(answer, GROUND_TRUTH)
        results.append({
            'backend': 'transformers_torch_npu',
            'model': args.model,
            'seed': args.seed,
            'temperature': TEMPERATURE,
            'top_p': TOP_P,
            'max_new_tokens': args.max_new_tokens,
            'group_id': 0,
            'rollout_id': rollout_id,
            'question': QUESTION,
            'prompt': PROMPT,
            'ground_truth': GROUND_TRUTH,
            'reward': result.score,
            'scorer_status': result.status,
            'completion': answer,
            'completion_token_ids': token_ids,
            'completion_logprobs': logprobs,
        })
    mean_reward = sum(row['reward'] for row in results) / len(results)
    for row in results:
        row['advantage_mean_centered'] = row['reward'] - mean_reward
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Check NPU forward/backward and exit')
    parser.add_argument('--model', default=MODEL, help='Hugging Face ID or local model directory')
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=96)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--output', type=Path, default=Path('first_rollout_950pr.jsonl'))
    args = parser.parse_args()
    if not (2 <= args.samples <= 16 and 1 <= args.max_new_tokens <= 512):
        parser.error('use 2–16 samples and 1–512 new tokens per sample')

    import torch
    import torch_npu

    device = check_npu(torch, torch_npu)
    if args.check_only:
        return
    if args.output.exists():
        raise SystemExit(f'{args.output} exists. Pass a fresh --output path to keep the previous run.')
    rows = asyncio.run(score_rollouts(generate(args, torch, torch_npu, device), args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(f"rollout={row['rollout_id']} tokens={len(row['completion_token_ids'])} "
                  f"reward={row['reward']:.1f} status={row['scorer_status']} "
                  f"advantage={row['advantage_mean_centered']:+.2f}")
    print(f'Wrote {len(rows)} samples to {args.output}')


if __name__ == '__main__':
    main()
