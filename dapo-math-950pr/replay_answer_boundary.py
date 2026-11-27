import json
import math
import sys
from pathlib import Path

from math_verify_pool import _last_boxed_expression, score_math_response

source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("first_rollout_950pr.jsonl")
with source.open(encoding="utf-8") as stream:
    rows = [json.loads(line) for line in stream if line.strip()]
assert len(rows) == 4
assert [(r['group_id'], r['rollout_id']) for r in rows] == [(0, 0), (0, 1), (0, 2), (0, 3)]

results = []
for row in rows:
    original = row['completion']
    prefix = original.partition('\n\nQuestion:')[0]
    gold = row['ground_truth']
    baseline = score_math_response(original, gold)
    assert baseline == row['reward'], f'Baseline mismatch for rollout {row["rollout_id"]}'
    results.append({
        'rollout': row['rollout_id'],
        'changed': prefix != original,
        'before_box': _last_boxed_expression(original),
        'after_box': _last_boxed_expression(prefix),
        'reward_before': baseline,
        'reward_after': score_math_response(prefix, gold),
    })

mean_before = sum(row['reward_before'] for row in results) / len(results)
mean_after = sum(row['reward_after'] for row in results) / len(results)
for source, result in zip(rows, results, strict=True):
    result['advantage_before'] = result['reward_before'] - mean_before
    assert math.isclose(result['advantage_before'], source['advantage_mean_centered'])
    result['advantage_after'] = result['reward_after'] - mean_after
print(json.dumps({'mean_before': mean_before, 'mean_after': mean_after, 'rollouts': results}, ensure_ascii=False, indent=2))
