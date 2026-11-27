#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${QWEN_DAPO_PYTHON:-}" ]]; then
  python_bin="$QWEN_DAPO_PYTHON"
elif [[ -x /workspace/.venv-dapo-smoke/bin/python ]]; then
  python_bin=/workspace/.venv-dapo-smoke/bin/python
else
  python_bin=python3
fi

export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$script_dir/upstream:$script_dir${PYTHONPATH:+:$PYTHONPATH}"
for wheel in "$script_dir"/wheels/*.whl; do
  if [[ -f "$wheel" ]]; then
    export PYTHONPATH="$wheel:$PYTHONPATH"
  fi
done

exec "$python_bin" -u "$script_dir/qwen3_group_step.py" --trainable all "$@"
