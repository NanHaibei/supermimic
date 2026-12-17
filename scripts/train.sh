#!/usr/bin/env bash
# Usage: scripts/train.sh [SuperMimic-GenCoord-G1|SuperMimic-MaxCoord-G1] [train options...]
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# 默认训练参数。SwanLab 实验名留空时跟随 run 名。
if [[ $# -eq 0 || "$1" == -* ]]; then
  set -- "SuperMimic-GenCoord-G1" "$@"
fi
set -- "$1" \
  --motion-file "$root/datasets/bones_filtered" \
  --runner.swanlab-project "supermimic" \
  --runner.swanlab-experiment-name "BONES-test" \
  --runner.run-name "exp01" \
  --num-envs 4096 \
  --runner.max-iterations 85001 \
  --runner.save-interval 2500 \
  "${@:2}"

work="$root/agent_ws/swanlab"
if [[ -d /outputs && "$root" == /workspace ]]; then
  work=/outputs
fi
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" XDG_CONFIG_HOME="$work/cache/config"
if [[ "$work" == /outputs ]]; then export XDG_CACHE_HOME=/outputs/.cache; fi
export UV_CACHE_DIR="$work/cache/uv" MPLCONFIGDIR="$work/cache/mpl"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export SUPERMIMIC_RUNS="$work/runs" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$SUPERMIMIC_RUNS"
if [[ -f /run/secrets/swanlab/.netrc ]]; then
  export SWANLAB_ROOT=/run/secrets/swanlab
else
  export SWANLAB_ROOT="$work/cache/swanlab"
fi

set -- "$root/src/supermimic/scripts/train.py" "$@"
if [[ "$work" == /outputs ]]; then
  exec python3 "$@"
fi
if [[ -x "$root/.venv/bin/python" && -f "$work/packages/swanlab/__init__.py" ]]; then
  export PYTHONPATH="$work/packages${PYTHONPATH:+:$PYTHONPATH}"
  exec "$root/.venv/bin/python" "$@"
fi
exec uv run --project "$root" --no-sync --with swanlab==0.10.3 python "$@"
