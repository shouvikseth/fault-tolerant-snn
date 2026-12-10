#!/usr/bin/env bash
# Full core study on SHD: download -> train -> 4 conditions x 5 seeds -> analysis.
# Usage: bash run_all.sh [--finetune]     (GPU recommended; CPU works, ~1-2 h total)
set -euo pipefail
python -m ftsnn.data_cli download --dir data/shd
[ -f runs/shd/model.pt ] || python -m ftsnn.train --data data/shd --out runs/shd
python -m ftsnn.experiment --run runs/shd --data data/shd --tag neuron_loss "$@"
python -m ftsnn.analysis runs/shd/neuron_loss
