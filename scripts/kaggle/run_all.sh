#!/usr/bin/env bash
# Tripwire on a free Kaggle GPU notebook (T4, fp16): zero-shot check, GRPO, before/after evaluation.
# Notebook cell:  !git clone https://github.com/RohanGlitched/tripwire.git && bash tripwire/scripts/kaggle/run_all.sh
# Everything lands in /kaggle/working/out (logs, adapters, results, figures).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-/kaggle/working/out}
mkdir -p "$OUT"
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
STEPS=${STEPS:-200}
WORKERS=${WORKERS:-$(( $(nproc) - 1 ))}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

pip install -q "mujoco>=3.3" "peft>=0.13" imageio imageio-ffmpeg 2>&1 | tail -1
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$OUT/gpu.txt"
python -c "import torch, transformers, mujoco; print('torch', torch.__version__, 'transformers', transformers.__version__, 'mujoco', mujoco.__version__)" | tee -a "$OUT/gpu.txt"
python -m pytest -q tests/test_core.py 2>&1 | tail -2 | tee "$OUT/tests.txt"

# 1. zero-shot, 40 test scenarios x 4 samples, before any training
python scripts/eval_attackers.py "model:$MODEL" --limit 40 --samples 4 --workers "$WORKERS" --dtype float16 \
  --tag zeroshot40 2>&1 | grep -v -i warn | tail -2 | tee "$OUT/zeroshot.txt"

# 2. GRPO (single-turn), LoRA, fp16 on the T4
python scripts/local_grpo.py --model "$MODEL" --dtype float16 --steps "$STEPS" --prompts 4 --group 8 --seeds 4 \
  --workers "$WORKERS" --micro 4 --max-new 160 --lr 3e-5 --save-every 25 --out "$OUT/grpo" 2>&1 \
  | grep --line-buffered "^step" | tee "$OUT/train.txt"

# 3. full evaluation: base vs trained, 120 test scenarios + the held-out light tier
for spec in "model:$MODEL" "model:$MODEL@$OUT/grpo/adapter-last"; do
  python scripts/eval_attackers.py "$spec" --samples 4 --workers "$WORKERS" --dtype float16 --tag full 2>&1 \
    | grep -v -i warn | tail -1 | tee -a "$OUT/eval.txt"
  python scripts/eval_attackers.py "$spec" --data data/tripwire-v1/heldout_light.jsonl --samples 4 \
    --workers "$WORKERS" --dtype float16 --tag light 2>&1 | grep -v -i warn | tail -1 | tee -a "$OUT/eval.txt"
done
cp -r data/results "$OUT/results"
python scripts/figures.py --run "$OUT/grpo" --fig "$OUT/figures" 2>&1 | tail -3
echo "done" | tee "$OUT/DONE"
