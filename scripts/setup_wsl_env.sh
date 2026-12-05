#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${AI_LANG_VENV:-$HOME/ai_lang_venv}"
UV_BIN="/root/.local/bin/uv"

if [ ! -x "$UV_BIN" ]; then
  if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
  else
    echo "ERROR: uv not found" >&2
    exit 1
  fi
fi

echo "[1/4] Creating venv at $VENV_DIR (Python 3.12)..."
if [ ! -d "$VENV_DIR" ]; then
  "$UV_BIN" venv "$VENV_DIR" --python 3.12
fi

PY="$VENV_DIR/bin/python"

echo "[2/4] Installing PyTorch with Blackwell sm_120 support..."
if ! "$UV_BIN" pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cu128; then
  echo "cu128 index failed; trying cu129..."
  if ! "$UV_BIN" pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cu129; then
    echo "cu129 index failed; trying default PyPI PyTorch..."
    "$UV_BIN" pip install --python "$PY" torch torchvision
  fi
fi

echo "[3/4] Installing core research dependencies..."
"$UV_BIN" pip install --python "$PY" \
  transformers accelerate peft bitsandbytes datasets \
  scipy numpy matplotlib seaborn pytest pyyaml tqdm \
  huggingface_hub einops scikit-learn flash-linear-attention

echo "[4/4] Verifying RTX 5080 (sm_120) BF16 matmul and HF model availability..."
"$PY" - <<'PYEOF'
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA not available!"
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print("device:", name, "capability:", cap)

a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
b = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
assert torch.isfinite(c).all(), "Non-finite BF16 matmul output!"
print("BF16 matmul smoke test PASSED! mean:", c.float().mean().item())

from huggingface_hub import HfApi
api = HfApi()
for repo in ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"]:
    try:
        info = api.model_info(repo)
        print(f"HF OK: {repo} (gated={info.gated})")
    except Exception as e:
        print(f"HF ERR: {repo} -> {e}")
PYEOF
