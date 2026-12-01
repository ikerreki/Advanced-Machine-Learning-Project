#!/usr/bin/env bash
# One-off setup on the GPU VM: Python venv with CUDA PyTorch, pinned packages,
# and pre-downloaded pretrained weights (ResNet18 ImageNet, DINOv2 ViT-B/14) under cache/.
# Usage (from the repo root on the VM): bash scripts/setup_vm.sh [cuda_tag, default cu126]
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_TAG=${1:-cu126}

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
pip install -r requirements.txt

export TORCH_HOME="$PWD/cache/torch" HF_HOME="$PWD/cache/hf"
python - <<'EOF'
from torchvision.models import resnet18, ResNet18_Weights
resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
from transformers import AutoModel
AutoModel.from_pretrained("facebook/dinov2-base")
print("weights cached")
EOF
