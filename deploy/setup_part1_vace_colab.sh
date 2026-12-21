#!/usr/bin/env bash
# ==============================================================================
# Part 1 Action-Preserving Augmentation Setup (Pure Python — NO ComfyUI JSONs!)
# Target: Google Colab NVIDIA L4 (24 GB VRAM) / A100 (40/80 GB)
# Stack:  PyAV (AV1 decode) + SAM 2.1 Video Predictor + CIE-LAB + WanVACEPipeline
# ==============================================================================
set -euo pipefail

echo "=================================================================="
echo "  Part 1 Setup: SAM 2.1 + LAB Recolor + Diffusers WanVACEPipeline"
echo "=================================================================="

CKPT_DIR="${SAM2_CKPT_DIR:-/content/checkpoints}"
DATASET_DIR="${ALOHA_DATASET_DIR:-/content/data/aloha_static_screw_driver}"
mkdir -p "$CKPT_DIR" "$DATASET_DIR"

echo "[1/5] Checking GPU..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
    echo "ERROR: No NVIDIA GPU detected. Switch Colab Runtime -> GPU (L4)."
    exit 1
}

echo "[2/5] Installing Python dependencies (zero ComfyUI required)..."
pip install -q --upgrade pip
pip install -q --upgrade \
    "diffusers>=0.34.0" \
    "transformers>=4.49.0" \
    "accelerate>=1.4.0" \
    sentencepiece \
    ftfy \
    safetensors \
    "huggingface_hub[hf_transfer]" \
    av \
    opencv-python-headless \
    "imageio[ffmpeg]" \
    pyarrow \
    tqdm \
    pillow \
    numpy \
    scipy

echo "[3/5] Installing Meta SAM 2.1 (no-build-isolation safe fallback)..."
if ! python -c "import sam2" 2>/dev/null; then
    pip install -q --no-build-isolation "git+https://github.com/facebookresearch/sam2.git" || \
    pip install -q "git+https://github.com/facebookresearch/sam2.git"
fi

SAM2_CKPT="$CKPT_DIR/sam2.1_hiera_small.pt"
if [ ! -f "$SAM2_CKPT" ]; then
    echo "Downloading sam2.1_hiera_small.pt (~184 MB)..."
    wget -q --show-progress -O "$SAM2_CKPT" \
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"
else
    echo "SAM 2.1 checkpoint already exists: $SAM2_CKPT"
fi

echo "[4/5] Optional ALOHA dataset download (skips if already present)..."
if [ ! -f "$DATASET_DIR/meta/info.json" ]; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
    python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='lerobot/aloha_static_screw_driver',
    repo_type='dataset',
    local_dir='${DATASET_DIR}',
    ignore_patterns=['*.cache*'],
)
print('Dataset downloaded to ${DATASET_DIR}')
"
else
    echo "ALOHA dataset already present: $DATASET_DIR"
fi

echo "[5/5] Verifying imports & APIs..."
python -c "
import torch, av, cv2, diffusers, transformers, accelerate, sam2
from diffusers import WanVACEPipeline, AutoencoderKLWan
from sam2.build_sam import build_sam2_video_predictor
print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0), '| vram_gb:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
print('diffusers:', diffusers.__version__, '| WanVACEPipeline OK')
print('av:', av.__version__, '| cv2:', cv2.__version__, '| sam2 OK')
"

echo "=================================================================="
echo "  Setup Complete!"
echo "  Fast dry-run (0.00 px drift, PBR tabletop, ~20 sec):"
echo "    python scripts/augmentation/part1_pipeline.py \\"
echo "      --dataset_dir $DATASET_DIR \\"
echo "      --episodes 0 --profile wood_red --seg_backend sam2 \\"
echo "      --sam2_ckpt $SAM2_CKPT --bg_mode pbr_fast --stage all"
echo ""
echo "  Diffusion tabletop pass (Wan2.1-VACE-1.3B smoke test -> 14B):"
echo "    python scripts/augmentation/part1_pipeline.py \\"
echo "      --dataset_dir $DATASET_DIR \\"
echo "      --episodes 0 --profile wood_red --seg_backend sam2 \\"
echo "      --sam2_ckpt $SAM2_CKPT --bg_mode vace --vace_model 1.3b \\"
echo "      --views cam_high --stage augment verify"
echo "=================================================================="
