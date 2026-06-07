#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

mkdir -p third_party models assets/fonts storage/uploads storage/outputs

if [ ! -d third_party/StoryDiffusion ]; then
  git clone https://github.com/HVision-NKU/StoryDiffusion.git third_party/StoryDiffusion
fi

if [ ! -f assets/fonts/NotoSansSC-Regular.otf ]; then
  curl -L \
    -o assets/fonts/NotoSansSC-Regular.otf \
    https://github.com/notofonts/noto-cjk/raw/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf
fi

python - <<'PY'
import os
from pathlib import Path

Path("models/voxcpm2").mkdir(parents=True, exist_ok=True)

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("huggingface_hub is not installed; install VoxCPM dependencies first.")
else:
    snapshot_download(
        repo_id=os.getenv("VOXCPM2_REPO_ID", "openbmb/VoxCPM2"),
        local_dir="models/voxcpm2",
        local_dir_use_symlinks=False,
    )
PY

echo "Setup complete. Configure LLM_API_KEY before running the API."
