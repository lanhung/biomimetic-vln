#!/usr/bin/env bash
# Turnkey 11-scene Official R2R-CE Val-Unseen Downloader & Evaluator
#
# Prerequisites:
#   1. Sign Matterport3D Terms of Use at https://niessner.github.io/Matterport/
#      and email to matterport3d@googlegroups.com to receive your personal `download_mp.py`.
#   2. Export OPENROUTER_API_KEY="sk-or-..."
#
# Usage:
#   bash scripts/run_mp3d_val_unseen.sh /path/to/download_mp.py [max_episodes=100] [max_budget_usd=3.0]
#   (Or skip download if already extracted: bash scripts/run_mp3d_val_unseen.sh --skip-download [max_episodes] [max_budget])
set -euo pipefail

DOWNLOAD_MP="${1:-}"
MAX_EPISODES="${2:-100}"
MAX_BUDGET="${3:-3.0}"

SCENES_DIR="${MP3D_SCENES_DIR:-/home/antigravity/datasets/mp3d_val_unseen}"
VLNCE_GZ="${R2R_VAL_UNSEEN_GZ:-/home/antigravity/datasets/vlnce/R2R_VLNCE_v1-3/val_unseen/val_unseen.json.gz}"
PYTHON_BIN="${PYTHON_BIN:-/home/antigravity/envs/habitat/bin/python}"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="python3"

VAL_UNSEEN_SCANS=(
  2azQ1b91cZZ 8194nk5LbLH EU6Fwq7SyZv oLBMNvg9in8 pLe4wQe7qrG
  QUCTc6BB5sX TbHJrupSAjP X7HyMhZNoso x8F5xyUWy9e Z6MFQCViBuw zsNo4HB9uLZ
)

if [ -z "$DOWNLOAD_MP" ]; then
  echo "Usage: bash scripts/run_mp3d_val_unseen.sh /path/to/download_mp.py [max_episodes=100] [max_budget_usd=3.0]"
  exit 1
fi

if [ "$DOWNLOAD_MP" != "--skip-download" ]; then
  mkdir -p "$SCENES_DIR"
  echo "[1/3] Downloading the 11 official R2R-CE val_unseen Matterport3D Habitat scans (~2.2 GB)..."
  # Support Python 3 if python2 is absent by auto-patching urllib/raw_input in a temp copy
  DL_EXEC="$DOWNLOAD_MP"
  PY_DL="python2"
  if ! command -v python2 >/dev/null 2>&1; then
    PY_DL="python3"
    DL_EXEC="/tmp/download_mp_py3.py"
    "$PYTHON_BIN" - "$DOWNLOAD_MP" "$DL_EXEC" <<'PY'
import sys, re
src = open(sys.argv[1], "r", encoding="utf-8").read()
src = src.replace("import urllib\n", "import urllib.request as urllib\n")
src = src.replace("urllib.urlopen", "urllib.request.urlopen" if "import urllib.request as urllib" not in src else "urllib.urlopen")
src = src.replace("urllib.urlretrieve", "urllib.urlretrieve")
src = re.sub(r"\braw_input\b", "input", src)
src = re.sub(r"print\s+(['\"].*)", r"print(\1)", src)
open(sys.argv[2], "w", encoding="utf-8").write(src)
PY
  fi
  for SCAN in "${VAL_UNSEEN_SCANS[@]}"; do
    if [ -f "$SCENES_DIR/mp3d/$SCAN/$SCAN.glb" ] || [ -f "$SCENES_DIR/$SCAN/$SCAN.glb" ] || [ -f "$SCENES_DIR/v1/scans/$SCAN/habitat/$SCAN.glb" ]; then
      echo "  [cached] $SCAN"
      continue
    fi
    echo "  [downloading] $SCAN..."
    yes "" | "$PY_DL" "$DL_EXEC" --task habitat --id "$SCAN" -o "$SCENES_DIR"
  done
  # Unzip habitat bundles if download_mp.py left .zip archives
  find "$SCENES_DIR" -name "*.zip" -execdir unzip -oq {} \;
fi

if [ ! -f "$VLNCE_GZ" ]; then
  echo "[INFO] Downloading official R2R_VLNCE_v1-3.zip (3 MB)..."
  mkdir -p "$(dirname "$(dirname "$(dirname "$VLNCE_GZ")")")"
  "$PYTHON_BIN" -m gdown 1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm -O /tmp/R2R_VLNCE_v1-3.zip
  unzip -oq /tmp/R2R_VLNCE_v1-3.zip -d "$(dirname "$(dirname "$(dirname "$VLNCE_GZ")")")"
fi

echo "[2/3] Verifying all 11 val_unseen scenes via dry-run..."
PYTHONPATH=. "$PYTHON_BIN" scripts/run_r2r_ce_benchmark.py \
  --benchmark r2rce \
  --episodes-gz "$VLNCE_GZ" \
  --scenes-dir "$SCENES_DIR" \
  --models deepseek-v4.1-flash,glm-5.3-flash \
  --modes ours,baseline \
  --max-episodes "$MAX_EPISODES" \
  --output results/r2rce_val_unseen_${MAX_EPISODES}.json \
  --dry-run

echo "[3/3] Launching 11-scene official R2R-CE val_unseen benchmark..."
PYTHONPATH=. "$PYTHON_BIN" scripts/run_r2r_ce_benchmark.py \
  --benchmark r2rce \
  --episodes-gz "$VLNCE_GZ" \
  --scenes-dir "$SCENES_DIR" \
  --models deepseek-v4.1-flash,glm-5.3-flash \
  --modes ours,baseline \
  --max-episodes "$MAX_EPISODES" \
  --max-s2-calls 20 \
  --max-budget-usd "$MAX_BUDGET" \
  --output results/r2rce_val_unseen_${MAX_EPISODES}.json
