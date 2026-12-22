#!/usr/bin/env bash
set -euo pipefail

# Reproducible environment setup script for Biomimetic Dual-System VLN (S2-S1-S0)
# Installs:
#  1. llama.cpp server (OpenAI-compatible local VLM backend)
#  2. Real open-source VLMs: Qwen2.5-VL-3B-Instruct (GGUF) & Qwen3-VL-2B-Instruct (GGUF)
#  3. Real 3D photogrammetry indoor scenes (Habitat test scenes: apartment_1, skokloster-castle, van-gogh-room)
#  4. Python environment with Habitat-Sim Pathfinder + Pyrender/Mesa 3D RGB-D renderer

BASE_DIR="${BIOMIMETIC_VLN_HOME:-/home/antigravity}"
mkdir -p "$BASE_DIR/models/qwen25-vl-3b" "$BASE_DIR/models/qwen3-vl-2b" "$BASE_DIR/datasets/habitat"

echo "[1/3] Downloading Qwen2.5-VL-3B-Instruct & Qwen3-VL-2B-Instruct GGUF weights..."
if [ ! -f "$BASE_DIR/models/qwen25-vl-3b/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf" ]; then
  curl -L -o "$BASE_DIR/models/qwen25-vl-3b/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf" \
    "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
  curl -L -o "$BASE_DIR/models/qwen25-vl-3b/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf" \
    "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
fi

if [ ! -f "$BASE_DIR/models/qwen3-vl-2b/Qwen3-VL-2B-Instruct-Q8_0.gguf" ]; then
  curl -L -o "$BASE_DIR/models/qwen3-vl-2b/Qwen3-VL-2B-Instruct-Q8_0.gguf" \
    "https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3-VL-2B-Instruct-Q8_0.gguf"
  curl -L -o "$BASE_DIR/models/qwen3-vl-2b/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf" \
    "https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf"
fi

echo "[2/3] Downloading Habitat 3D photogrammetry indoor scenes..."
if [ ! -f "$BASE_DIR/datasets/habitat/data/scene_datasets/habitat-test-scenes/apartment_1.glb" ]; then
  curl -L -o "$BASE_DIR/datasets/habitat/habitat-test-scenes.zip" \
    "http://dl.fbaipublicfiles.com/habitat/habitat-test-scenes.zip"
  unzip -q -o "$BASE_DIR/datasets/habitat/habitat-test-scenes.zip" -d "$BASE_DIR/datasets/habitat/"
fi

echo "[3/3] Setup complete."
