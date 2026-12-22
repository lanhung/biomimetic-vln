#!/usr/bin/env bash
set -euo pipefail

# Start local OpenAI-compatible multimodal VLM server using llama.cpp
# Usage: ./scripts/start_vlm_server.sh [qwen25|qwen3] [port]

MODEL_KEY="${1:-qwen25}"
PORT="${2:-8080}"
THREADS="${VLM_THREADS:-4}"
LLAMA_SERVER="${LLAMA_SERVER_BIN:-/home/antigravity/tools/llama_cpp/llama-b13598/llama-server}"
MODELS_ROOT="${MODELS_ROOT:-/home/antigravity/models}"

if [ "$MODEL_KEY" = "qwen25" ]; then
  MODEL_PATH="$MODELS_ROOT/qwen25-vl-3b/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
  MMPROJ_PATH="$MODELS_ROOT/qwen25-vl-3b/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
  ALIAS="qwen2.5-vl-3b-instruct"
elif [ "$MODEL_KEY" = "qwen3" ]; then
  MODEL_PATH="$MODELS_ROOT/qwen3-vl-2b/Qwen3-VL-2B-Instruct-Q8_0.gguf"
  MMPROJ_PATH="$MODELS_ROOT/qwen3-vl-2b/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf"
  ALIAS="qwen3-vl-2b-instruct"
else
  echo "Unknown model key: $MODEL_KEY (use qwen25 or qwen3)" >&2
  exit 1
fi

exec "$LLAMA_SERVER" \
  -m "$MODEL_PATH" \
  --mmproj "$MMPROJ_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -t "$THREADS" \
  -c 6144 \
  -np 1 \
  --cache-reuse 256 \
  --alias "$ALIAS"
