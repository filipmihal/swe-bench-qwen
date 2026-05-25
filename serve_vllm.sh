#!/usr/bin/env bash
#
# Serve Qwen/Qwen3.6-35B-A3B via vLLM. One-GPU, BF16, prefix-caching on,
# thinking + tool-calling parsers enabled. Tested on H200 NVL.
#
# Usage:
#   ./serve_vllm.sh                       # GPU 1, port 6068, defaults below
#   CUDA_VISIBLE_DEVICES=2 ./serve_vllm.sh
#   PORT=6069 ./serve_vllm.sh
#
# Prereqs:
#   - uv installed on host  (https://docs.astral.sh/uv/)
#   - NVIDIA driver + CUDA toolkit available
#   - .env has VLLM_API_KEY set

set -euo pipefail
cd "$(dirname "$0")"

# Load .env (chmod 600 recommended) — contains VLLM_API_KEY at minimum.
[[ -f .env ]] && set -a && source .env && set +a
: "${VLLM_API_KEY:?VLLM_API_KEY not set — fill in .env (cp .env.example .env first)}"


export VLLM_DEEP_GEMM_WARMUP=skip

export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-16}"
export MAX_JOBS="${MAX_JOBS:-16}"
export NVCC_THREADS="${NVCC_THREADS:-4}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-16}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

PORT="${PORT:-6068}"


exec nice -n 19 ionice -c 3 uv run --with 'vllm>=0.20' \
    vllm serve Qwen/Qwen3.6-35B-A3B \
    --host 0.0.0.0 --port "$PORT" \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 8 \
    --reasoning-parser qwen3 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --api-key "$VLLM_API_KEY"
