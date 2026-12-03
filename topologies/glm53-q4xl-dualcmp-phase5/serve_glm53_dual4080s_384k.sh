#!/usr/bin/env bash
set -euo pipefail

# Alternate Dual RTX 4080 SUPER (32 GiB + 32 GiB) + Dual CMP 170HX (80 GiB + 80 GiB) template: 384K FP8 KV.
# Balances 393,216-token context with 620 dynamic cache slots (cut=38) and balanced 32 GiB backbone margins.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-}"
if [[ -z "${MODEL_PATH}" ]]; then
  echo "ERROR: Set MODEL_PATH to the first shard of GLM-5.3-UD-Q4_K_XL (*.gguf) before launching." >&2
  exit 1
fi

GPU_DEVICES="${GPU_DEVICES:-0,1,2,3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="${REPO_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${GPU_DEVICES}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

export FREETOKEN_GLM_DSA=1
export FREETOKEN_GLM_KV_FP8=1
export FLASHINFER_USE_CUDA_NORM=1
export FREETOKEN_KERNEL_CACHE_DIR="${FREETOKEN_KERNEL_CACHE_DIR:-/tmp/freetoken-glm53-kernel-cache}"
export TVM_FFI_CACHE_DIR="${TVM_FFI_CACHE_DIR:-/tmp/freetoken-glm53-tvm-cache}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export CUDA_MODULE_LOADING=LAZY
export MALLOC_ARENA_MAX=4
export LOG_PID=1

export FREETOKEN_CPU_MOE_HOT_WINDOW_MS=1000
export FREETOKEN_CPU_MOE_Q8K_AVX2=1
export FREETOKEN_CPU_MOE_TASK_TIMING=0
export FREETOKEN_GLM_IDX_WIDTH_BUCKETS="2048,16384,65536,131072"

export FREETOKEN_MOE_HYBRID_ASYNC=1
export FREETOKEN_MOE_HYBRID_ASYNC_IDLE=1
export FREETOKEN_MOE_HYBRID_ASYNC_IDLE_BLOCKS=0
export FREETOKEN_MOE_CPU_PREFILL_TOKENS=256
export FREETOKEN_MOE_NO_PREFILL_STAGING=1
export FREETOKEN_MOE_STATS_LOG_INTERVAL=32
export FREETOKEN_MOE_HYBRID_CONTROL="${FREETOKEN_MOE_HYBRID_CONTROL:-${SCRIPT_DIR}/hybrid-control-prod.conf}"

export FREETOKEN_GLM_PACKED_TOP=1
export FREETOKEN_GLM_PREFILL_BLOCK=2048
export FREETOKEN_GLM_EP_PREFILL_BLOCK=2048
export FREETOKEN_GLM_EP_PREFILL=1
export FREETOKEN_GLM_EP_PEER_COPY=relay
export FREETOKEN_GLM_EP_RELAY_THREADS=8
export FREETOKEN_GLM_EP_RELAY_CHUNK_MB=256
export FREETOKEN_GLM_EP_PREFETCH_ROWS=1024
export FREETOKEN_GLM_EP_PREFETCH_WAVES=2
export FREETOKEN_GLM_EP_CE_RELAY=1
export FREETOKEN_GLM_EP_CE_ROWS=16384
export FREETOKEN_GLM_EP_CE_ZERO_COPY=1
export FREETOKEN_GLM_EP_PREFETCH_AFTER_REDUCE_ROWS=0
export FREETOKEN_GLM_EP_OWNED_ROUTES=1
export FREETOKEN_GLM_EP_FUSED=1
export FREETOKEN_GLM_EP_EARLY_REDUCE=1
export FREETOKEN_GLM_SHARED_OVERLAP=1
export FREETOKEN_GLM_ROUTER_FP32=1
export FREETOKEN_GLM_ROUTER_FUSED=1
export FREETOKEN_HOST_BANK_MEMFD=1
export FREETOKEN_PREFILL_DEEP_CHUNK="16384:16384"
export FREETOKEN_GLM_EP_HPKT=1
export FREETOKEN_GLM_EP_HPKT_MIN_ROWS=257

export FREETOKEN_GLM_EP_RANK0_SHARE=0.50
export FREETOKEN_GLM_EP_HELPER_CE=1
export FREETOKEN_GLM_EP_EXPERT_PIPE=1

cd "${REPO_ROOT}"

exec "${PYTHON_BIN}" -m freetoken.cli serve \
  --model "${MODEL_PATH}" \
  --served-model-name GLM-5.3-Q4XL \
  --host "${HOST}" \
  --port "${PORT}" \
  --gpu "${GPU_DEVICES}" \
  --tp-size 4 \
  --disable-pynccl \
  --distributed-timeout 3600 \
  --glm-pipeline-parallel \
  --glm-pipeline-boundaries 38 \
  --glm-expert-ranks 2,3 \
  --glm-static-placement "${SCRIPT_DIR}/placement-q4xl-v3-mmq.json" \
  --max-running-requests 1 \
  --max-seq-len-override 393216 \
  --num-tokens 393216 \
  --max-prefill-length 16384 \
  --max-output-tokens 131072 \
  --moe-strategy hybrid \
  --moe-hybrid-max-fetch 1 \
  --moe-cache-sizes 330,290,0,0 \
  --moe-cache-scope unified \
  --disable-moe-prefill-overlap \
  --expert-load serial \
  --attention-backend dsa \
  --cuda-graph-max-bs 1 \
  --cache-type radix \
  --sampling-defaults none \
  --tool-call-parser auto \
  --reasoning-parser auto \
  --decode-log-interval 1 \
  --enable-cache-report
