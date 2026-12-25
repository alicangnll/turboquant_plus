#!/usr/bin/env bash
# ==============================================================================
# TÜBİTAK BİLGEM Bilge-9B-Talimat — TurboQuant+ Reference Inference Engine
# ==============================================================================
# Runs Bilge-9B (Qwen3-9B dense, 36L, 32Q/8KV, head_dim=128, 40K context,
# native Turkish `bilge` + `compat` BPE tokenizer & <tool_call> Jinja template)
# with optimal TurboQuant+ KV compression on macOS (Metal), Linux (CUDA/Vulkan/CPU).
#
# Usage:
#   ./scripts/run_bilge9b.sh [options]
#
# Options:
#   --mode server|cli|bench   Run OpenAI /v1 server (default), interactive CLI, or KV benchmark
#   --kv-mode dense|ultra|f16 KV policy:
#                               dense (default): f16 K / turbo4 V (fastest dense speed, ~50% KV savings)
#                               ultra          : turbo4 K / turbo3 V (low-VRAM 6-8 GB GPUs, ~78% KV savings)
#                               f16            : f16 K / f16 V (baseline reference)
#   --model PATH              Path to Bilge-9B GGUF file (auto-detected if omitted)
#   --quant Q4_K_M            Quant suffix when downloading (default: Q4_K_M)
#   --tokenizer compat|bilge  GGUF tokenizer variant when downloading (default: compat)
#   --ctx N                   Context length (default: 40960 for dense/ultra, 16384 for f16)
#   --host ADDR               Server bind address (default: 0.0.0.0)
#   --port PORT               Server port (default: 8080)
#   --ngl N                   GPU offload layers (default: 99)
#   --threads N               CPU threads (default: auto)
#   --rebuild                 Force reconfigure & rebuild of llama-cpp-turboquant
#   --prompt TEXT             Initial prompt for --mode cli
#   -h, --help                Show this help
# ==============================================================================

set -euo pipefail

if [[ "$(uname -s)" == "Darwin" ]]; then
    export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENGINE_DIR="${ROOT_DIR}/llama-cpp-turboquant"
BUILD_DIR="${ENGINE_DIR}/build"

MODE="server"
KV_MODE="dense"
MODEL_PATH="${BILGE_MODEL_PATH:-}"
QUANT="${BILGE_QUANT:-Q4_K_M}"
TOKENIZER_KIND="${BILGE_TOKENIZER_KIND:-compat}"
CTX_LEN=""
HOST="0.0.0.0"
PORT="8080"
NGL="99"
THREADS=""
REBUILD=0
CLI_PROMPT=""
HF_REPO="${BILGE_HF_REPO:-DenizDius/Bilge-9B-Talimat-GGUF}"

usage() {
    sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)      MODE="$2"; shift 2 ;;
        --kv-mode)   KV_MODE="$2"; shift 2 ;;
        --model)     MODEL_PATH="$2"; shift 2 ;;
        --quant)     QUANT="$2"; shift 2 ;;
        --tokenizer) TOKENIZER_KIND="$2"; shift 2 ;;
        --ctx)       CTX_LEN="$2"; shift 2 ;;
        --host)      HOST="$2"; shift 2 ;;
        --port)      PORT="$2"; shift 2 ;;
        --ngl)       NGL="$2"; shift 2 ;;
        --threads)   THREADS="$2"; shift 2 ;;
        --rebuild)   REBUILD=1; shift ;;
        --prompt)    CLI_PROMPT="$2"; shift 2 ;;
        -h|--help)   usage; exit 0 ;;
        *)           echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

case "${KV_MODE}" in
    dense)
        CACHE_K="f16"
        CACHE_V="turbo4"
        DEFAULT_CTX="40960"
        ;;
    ultra)
        CACHE_K="turbo4"
        CACHE_V="turbo3"
        DEFAULT_CTX="40960"
        ;;
    f16|baseline)
        CACHE_K="f16"
        CACHE_V="f16"
        DEFAULT_CTX="16384"
        ;;
    *)
        echo "Error: invalid --kv-mode '${KV_MODE}' (expected: dense | ultra | f16)" >&2
        exit 1
        ;;
esac

CTX_LEN="${CTX_LEN:-${DEFAULT_CTX}}"

if [[ -z "${THREADS}" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
        THREADS="$(sysctl -n hw.perflevel0.logicalcpu 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
    else
        THREADS="$(nproc 2>/dev/null || echo 4)"
    fi
fi

# ------------------------------------------------------------------------------
# 1. Locate or build TurboQuant+ engine binaries
# ------------------------------------------------------------------------------
detect_cmake_flags() {
    local os
    os="$(uname -s)"
    if [[ "${os}" == "Darwin" ]]; then
        CMAKE_BACKEND_ARGS=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF)
    elif command -v nvidia-smi >/dev/null 2>&1; then
        CMAKE_BACKEND_ARGS=(-DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DGGML_OPENMP=ON)
    elif command -v vulkaninfo >/dev/null 2>&1 || [[ -e /dev/dri/renderD128 ]]; then
        CMAKE_BACKEND_ARGS=(-DGGML_VULKAN=ON -DGGML_OPENMP=ON)
    else
        CMAKE_BACKEND_ARGS=(-DGGML_OPENMP=ON)
    fi
}

case "${MODE}" in
    server) TARGET_BIN="llama-server" ;;
    cli)    TARGET_BIN="llama-cli" ;;
    bench)  TARGET_BIN="llama-bench" ;;
    *)      echo "Error: invalid --mode '${MODE}' (expected: server | cli | bench)" >&2; exit 1 ;;
esac

BIN_PATH="${BUILD_DIR}/bin/${TARGET_BIN}"
if [[ "${REBUILD}" -eq 1 || ! -x "${BIN_PATH}" ]]; then
    echo ">>> Building TurboQuant+ engine (${TARGET_BIN})..."
    detect_cmake_flags
    GEN_ARGS=()
    if command -v ninja >/dev/null 2>&1; then
        GEN_ARGS=(-G Ninja)
    fi
    cmake -S "${ENGINE_DIR}" -B "${BUILD_DIR}" \
        ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        ${CMAKE_BACKEND_ARGS[@]+"${CMAKE_BACKEND_ARGS[@]}"}
    cmake --build "${BUILD_DIR}" --target llama-server llama-cli llama-bench -j "${THREADS}"
fi

# ------------------------------------------------------------------------------
# 2. Locate or download TÜBİTAK Bilge-9B-Talimat GGUF
# ------------------------------------------------------------------------------
find_local_bilge() {
    local candidates=(
        "${ROOT_DIR}/models/Bilge-9B-Talimat-${TOKENIZER_KIND}-${QUANT}.gguf"
        "${ROOT_DIR}/models/Bilge-9B-Talimat-${QUANT}.gguf"
        "${HOME}/models/Bilge-9B-Talimat-${TOKENIZER_KIND}-${QUANT}/Bilge-9B-Talimat-${TOKENIZER_KIND}-${QUANT}.gguf"
        "${HOME}/models/Bilge-9B-Talimat-${QUANT}/Bilge-9B-Talimat-${QUANT}.gguf"
        "${HOME}/models/Bilge-9B-Talimat-compat-Q4_K_M/Bilge-9B-Talimat-compat-Q4_K_M.gguf"
        "${HOME}/models/Bilge-9B-Talimat-bilge-Q4_K_M/Bilge-9B-Talimat-bilge-Q4_K_M.gguf"
    )
    local p
    for p in "${candidates[@]}"; do
        if [[ -f "${p}" ]]; then
            echo "${p}"
            return 0
        fi
    done
    return 1
}

if [[ -z "${MODEL_PATH}" ]]; then
    if MODEL_PATH="$(find_local_bilge)"; then
        echo ">>> Found local Bilge-9B GGUF: ${MODEL_PATH}"
    else
        GGUF_NAME="Bilge-9B-Talimat-${TOKENIZER_KIND}-${QUANT}.gguf"
        MODEL_DIR="${ROOT_DIR}/models"
        MODEL_PATH="${MODEL_DIR}/${GGUF_NAME}"
        MODEL_URL="https://huggingface.co/${HF_REPO}/resolve/main/${GGUF_NAME}"
        mkdir -p "${MODEL_DIR}"
        echo ">>> Downloading TÜBİTAK Bilge-9B-Talimat (${GGUF_NAME})..."
        echo ">>> URL: ${MODEL_URL}"
        curl -fL --retry 3 --retry-delay 5 -C - -o "${MODEL_PATH}" "${MODEL_URL}"
    fi
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "Error: model file not found: ${MODEL_PATH}" >&2
    exit 1
fi

echo "======================================================================"
echo " TÜBİTAK Bilge-9B-Talimat — TurboQuant+ Reference Engine"
echo " Mode     : ${MODE}"
echo " Model    : ${MODEL_PATH}"
echo " KV Cache : K=${CACHE_K} / V=${CACHE_V} (policy=${KV_MODE})"
echo " Context  : ${CTX_LEN} tokens | GPU layers: ${NGL} | Threads: ${THREADS}"
echo " Sampling : temp=0.6, top_p=0.9, repeat_penalty=1.0, jinja=ON"
echo "======================================================================"

# ------------------------------------------------------------------------------
# 3. Launch requested mode
# ------------------------------------------------------------------------------
case "${MODE}" in
    server)
        echo ">>> OpenAI API: http://${HOST}:${PORT}/v1 (model alias: bilge-9b)"
        exec "${BIN_PATH}" \
            -m "${MODEL_PATH}" \
            --alias "bilge-9b" \
            --host "${HOST}" \
            --port "${PORT}" \
            -ngl "${NGL}" \
            -t "${THREADS}" \
            -c "${CTX_LEN}" \
            -np 1 \
            -fa on \
            --cache-type-k "${CACHE_K}" \
            --cache-type-v "${CACHE_V}" \
            --jinja \
            --temp 0.6 \
            --top-p 0.9 \
            --repeat-penalty 1.0 \
            --slot-prompt-similarity 0.5 \
            --metrics
        ;;

    cli)
        PROMPT_ARGS=()
        if [[ -n "${CLI_PROMPT}" ]]; then
            PROMPT_ARGS=(-p "${CLI_PROMPT}" -n 512)
        fi
        exec "${BIN_PATH}" \
            -m "${MODEL_PATH}" \
            -ngl "${NGL}" \
            -t "${THREADS}" \
            -c "${CTX_LEN}" \
            -fa on \
            --cache-type-k "${CACHE_K}" \
            --cache-type-v "${CACHE_V}" \
            --jinja \
            --temp 0.6 \
            --top-p 0.9 \
            --repeat-penalty 1.0 \
            ${PROMPT_ARGS[@]+"${PROMPT_ARGS[@]}"}
        ;;

    bench)
        echo ">>> Running Bilge-9B TurboQuant+ KV Matrix Benchmark (p=4096,16384; n=64; fa=1)..."
        exec "${BIN_PATH}" \
            -m "${MODEL_PATH}" \
            -ngl "${NGL}" \
            -t "${THREADS}" \
            -fa 1 \
            -p 4096,16384 \
            -n 64 \
            -r 2 \
            -ctk f16,turbo4 \
            -ctv f16,turbo4
        ;;
esac
