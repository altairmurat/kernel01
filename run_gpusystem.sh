#!/usr/bin/env bash
# ==============================================================================
# Скрипт запуска эксперимента через Slurm (gpurun) на сервере BASE Lab gpusystem
# Запуск: gpurun -f bash run_gpusystem.sh
# ==============================================================================
set -e

cd "$(dirname "$0")"

echo "=== [1/4] Проверка выделенной Slurm GPU (RTX PRO 6000 Blackwell) ==="
nvidia-smi

# Находим бинарник ollama (в домашней папке ~/ollama/bin/ollama или системный)
if [ -x "$HOME/ollama/bin/ollama" ]; then
    OLLAMA_BIN="$HOME/ollama/bin/ollama"
    export LD_LIBRARY_PATH="$HOME/ollama/lib/ollama:${LD_LIBRARY_PATH:-}"
elif command -v ollama >/dev/null 2>&1; then
    OLLAMA_BIN="$(command -v ollama)"
else
    echo "[ОШИБКА] Ollama не найдена в ~/ollama/bin/ollama!"
    echo "Сначала выполни установку в домашнюю папку (см. инструкцию)."
    exit 1
fi

# Выбираем уникальный порт по SLURM_JOB_ID, чтобы не конфликтовать с другими студентами на узле
PORT=$((11500 + (${SLURM_JOB_ID:-42} % 2000)))
export OLLAMA_HOST="127.0.0.1:${PORT}"
export OLLAMA_MODELS="$HOME/.ollama/models"
export OLLAMA_CONTEXT_LENGTH=16384

echo "=== [2/4] Запуск локального сервера Ollama на порту ${PORT} (16k context) ==="
"$OLLAMA_BIN" serve > "$HOME/ollama_slurm_${SLURM_JOB_ID:-local}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null || true' EXIT

# Ждём готовности сервера Ollama
for i in $(seq 1 30); do
    if curl -sf "http://${OLLAMA_HOST}/api/tags" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

MODEL="${MODEL:-qwen2.5-coder:14b}"
MODEL_SLUG="$(echo "$MODEL" | tr ':/.' '_')"

echo "=== [3/4] Проверка / скачивание модели ${MODEL} ==="
"$OLLAMA_BIN" pull "$MODEL"

KC_ARGS=()
DEFAULT_TAG="vanilla_${MODEL_SLUG}"
DEFAULT_NOTE="Slurm gpusystem: Vanilla baseline on ${MODEL}, 12 iter"
if [ "${KERNEL_CONTEXT:-1}" = "1" ]; then
    KC_ARGS=(--kernel-context)
    DEFAULT_TAG="kernel_context_${MODEL_SLUG}"
    DEFAULT_NOTE="Slurm gpusystem: +Kernel Context (--kernel-context) on ${MODEL}, 12 iter"
fi

echo "=== [4/4] Запуск ремонта драйверов (${MODEL}, KERNEL_CONTEXT=${KERNEL_CONTEXT:-1}) ==="
python3 -u agent.py \
    --drivers-dir ./driver_pool \
    --kernels-dir ./kernels \
    --model "$MODEL" \
    --base-url "http://${OLLAMA_HOST}/v1" \
    --num-ctx 16384 \
    --max-iterations 12 \
    "${KC_ARGS[@]}" \
    --tag "$DEFAULT_TAG" \
    --note "$DEFAULT_NOTE" \
    "$@"
