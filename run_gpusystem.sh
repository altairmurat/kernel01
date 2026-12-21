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

echo "=== [3/4] Проверка модели qwen2.5-coder:14b ==="
"$OLLAMA_BIN" pull qwen2.5-coder:14b

echo "=== [4/4] Запуск ремонта драйверов на выделенной GPU ==="
python3 -u agent.py \
    --drivers-dir ./driver_pool \
    --kernels-dir ./kernels \
    --model qwen2.5-coder:14b \
    --base-url "http://${OLLAMA_HOST}/v1" \
    --num-ctx 16384 \
    --max-iterations 30 \
    --tag baseline_100drivers_30iter \
    --note "Ablation: Baseline Qwen 14B with max_iterations=30 (vs 12 in trial_002)" \
    "$@"
