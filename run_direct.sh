#!/usr/bin/env bash
# ==============================================================================
# Прямой запуск на 24 ГБ GPU внутри контейнера (БЕЗ очереди Slurm / gpurun)
# Автоматически выбирает более свободный из двух 24 ГБ срезов (0 или 1),
# укладывает память < 24 ГБ (Flash Attention + q8_0 KV-кэш) и сразу освобождает
# видеопамять после завершения эксперимента.
#
# Запуск в фоне:
#   nohup bash run_direct.sh > run_direct.log 2>&1 &
#   tail -f run_direct.log
# ==============================================================================
set -e

cd "$(dirname "$0")"

MODEL="${MODEL:-qwen2.5-coder:14b}"
MODEL_SLUG="$(echo "$MODEL" | tr ':/.' '_')"

# Если GPU не задана вручную (GPU=0 или GPU=1), выбираем более свободный 24 ГБ срез
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    BEST_GPU="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
        | sort -t',' -k2 -nr | head -n1 | cut -d',' -f1 | tr -d ' ')"
    export CUDA_VISIBLE_DEVICES="${BEST_GPU:-0}"
fi

echo "=== [1/4] Прямой запуск на GPU slice CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (<24 GB) ==="
nvidia-smi

# Внутри контейнера отключён sudo и может отсутствовать libelf.so.1 (нужна ядерному objtool для сборки .ko).
# Сначала ищем уже установленную совместимую libelf.so.1 (система или conda-окружение kbuild).
LIBELF_DIR=""
for cand in \
    "/usr/lib/x86_64-linux-gnu" \
    "${CONDA_PREFIX:-}/lib" \
    "$HOME/miniconda3/envs/kbuild/lib" \
    "$HOME/anaconda3/envs/kbuild/lib" \
    "$HOME/mambaforge/envs/kbuild/lib" \
    "$HOME/local_libs/usr/lib/x86_64-linux-gnu" \
    "$HOME/local_libs/lib/x86_64-linux-gnu"; do
    if [ -n "$cand" ] && [ -f "$cand/libelf.so.1" ] && ! ldd "$cand/libelf.so.1" 2>&1 | grep -q "not found"; then
        LIBELF_DIR="$cand"
        break
    fi
done

if [ -z "$LIBELF_DIR" ]; then
    echo "=== Установка libelf.so.1 (Ubuntu 22.04 / glibc 2.35) локально в ~/local_libs (без sudo) ==="
    rm -rf "$HOME/local_libs"
    mkdir -p "$HOME/local_libs"
    (
        cd "$HOME/local_libs"
        python3 - <<'PY'
import re, urllib.request
base = "http://archive.ubuntu.com/ubuntu/pool/main/e/elfutils/"
req = urllib.request.Request(base, headers={"User-Agent": "Mozilla/5.0"})
html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore")
debs = sorted(set(re.findall(r'href="(libelf1_0\.186[^"]*_amd64\.deb)"', html)))
if not debs:
    debs = sorted(set(re.findall(r'href="(libelf1_0\.1[78][^"]*_amd64\.deb)"', html)))
if not debs:
    debs = sorted(set(re.findall(r'href="(libelf1_[^"]*_amd64\.deb)"', html)))
if not debs:
    raise RuntimeError("Не удалось найти совместимый libelf1 .deb на archive.ubuntu.com")
url = base + debs[0]
print("Downloading:", url)
req2 = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req2, timeout=30) as r, open("libelf.deb", "wb") as f:
    f.write(r.read())
PY
        dpkg -x libelf.deb . && rm -f libelf.deb
    )
    if [ -f "$HOME/local_libs/usr/lib/x86_64-linux-gnu/libelf.so.1" ]; then
        LIBELF_DIR="$HOME/local_libs/usr/lib/x86_64-linux-gnu"
    elif [ -f "$HOME/local_libs/lib/x86_64-linux-gnu/libelf.so.1" ]; then
        LIBELF_DIR="$HOME/local_libs/lib/x86_64-linux-gnu"
    fi
fi

if [ -n "$LIBELF_DIR" ] && [ "$LIBELF_DIR" != "/usr/lib/x86_64-linux-gnu" ]; then
    echo "=== Используем libelf.so.1 из: $LIBELF_DIR ==="
    export LD_LIBRARY_PATH="$LIBELF_DIR:${LD_LIBRARY_PATH:-}"
fi

if [ -x "$HOME/ollama/bin/ollama" ]; then
    OLLAMA_BIN="$HOME/ollama/bin/ollama"
    export LD_LIBRARY_PATH="$HOME/ollama/lib/ollama:${LD_LIBRARY_PATH:-}"
elif command -v ollama >/dev/null 2>&1; then
    OLLAMA_BIN="$(command -v ollama)"
else
    echo "[ОШИБКА] Ollama не найдена в ~/ollama/bin/ollama!"
    exit 1
fi

PORT="${OLLAMA_PORT:-11439}"
export OLLAMA_HOST="127.0.0.1:${PORT}"
export OLLAMA_MODELS="$HOME/.ollama/models"
export OLLAMA_CONTEXT_LENGTH=8192
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_KEEP_ALIVE=2m

echo "=== [2/4] Запуск Ollama на ${OLLAMA_HOST} (ctx=8192, flash_attn=1, kv=q8_0 -> <24GB VRAM) ==="
"$OLLAMA_BIN" serve > "$HOME/ollama_direct.log" 2>&1 &
OLLAMA_PID=$!
# Сразу убиваем ollama serve при выходе, чтобы не держать чужую общую 24 ГБ карту после теста!
trap 'echo "Освобождаем GPU..."; kill $OLLAMA_PID 2>/dev/null || true' EXIT

for i in $(seq 1 30); do
    if curl -sf "http://${OLLAMA_HOST}/api/tags" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

echo "=== [3/4] Проверка модели ${MODEL} ==="
"$OLLAMA_BIN" pull "$MODEL"

echo "=== [4/4] Старт эксперимента (${MODEL}, KERNEL_CONTEXT=${KERNEL_CONTEXT:-1}) ==="
KC_ARGS=()
DEFAULT_TAG="vanilla_${MODEL_SLUG}"
DEFAULT_NOTE="Direct 24GB GPU: Vanilla baseline on ${MODEL}, 12 iter"
if [ "${KERNEL_CONTEXT:-1}" = "1" ]; then
    KC_ARGS=(--kernel-context)
    DEFAULT_TAG="kernel_context_${MODEL_SLUG}"
    DEFAULT_NOTE="Direct 24GB GPU: +Kernel Context (--kernel-context) on ${MODEL}, 12 iter"
fi

python3 -u agent.py \
    --drivers-dir ./driver_pool \
    --kernels-dir ./kernels \
    --model "$MODEL" \
    --base-url "http://${OLLAMA_HOST}/v1" \
    --num-ctx 8192 \
    --max-iterations 12 \
    "${KC_ARGS[@]}" \
    --tag "$DEFAULT_TAG" \
    --note "$DEFAULT_NOTE" \
    "$@"
