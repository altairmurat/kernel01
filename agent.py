#!/usr/bin/env python3
"""
================================================================================
LINUX KERNEL OUT-OF-TREE DRIVER REPAIR AGENT (agent.py)
================================================================================

ЧТО ДЕЛАЕТ ЭТОТ СКРИПТ:
Этот агент автоматически чинит out-of-tree драйверы ядра Linux (модули *.ko),
которые перестали собираться при переходе на другую версию ядра Linux
(например, с 5.15 на 6.1, 6.6, 6.12 и т.д.).

КАК УСТРОЕНА РАБОТА ВНУТРИ (ПО ШАГАМ):
1. Подготовка песочницы (Sandbox):
   - В пакетном режиме (когда драйверов и ядер много) для каждой пары
     (драйвер × ядро) создаётся отдельная изолированная копия исходников
     и чистый локальный git-коммит. Исходные папки драйверов не портятся!
2. Шаг 0 — Базовая сборка (до вызова нейросети):
   - Агент сам запускает `make` против целевого ядра.
   - Если драйвер УЖЕ собирается без ошибок — тратить токены LLM не нужно,
     результат сразу помечается как `already_passes`.
   - Если сборка упала — агент извлекает ПЕРВЫЕ (корневые) ошибки компилятора
     и сразу передаёт их модели вместе со списком файлов драйвера.
3. Цикл ремонта с инструментами (Agent Loop):
   - Модель (например, qwen2.5-coder через Ollama или любая OpenAI-совместимая)
     может:
       * смотреть файлы драйвера (`list_files`, `read_file`, `search_in_driver`);
       * искать актуальные сигнатуры функций и структур прямо в заголовках
         целевого ядра Linux в режиме только-чтение
         (`search_kernel_headers`, `read_kernel_header`);
       * вносить точечные правки в `.c` / `.h` (`replace_source_text`),
         откатывать неудачные правки (`revert_file`), проверять патч
         (`check_diff`) и пересобирать модуль (`build_driver`).
4. Автоматическая верификация:
   - Агент не верит модели «на слово»: успех (`repaired`) засчитывается только
     тогда, когда `make` вернул код 0, реально появился непустой `.ko`-файл,
     а `git diff` подтверждает корректные изменения только в `.c`/`.h`.
5. Матричный отчёт (для прогона множества драйверов на множестве ядер):
   - В конце пакетного запуска строится сводная таблица «Драйвер × Версия Linux»
     в консоли, а также сохраняются отчёты в Markdown, CSV и JSON.

ПРИМЕРЫ ЗАПУСКА:
  # 1) Один драйвер на одном ядре (автоматически):
  python3 agent.py --driver ./drivers/v4l2loopback --kernel ./kernels/linux-6.12

  # 2) Дофига драйверов сразу на всех ядрах в папке ./kernels (матрица):
  python3 agent.py --drivers-dir ./drivers --kernels-dir ./kernels

  # 3) Конкретный список драйверов и ядер:
  python3 agent.py --drivers ./drivers/drv1 ./drivers/drv2 \
                   --kernels ./kernels/linux-6.1 ./kernels/linux-6.6 ./kernels/linux-6.12

  # 4) Старый интерактивный режим (ввод своего задания вручную до слова END):
  python3 agent.py --driver ./experiments/independent/declaration-warning \
                   --kernel ./kernels/linux-6.1 --interactive
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # Позволяет вызвать --help даже без установленного пакета openai


# ==============================================================================
# РАЗДЕЛ 1. КОНФИГУРАЦИЯ И НАСТРОЙКИ ПО УМОЛЧАНИЮ
# ==============================================================================

# Настройки подключения к LLM (по умолчанию — локальная Ollama).
# Можно переопределить через аргументы командной строки (--model, --base-url)
# или переменные окружения (AGENT_MODEL, AGENT_BASE_URL, OPENAI_API_KEY).
DEFAULT_MODEL = os.environ.get("AGENT_MODEL", "qwen2.5-coder:14b")
DEFAULT_BASE_URL = os.environ.get("AGENT_BASE_URL", "http://localhost:11434/v1")
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "ollama")

# Определяем корневую папку проекта:
# Если задана переменная PROJECT_ROOT — берём её, иначе берём папку, где лежит agent.py.
DEFAULT_PROJECT_ROOT = Path(
    os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parent))
).expanduser().resolve()

# Лимиты безопасности и контекста (оптимизировано под 16 ГБ VRAM и Qwen 14B):
DEFAULT_NUM_CTX = 16384           # Окно контекста для Ollama (~12 ГБ VRAM вместе с весами 14B Q4_K_M)
DEFAULT_MAX_ITERATIONS = 25       # Максимум шагов модели на один (драйвер, ядро)
MAX_NO_TOOL_RESPONSES = 3         # Сколько раз подряд прощать ответ без вызова инструмента
MAX_FILE_SIZE = 2_000_000         # Максимальный размер редактируемого файла (2 МБ)
MAX_BUILD_LOG_FOR_LLM = 8_000     # Сколько символов лога сборки отдавать в контекст LLM
TOOL_RESULT_LIMIT = 12_000        # Общий лимит текста ответа любого инструмента
BUILD_TIMEOUT_SECONDS = 240       # Таймаут на компиляцию драйвера (сек)
SEARCH_TIMEOUT_SECONDS = 20       # Таймаут на поиск по заголовкам ядра (сек)

# Мусорные артефакты сборки ядра, которые не нужно показывать в list_files
# и не нужно копировать во временные песочницы.
BUILD_ARTIFACT_SUFFIXES = {
    ".o", ".ko", ".mod", ".mod.c", ".mod.o", ".cmd", ".symvers", ".order", ".d",
}


# ==============================================================================
# РАЗДЕЛ 2. СТРУКТУРЫ ДАННЫХ (КОНТЕКСТ ЗАПУСКА И СТАТУС)
# ==============================================================================

@dataclass
class WorkflowState:
    """
    Отслеживает прогресс ремонта одного драйвера.
    Благодаря этому объекту агент всегда точно знает, на каком этапе находится.
    """
    baseline_checked: bool = False      # Выполнена ли начальная проверка сборки
    baseline_passed: bool = False       # Собрался ли драйвер изначально без правок
    source_modified: bool = False       # Были ли изменены исходники (.c / .h)
    build_pass: bool = False            # Прошла ли сборка ПОСЛЕ внесения правок
    diff_clean: bool = False            # Проверен ли git diff (нет пустых правок / мусора)
    built_modules: List[str] = field(default_factory=list)  # Список собранных *.ko
    last_error_count: Optional[int] = None                  # Число ошибок в последней сборке

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_checked": self.baseline_checked,
            "baseline_passed": self.baseline_passed,
            "source_modified": self.source_modified,
            "build_pass": self.build_pass,
            "diff_clean": self.diff_clean,
            "built_modules": list(self.built_modules),
            "last_error_count": self.last_error_count,
        }


@dataclass
class RepairContext:
    """
    Полный контекст одного запуска ремонта: (один драйвер × одно ядро Linux).
    Заменяет глобальные переменные: все инструменты работают строго через него.
    """
    run_id: str
    driver_name: str
    source_driver_dir: Path   # Исходная папка драйвера (откуда взяли)
    driver_dir: Path          # Рабочая папка драйвера (где правим и собираем)
    kernel_dir: Path          # Папка подготовленного дерева ядра Linux
    kernel_version: str       # Точная версия ядра (например, "6.12.0")
    log_dir: Path             # Папка логов конкретного запуска
    result_dir: Path          # Папка результатов конкретного запуска
    make_jobs: int = 4        # Число потоков сборки (make -jN)
    is_isolated: bool = False # Работаем ли в изолированной копии (песочнице)
    build_attempt: int = 0    # Счётчик вызовов сборки в рамках запуска


# ==============================================================================
# РАЗДЕЛ 3. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ (ПУТИ, GIT, ОПРЕДЕЛЕНИЕ ЯДРА, ПЕСОЧНИЦА)
# ==============================================================================

def detect_kernel_version(kernel_dir: Path) -> str:
    """
    Автоматически определяет версию ядра Linux по папке ядра.
    1) Сначала ищет готовый файл `include/config/kernel.release` (мгновенно).
    2) Если его нет — пробует `make -s -C <kernel_dir> kernelrelease`.
    3) В крайнем случае берёт имя папки (например, `linux-6.12` -> `6.12`).
    """
    release_file = kernel_dir / "include/config/kernel.release"
    if release_file.is_file():
        version = release_file.read_text(encoding="utf-8", errors="replace").strip()
        if version:
            return version

    try:
        res = subprocess.run(
            ["make", "-s", "-C", str(kernel_dir), "kernelrelease"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[-1].strip()
    except (OSError, subprocess.TimeoutExpired):
        pass

    name = kernel_dir.name
    return name[len("linux-"):] if name.startswith("linux-") else name


def detect_kbuild_module_dir(driver_dir: Path) -> Path:
    """
    Автоматически находит подпапку внутри репозитория драйвера, где лежит
    настоящий ядерный `Kbuild` / `Makefile` (с `obj-m`).

    Зачем это нужно для реальных драйверов из AUR DKMS (`dataset/drivers.db`):
    - У `v4l2loopback`, `it87`, `zenpower` модуль собирается прямо из корня `.`
    - У `r8168`, `akvcam` ядерный Makefile лежит в `src/`
    - У `evdi`, `tty0tty` ядерный Makefile лежит в `module/` (а корневой собирает userspace!)
    - У `v4l2loopback-dc` (`droidcam`) — в `v4l2loopback/`
    - У `lenovolegionlinux` — в `kernel_module/`
    """
    kbuild_obj_re = re.compile(r"^\s*obj-(?:m|\$\()", re.MULTILINE)
    skip_dirs = {".git", "tests", "test", "examples", "example", "utils", "doc", "docs", "man", "library"}

    # 1. Если в корне есть Kbuild или корневой Makefile содержит obj-m — собираем из корня
    if (driver_dir / "Kbuild").is_file():
        return driver_dir
    root_mk = driver_dir / "Makefile"
    if root_mk.is_file():
        txt = root_mk.read_text(encoding="utf-8", errors="replace")
        if kbuild_obj_re.search(txt):
            return driver_dir

    # 2. Проверяем подсказки в dkms.conf (BUILT_MODULE_LOCATION / MAKE[0])
    dkms_files = [driver_dir / "dkms.conf", *sorted(driver_dir.glob("*/dkms.conf"))]
    for dkms in dkms_files:
        if not dkms.is_file():
            continue
        dtxt = dkms.read_text(encoding="utf-8", errors="replace")
        for pat in (
            r'BUILT_MODULE_LOCATION(?:\[\d+\])?\s*=\s*["\']?([A-Za-z0-9_./-]+)',
            r'M=\$?\{?[A-Za-z0-9_]+\}?/([A-Za-z0-9_./-]+)',
            r'make\s+-C\s+([A-Za-z0-9_./-]+)',
        ):
            for m in re.finditer(pat, dtxt):
                rel_sub = m.group(1).strip().strip("/")
                if not rel_sub or rel_sub.startswith("$"):
                    continue
                cand = (dkms.parent / rel_sub).resolve()
                try:
                    cand.relative_to(driver_dir.resolve())
                except ValueError:
                    continue
                if cand.is_dir() and ((cand / "Makefile").is_file() or (cand / "Kbuild").is_file()):
                    return cand

    # 3. Ищем ближайшую подпапку с Kbuild или Makefile, содержащим `obj-m` / `obj-$(...)`
    candidates: List[Tuple[int, Path]] = []
    for mk in sorted(driver_dir.rglob("*")):
        if not mk.is_file() or mk.name not in {"Kbuild", "Makefile"}:
            continue
        rel_parts = mk.relative_to(driver_dir).parts
        if any(p.lower() in skip_dirs for p in rel_parts[:-1]):
            continue
        depth = len(rel_parts)
        if mk.name == "Kbuild":
            candidates.append((depth, mk.parent))
        else:
            txt = mk.read_text(encoding="utf-8", errors="replace")
            if kbuild_obj_re.search(txt):
                candidates.append((depth, mk.parent))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    return driver_dir


def format_driver_display_name(driver_dir: Path) -> str:
    """
    Формирует понятное имя драйвера для логов и сводной матрицы.
    Если драйвер скачан через `download_manager.py` в `drivers/v4l2loopback/v0.12.7`,
    возвращает `v4l2loopback@v0.12.7` вместо просто `v0.12.7`.
    """
    generic_parents = {
        "drivers", "downloads", "driver_pool", "experiments",
        "independent", "cumulative", "workspaces",
    }
    parent_name = driver_dir.parent.name
    if parent_name and parent_name.lower() not in generic_parents and not parent_name.startswith("."):
        return f"{parent_name}@{driver_dir.name}"
    return driver_dir.name


def is_build_artifact(path: Path) -> bool:
    """Проверяет, является ли файл временным артефактом сборки Kbuild."""
    name = path.name
    if name.startswith(".") and (name.endswith(".cmd") or name.endswith(".d")):
        return True
    if name in {"Module.symvers", "modules.order"}:
        return True
    for suffix in BUILD_ARTIFACT_SUFFIXES:
        if name.endswith(suffix):
            return True
    return False


def validate_driver_dir(driver_dir: Path) -> Tuple[bool, str]:
    """
    Проверяет, что папка похожа на исходники драйвера ядра Linux:
    - папка существует;
    - есть Makefile или Kbuild;
    - есть хотя бы один .c файл (в корне или подпапках).
    Никакой привязки к конкретному имени вроде v4l2loopback.c!
    """
    if not driver_dir.is_dir():
        return False, f"Папка драйвера не существует: {driver_dir}"

    has_build_file = (
        (driver_dir / "Makefile").is_file()
        or (driver_dir / "Kbuild").is_file()
        or any(driver_dir.rglob("Makefile"))
        or any(driver_dir.rglob("Kbuild"))
    )
    if not has_build_file:
        return False, f"В папке драйвера не найден Makefile или Kbuild: {driver_dir}"

    c_files = [
        p for p in driver_dir.rglob("*.c")
        if not p.name.endswith(".mod.c") and ".git" not in p.parts
    ]
    if not c_files:
        return False, f"В папке драйвера не найдено ни одного исходного .c файла: {driver_dir}"

    return True, "OK"


def validate_kernel_dir(kernel_dir: Path) -> Tuple[bool, str]:
    """
    Проверяет, что папка ядра существует и подготовлена для сборки модулей
    (есть Makefile и заголовки/Module.symvers).
    """
    if not kernel_dir.is_dir():
        return False, f"Папка ядра не существует: {kernel_dir}"
    if not (kernel_dir / "Makefile").is_file():
        return False, f"В папке ядра нет Makefile: {kernel_dir}"
    if not (kernel_dir / "include").is_dir():
        return False, f"В папке ядра нет директории include/: {kernel_dir}"
    if not (kernel_dir / "Module.symvers").is_file():
        return (
            False,
            f"В папке ядра нет Module.symvers (ядро не собрано / не выполнен modules_prepare): {kernel_dir}",
        )
    return True, "OK"


def run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    """Выполняет команду git в указанной папке драйвера."""
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )


def ensure_git_repository(driver_dir: Path) -> None:
    """
    Гарантирует, что в рабочей папке драйвера есть git-репозиторий с базовым коммитом.
    Зачем это нужно:
    Если вы скачали 50 драйверов архивами (.tar.gz / .zip), у них нет папки `.git`.
    Автоматическая инициализация git позволяет инструментам `check_diff` и `revert_file`
    надёжно отслеживать изменения и откатывать сломанные файлы.
    """
    git_dir = driver_dir / ".git"
    if git_dir.exists():
        return

    run_git(driver_dir, "init")
    run_git(driver_dir, "config", "user.email", "kernel-agent@local")
    run_git(driver_dir, "config", "user.name", "Kernel Repair Agent")
    run_git(driver_dir, "add", "-A")
    run_git(driver_dir, "commit", "-m", "Baseline driver source before repair")


def prepare_isolated_sandbox(source_driver_dir: Path, sandbox_dir: Path) -> Path:
    """
    Копирует драйвер в изолированную рабочую папку (песочницу), пропуская `.git`
    и старые бинарные артефакты сборки (`*.o`, `*.ko`, `.*.cmd`), а затем создаёт
    чистый базовый git-коммит.
    """
    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir)
    sandbox_dir.parent.mkdir(parents=True, exist_ok=True)

    def _ignore(directory: str, contents: List[str]) -> List[str]:
        ignored = []
        dir_path = Path(directory)
        for name in contents:
            if name in {".git", "__pycache__", ".venv", "venv"}:
                ignored.append(name)
            elif is_build_artifact(dir_path / name):
                ignored.append(name)
        return ignored

    shutil.copytree(source_driver_dir, sandbox_dir, ignore=_ignore)
    ensure_git_repository(sandbox_dir)
    return sandbox_dir


def resolve_safe_path(base_dir: Path, user_path: str, label: str = "directory") -> Path:
    """
    Безопасно разрешает относительный или абсолютный путь внутри `base_dir`.
    Запрещает выход за пределы разрешённой папки (например, через `../../`).
    """
    candidate = Path(user_path)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(base_dir.resolve())
    except ValueError:
        raise ValueError(f"Доступ за пределы {label} запрещён: {user_path}")
    return resolved


def get_source_fingerprint(driver_dir: Path) -> str:
    """
    Возвращает SHA-256 хэш текущего `git diff`.
    Используется для защиты от зацикливания: если код изменился, хэш меняется,
    и повторный вызов `build_driver` или `check_diff` разрешается.
    """
    diff = run_git(driver_dir, "diff", "--binary").stdout
    return hashlib.sha256(diff.encode("utf-8", errors="replace")).hexdigest()


# ==============================================================================
# РАЗДЕЛ 4. УМНАЯ ОБРАБОТКА ВЫВОДА КОМПИЛЯТОРА (ПОЧЕМУ ЭТО ВАЖНО)
# ==============================================================================
# В старой версии агента брался ХВОСТ лога: `log[-12000:]`.
# В языке C одна незакрытая скобка или неизвестный тип на строке 100 вызывает
# 300 каскадных ошибок вплоть до конца файла (строка 3000). Если обрезать начало,
# нейросеть НЕ ВИДИТ первую (настоящую) ошибку и пытается чинить фантомные ошибки
# в конце файла!
# Ниже мы сохраняем НАЧАЛО лога (первые корневые ошибки GCC/Clang) + конец лога.
# ==============================================================================

ERROR_LINE_RE = re.compile(
    r"(^.+?:\d+(?::\d+)?:\s*(?:fatal\s+)?error:\s*.+$|^ERROR:\s*modpost:\s*.+$)",
    re.MULTILINE,
)


def analyze_build_output(raw_output: str, returncode: int, ko_files: List[Path]) -> Dict[str, Any]:
    """
    Разбирает вывод `make` и классифицирует результат:
    - `PASS`: код возврата 0 и реально собран хотя бы один непустой `.ko` модуль.
    - `MODPOST_UNDEFINED`: код скомпилировался в `.o`, но на этапе линковки модулей
      (`modpost`) не нашлись символы ядра (либо удалённая функция вроде `strlcpy`
      при отключённом `-Werror=implicit-function-declaration`, либо в `.config` ядра
      вообще выключена нужная подсистема, например `CONFIG_VIDEO_DEV`).
    - `COMPILE_ERROR`: классическая ошибка компиляции C / заголовков.
    """
    errors = ERROR_LINE_RE.findall(raw_output)
    modpost_errors = re.findall(r'^ERROR:\s*modpost:\s*"([^"]+)"\s*\[.*?\].*undefined!', raw_output, re.MULTILINE)

    success = (returncode == 0) and (len(ko_files) > 0)
    if success:
        category = "PASS"
    elif modpost_errors and len(errors) == len(modpost_errors):
        category = "MODPOST_UNDEFINED"
    else:
        category = "COMPILE_ERROR"

    return {
        "success": success,
        "category": category,
        "error_count": len(errors),
        "first_errors": errors[:10],
        "modpost_undefined_symbols": modpost_errors[:15],
    }


def format_build_log_for_llm(header: str, raw_output: str, analysis: Dict[str, Any], max_chars: int = MAX_BUILD_LOG_FOR_LLM) -> str:
    """
    Формирует понятный и компактный отчёт сборки для нейросети:
    1. Сводка (статус, число ошибок, подсказка при `modpost`).
    2. Первые корневые ошибки компилятора (75% бюджета символов).
    3. Хвост вывода `make` (25% бюджета символов), если лог слишком длинный.
    """
    extra_hint = ""
    if analysis["category"] == "MODPOST_UNDEFINED":
        syms = ", ".join(analysis["modpost_undefined_symbols"][:8])
        extra_hint = (
            f"DIAGNOSTIC HINT: Compilation (.o) succeeded, but modpost reported "
            f"{len(analysis['modpost_undefined_symbols'])} undefined kernel symbol(s): {syms}.\n"
            "If only 1-2 symbols are undefined (e.g., a removed helper like strlcpy), replace them with current kernel API.\n"
            "If an entire subsystem (10+ symbols like v4l2_*, cfg80211_*, drm_*) is undefined, "
            "check `Module.symvers` / kernel headers — the target kernel `.config` may have that subsystem disabled.\n\n"
        )

    budget = max(2000, max_chars - len(header) - len(extra_hint) - 200)
    if len(raw_output) <= budget:
        body = raw_output
    else:
        head_len = int(budget * 0.75)
        tail_len = budget - head_len
        omitted = len(raw_output) - head_len - tail_len
        body = (
            raw_output[:head_len]
            + f"\n\n... [ПРОПУЩЕНО {omitted} СИМВОЛОВ КАСКАДНЫХ ОШИБОК; СФОКУСИРУЙСЯ НА ПЕРВЫХ ОШИБКАХ ВЫШЕ!] ...\n\n"
            + raw_output[-tail_len:]
        )

    return header + extra_hint + body


# ==============================================================================
# РАЗДЕЛ 5. ИНСТРУМЕНТЫ АГЕНТА (DRIVER REPAIR TOOLBOX)
# ==============================================================================

class DriverRepairToolbox:
    """
    Набор инструментов, доступных LLM во время ремонта драйвера.

    Безопасность:
    - Изменять разрешено ТОЛЬКО существующие `.c` и `.h` файлы внутри `ctx.driver_dir`.
    - `Makefile`, `Kbuild` и любые файлы ядра в `ctx.kernel_dir` строго защищены от записи!
    - К заголовкам ядра (`ctx.kernel_dir/include`) есть доступ ТОЛЬКО НА ЧТЕНИЕ,
      чтобы агент не гадал сигнатуры функций новой версии Linux, а смотрел их точно.
    """

    def __init__(self, ctx: RepairContext):
        self.ctx = ctx
        self.last_build_analysis: Optional[Dict[str, Any]] = None

    # --------------------------------------------------------------------------
    # 1. Просмотр структуры файлов драйвера
    # --------------------------------------------------------------------------
    def list_files(self, path: str = ".") -> str:
        """Показывает файлы драйвера (скрывая объектные файлы и мусор сборки)."""
        target = resolve_safe_path(self.ctx.driver_dir, path, "driver directory")
        if not target.exists():
            return f"Path does not exist: {path}"
        if target.is_file():
            return f"FILE {target.relative_to(self.ctx.driver_dir)}"

        lines: List[str] = []
        # Показываем дерево до 3 уровней вложенности, чтобы агент сразу видел подпапки src/, include/ и т.д.
        for item in sorted(target.rglob("*")):
            rel = item.relative_to(self.ctx.driver_dir)
            if ".git" in rel.parts or len(rel.parts) > 3:
                continue
            if item.is_file() and is_build_artifact(item):
                continue
            kind = "DIR " if item.is_dir() else "FILE"
            lines.append(f"{kind} {rel.as_posix()}")
            if len(lines) >= 250:
                lines.append("... (truncated, specify a subdirectory path to see more)")
                break

        return "\n".join(lines) if lines else "(empty directory)"

    # --------------------------------------------------------------------------
    # 2. Чтение исходного файла драйвера с номерами строк
    # --------------------------------------------------------------------------
    def read_file(self, path: str, start_line: int = 1, max_lines: int = 200) -> str:
        """Читает участок файла внутри папки драйвера с нумерацией строк."""
        target = resolve_safe_path(self.ctx.driver_dir, path, "driver directory")
        return self._read_numbered_lines(target, self.ctx.driver_dir, start_line, max_lines)

    # --------------------------------------------------------------------------
    # 3. Поиск по исходникам драйвера (grep)
    # --------------------------------------------------------------------------
    def search_in_driver(self, pattern: str, path: str = ".") -> str:
        """
        Ищет подстроку или регулярное выражение по всем .c, .h, Makefile, Kbuild в драйвере.
        Крайне полезно, чтобы сразу найти все вызовы устаревшего API (например, все `strlcpy`)
        или определение структуры драйвера в соседнем .h-файле.
        """
        if not pattern or not pattern.strip():
            return "SEARCH REJECTED: pattern must not be empty."

        target = resolve_safe_path(self.ctx.driver_dir, path, "driver directory")
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        matches: List[str] = []
        files_to_scan = [target] if target.is_file() else sorted(target.rglob("*"))

        for file_path in files_to_scan:
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(self.ctx.driver_dir)
            if ".git" in rel.parts or is_build_artifact(file_path):
                continue
            if file_path.suffix not in {".c", ".h", ".S"} and file_path.name not in {"Makefile", "Kbuild", "Kconfig"}:
                continue
            if file_path.stat().st_size > MAX_FILE_SIZE:
                continue

            text = file_path.read_text(encoding="utf-8", errors="replace")
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel.as_posix()}:{line_no}: {line.strip()[:180]}")
                    if len(matches) >= 80:
                        matches.append("... (shown first 80 matches; refine pattern if needed)")
                        return "\n".join(matches)

        return "\n".join(matches) if matches else f"No matches found for `{pattern}` in driver sources."

    # --------------------------------------------------------------------------
    # 4. Поиск в заголовочных файлах целевого ядра Linux (ТОЛЬКО ЧТЕНИЕ!)
    # --------------------------------------------------------------------------
    def search_kernel_headers(self, pattern: str, subpath: str = "include/linux") -> str:
        """
        Ищет определение функции, макроса или структуры прямо в заголовках целевого ядра
        (`KERNEL_DIR/include/...`). Позволяет модели узнать точный API конкретной версии Linux!
        """
        if not pattern or len(pattern.strip()) < 2:
            return "SEARCH REJECTED: pattern must be at least 2 characters."

        target = resolve_safe_path(self.ctx.kernel_dir, subpath, "kernel directory")
        if not target.exists():
            return f"Kernel subpath does not exist: {subpath} (try 'include/linux' or 'include/media' or 'include/net')"

        # Сначала пробуем быстрый системный ripgrep (rg) или grep, если они есть в системе
        for cmd in (
            ["rg", "-n", "--no-heading", "--max-count", "30", pattern, str(target)],
            ["grep", "-rnE", "--max-count=30", pattern, str(target)],
        ):
            if shutil.which(cmd[0]) is None:
                continue
            try:
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=SEARCH_TIMEOUT_SECONDS,
                )
                lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
                if not lines:
                    return f"No matches for `{pattern}` in kernel `{subpath}`."
                formatted = []
                prefix = str(self.ctx.kernel_dir.resolve())
                for ln in lines[:60]:
                    if ln.startswith(prefix):
                        ln = ln[len(prefix):].lstrip("/\\")
                    formatted.append(ln[:220])
                if len(lines) > 60:
                    formatted.append(f"... (truncated, {len(lines)} total matches)")
                return "\n".join(formatted)
            except (OSError, subprocess.TimeoutExpired):
                break

        # Чистый Python-фоллбэк (работает даже на Windows или без rg/grep)
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        matches: List[str] = []
        files = [target] if target.is_file() else sorted(target.rglob("*.h"))
        for hdr in files:
            if not hdr.is_file() or hdr.stat().st_size > MAX_FILE_SIZE:
                continue
            rel = hdr.relative_to(self.ctx.kernel_dir).as_posix()
            text = hdr.read_text(encoding="utf-8", errors="replace")
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{line_no}: {line.strip()[:180]}")
                    if len(matches) >= 60:
                        matches.append("... (shown first 60 matches)")
                        return "\n".join(matches)

        return "\n".join(matches) if matches else f"No matches for `{pattern}` in kernel `{subpath}`."

    # --------------------------------------------------------------------------
    # 5. Чтение конкретного заголовка целевого ядра Linux (ТОЛЬКО ЧТЕНИЕ!)
    # --------------------------------------------------------------------------
    def read_kernel_header(self, path: str, start_line: int = 1, max_lines: int = 160) -> str:
        """Читает заголовочный файл из дерева целевого ядра (только чтение)."""
        target = resolve_safe_path(self.ctx.kernel_dir, path, "kernel directory")
        return self._read_numbered_lines(target, self.ctx.kernel_dir, start_line, max_lines, max_cap=300)

    # --------------------------------------------------------------------------
    # 6. Точечная замена фрагмента кода в .c / .h файле драйвера
    # --------------------------------------------------------------------------
    def replace_source_text(
        self,
        path: str,
        old_text: str,
        new_text: str,
        start_line: Optional[int] = None,
    ) -> str:
        """
        Безопасно заменяет фрагмент кода в существующем `.c` или `.h` файле драйвера.
        Включает умные защиты от типичных ошибок локальных LLM:
        1) Очищает случайно скопированные номера строк из `read_file` (например ` 2275: `).
        2) Если точное совпадение не найдено только из-за путаницы пробелов и табов (`\\t`),
           находит единственное однозначное совпадение по строкам.
        3) Проверяет баланс фигурных скобок `{` и `}` до и после правки и сразу
           предупреждает модель, если она забыла закрывающую скобку `}`!
        """
        target = self._validate_writable_source(path)
        if isinstance(target, str):
            return target  # Сообщение об отказе

        content = target.read_text(encoding="utf-8", errors="replace")
        old_brace_delta = content.count("{") - content.count("}")

        cleaned_old = self._strip_line_numbers_if_present(old_text)
        cleaned_new = self._strip_line_numbers_if_present(new_text)

        updated: Optional[str] = None
        note = ""

        # Попытка №1: точное посимвольное совпадение
        exact_count = content.count(cleaned_old)
        if exact_count == 1:
            updated = content.replace(cleaned_old, cleaned_new, 1)
        elif exact_count > 1:
            if start_line is None:
                return (
                    f"REPLACEMENT REJECTED: `old_text` occurs {exact_count} times in {path}. "
                    "Include 2-3 surrounding context lines or specify `start_line`."
                )
            updated = self._replace_nearest_occurrence(content, cleaned_old, cleaned_new, start_line)
        else:
            # Попытка №2: совпадение по строкам при нормализации ведущих табов/пробелов
            fuzzy_span = self._find_unique_indent_insensitive_span(content, cleaned_old)
            if fuzzy_span is not None:
                s_idx, e_idx = fuzzy_span
                updated = content[:s_idx] + cleaned_new + content[e_idx:]
                note = " (matched with leading tab/space normalization)"
            else:
                hint = ""
                if "\t" in content and "\t" not in cleaned_old and "    " in cleaned_old:
                    hint = " Note: this file uses hard TAB (\\t) indentation, while your `old_text` used spaces."
                return (
                    f"REPLACEMENT REJECTED: Exact `old_text` was not found in {path}.{hint} "
                    "Call `read_file` around the target lines and copy the exact lines."
                )

        if len(updated.encode("utf-8")) > MAX_FILE_SIZE:
            return "REPLACEMENT REJECTED: Resulting file exceeds size limit."

        target.write_text(updated, encoding="utf-8")

        new_brace_delta = updated.count("{") - updated.count("}")
        brace_warning = ""
        if new_brace_delta != old_brace_delta:
            diff_delta = new_brace_delta - old_brace_delta
            brace_warning = (
                f"\nWARNING: Brace balance ('{{' minus '}}') in {target.name} changed by {diff_delta:+d}! "
                "Verify with `check_diff` that you did not leave an unclosed '{' or extra '}'."
            )

        rel = target.relative_to(self.ctx.driver_dir).as_posix()
        return (
            f"Successfully updated {rel}{note}. "
            f"Now run `build_driver` (or `check_diff`) to test the change.{brace_warning}"
        )

    # --------------------------------------------------------------------------
    # 7. Полная перезапись небольшого .c / .h файла (резервный инструмент)
    # --------------------------------------------------------------------------
    def write_source_file(self, path: str, content: str) -> str:
        """Полная перезапись существующего .c / .h файла (использовать только если replace_source_text неудобен)."""
        target = self._validate_writable_source(path)
        if isinstance(target, str):
            return target
        if len(content.encode("utf-8")) > MAX_FILE_SIZE:
            return "WRITE REJECTED: New content exceeds maximum file size."

        old_content = target.read_text(encoding="utf-8", errors="replace")
        old_delta = old_content.count("{") - old_content.count("}")
        new_delta = content.count("{") - content.count("}")

        target.write_text(content, encoding="utf-8")
        rel = target.relative_to(self.ctx.driver_dir).as_posix()
        warning = ""
        if new_delta != old_delta:
            warning = f" WARNING: Brace balance ('{{' minus '}}') changed by {new_delta - old_delta:+d}!"
        return f"Successfully overwrote source file: {rel}.{warning}"

    # --------------------------------------------------------------------------
    # 8. Откат файла к исходному состоянию (git checkout)
    # --------------------------------------------------------------------------
    def revert_file(self, path: str) -> str:
        """
        Откатывает указанный `.c` или `.h` файл к исходному (базовому) состоянию через git.
        Спасает агента, если неудачная правка сломала скобки или вызвала лавину новых ошибок.
        """
        target = self._validate_writable_source(path)
        if isinstance(target, str):
            return target
        rel = target.relative_to(self.ctx.driver_dir).as_posix()
        res = run_git(self.ctx.driver_dir, "checkout", "--", rel)
        if res.returncode != 0:
            return f"REVERT FAILED for {rel}: {res.stderr.strip()}"
        return f"Successfully reverted {rel} back to its original baseline state."

    # --------------------------------------------------------------------------
    # 9. Сборка драйвера против целевого ядра Linux
    # --------------------------------------------------------------------------
    def build_driver(self) -> str:
        """
        Собирает драйвер командой `make -C <KERNEL_DIR> M=<DRIVER_DIR> modules`:
        1) Удаляет все старые `*.ko` файлы, чтобы не спутать их с новой сборкой.
        2) Запускает параллельную сборку.
        3) Проверяет код возврата И реальное появление непустых `*.ko` модулей.
        4) Возвращает умный срез лога (сохраняя ПЕРВЫЕ корневые ошибки компилятора!).
        """
        self.ctx.build_attempt += 1

        # 1. Удаляем старые *.ko во всех подпапках драйвера перед сборкой
        for stale_ko in self.ctx.driver_dir.rglob("*.ko"):
            if ".git" not in stale_ko.parts:
                try:
                    stale_ko.unlink()
                except OSError:
                    pass

        module_dir = detect_kbuild_module_dir(self.ctx.driver_dir)
        command = [
            "make",
            f"-j{max(1, self.ctx.make_jobs)}",
            "-C", str(self.ctx.kernel_dir),
            f"M={module_dir}",
            "modules",
        ]

        print(f"\n  [СБОРКА #{self.ctx.build_attempt}] Ядро: Linux {self.ctx.kernel_version}")
        if module_dir != self.ctx.driver_dir:
            print(f"  [СБОРКА #{self.ctx.build_attempt}] Найдена подпапка модуля Kbuild: {module_dir.relative_to(self.ctx.driver_dir)}")
        print(f"  [СБОРКА #{self.ctx.build_attempt}] Команда: {' '.join(command)}")

        started = time.time()
        try:
            res = subprocess.run(
                command,
                cwd=str(self.ctx.driver_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=BUILD_TIMEOUT_SECONDS,
            )
            elapsed = time.time() - started
            raw_output = res.stdout or ""
            if res.stderr:
                raw_output += ("\n[STDERR]\n" if raw_output else "[STDERR]\n") + res.stderr

            # Ищем все реально собранные непустые *.ko файлы (в корне и подпапках)
            built_kos = sorted(
                p for p in self.ctx.driver_dir.rglob("*.ko")
                if ".git" not in p.parts and p.is_file() and p.stat().st_size > 0
            )
            ko_names = [p.relative_to(self.ctx.driver_dir).as_posix() for p in built_kos]

            analysis = analyze_build_output(raw_output, res.returncode, built_kos)
            analysis["built_modules"] = ko_names
            analysis["elapsed_seconds"] = round(elapsed, 2)
            self.last_build_analysis = analysis

            status_str = "PASS" if analysis["success"] else "FAIL"
            header = (
                f"TARGET: Linux {self.ctx.kernel_version}\n"
                f"COMMAND: {' '.join(command)}\n"
                f"EXIT CODE: {res.returncode}\n"
                f"BUILD STATUS: {status_str}\n"
                f"ERROR CATEGORY: {analysis['category']}\n"
                f"COMPILER ERRORS DETECTED: {analysis['error_count']}\n"
                f"BUILT MODULES: {', '.join(ko_names) if ko_names else '(none)'}\n"
                f"BUILD TIME: {elapsed:.2f} seconds\n\n"
            )

            full_log = header + raw_output
            log_file = self.ctx.log_dir / f"build_{self.ctx.build_attempt:02d}_{status_str.lower()}.log"
            log_file.write_text(full_log, encoding="utf-8")

            print(
                f"  [СБОРКА #{self.ctx.build_attempt}] Итог: {status_str} "
                f"(категория: {analysis['category']}, ошибок: {analysis['error_count']}, "
                f"время: {elapsed:.2f}с)"
            )
            return format_build_log_for_llm(header, raw_output, analysis)

        except subprocess.TimeoutExpired as exc:
            elapsed = time.time() - started
            out = f"stdout:\n{exc.stdout or ''}\nstderr:\n{exc.stderr or ''}"
            header = (
                f"TARGET: Linux {self.ctx.kernel_version}\n"
                f"BUILD STATUS: TIMEOUT\n"
                f"BUILD TIME: {elapsed:.2f} seconds\n\n"
            )
            (self.ctx.log_dir / f"build_{self.ctx.build_attempt:02d}_timeout.log").write_text(
                header + out, encoding="utf-8"
            )
            self.last_build_analysis = {
                "success": False,
                "category": "TIMEOUT",
                "error_count": 1,
                "first_errors": ["Build timed out"],
                "built_modules": [],
                "elapsed_seconds": round(elapsed, 2),
            }
            return (header + out)[:MAX_BUILD_LOG_FOR_LLM]

    # --------------------------------------------------------------------------
    # 10. Проверка git diff, пробелов и стиля ядра (checkpatch.pl)
    # --------------------------------------------------------------------------
    def check_diff(self) -> str:
        """
        Показывает изменённые файлы, полный `git diff`, проверку пробелов (`git diff --check`)
        и (если в папке ядра есть `scripts/checkpatch.pl`) краткую сводку стиля ядра Linux.
        """
        diff = run_git(self.ctx.driver_dir, "diff", "--").stdout
        whitespace = run_git(self.ctx.driver_dir, "diff", "--check")
        names = run_git(self.ctx.driver_dir, "diff", "--name-only").stdout.strip()
        status = run_git(self.ctx.driver_dir, "status", "--short").stdout

        # Необязательная информационная проверка через checkpatch.pl (если доступен perl)
        checkpatch_section = ""
        checkpatch_pl = self.ctx.kernel_dir / "scripts/checkpatch.pl"
        if diff.strip() and checkpatch_pl.is_file() and shutil.which("perl"):
            try:
                cp = subprocess.run(
                    ["perl", str(checkpatch_pl), "--no-tree", "--no-signoff", "-"],
                    input=diff,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                )
                cp_out = (cp.stdout + "\n" + cp.stderr).strip()
                if cp_out:
                    checkpatch_section = "\n\nCHECKPATCH STYLE SUMMARY (informational):\n" + cp_out[:2500]
            except (OSError, subprocess.TimeoutExpired):
                pass

        return (
            "GIT STATUS:\n" + (status or "(clean)")
            + "\n\nCHANGED TRACKED FILES:\n" + (names or "(no tracked files changed)")
            + "\n\nGIT DIFF:\n" + (diff[:10_000] if diff else "(no tracked changes)")
            + "\n\nDIFF CHECK:\n" + (whitespace.stdout or "(no whitespace errors)")
            + f"\nEXIT CODE: {whitespace.returncode}"
            + checkpatch_section
        )

    # --------------------------------------------------------------------------
    # Внутренние помощники DriverRepairToolbox
    # --------------------------------------------------------------------------
    def _validate_writable_source(self, path: str) -> Path | str:
        target = resolve_safe_path(self.ctx.driver_dir, path, "driver directory")
        if target.name in {"Makefile", "Kbuild", "Kconfig", "dkms.conf"}:
            return "WRITE REJECTED: Build and configuration files (Makefile/Kbuild) are protected."
        if target.suffix not in {".c", ".h"}:
            return "WRITE REJECTED: Only existing .c and .h source files may be modified."
        if not target.is_file():
            return f"WRITE REJECTED: Target source file does not exist: {path}"
        return target

    @staticmethod
    def _read_numbered_lines(
        target: Path,
        base_dir: Path,
        start_line: int,
        max_lines: int,
        max_cap: int = 400,
    ) -> str:
        if not target.is_file():
            return f"Not a file: {target.relative_to(base_dir).as_posix()}"
        if target.stat().st_size > MAX_FILE_SIZE * 2:
            return "File is too large to read."
        start_line = max(1, int(start_line))
        max_lines = max(1, min(max_cap, int(max_lines)))

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            return f"FILE: {target.name} (empty file)"
        if start_line > len(lines):
            return f"Requested start_line={start_line}, but {target.name} has only {len(lines)} lines."

        end_line = min(len(lines), start_line + max_lines - 1)
        numbered = [f"{ln:5d}: {lines[ln - 1]}" for ln in range(start_line, end_line + 1)]
        rel = target.relative_to(base_dir).as_posix()
        return f"FILE: {rel}\nLINES: {start_line}-{end_line} of {len(lines)}\n" + "\n".join(numbered)

    @staticmethod
    def _strip_line_numbers_if_present(snippet: str) -> str:
        """Если модель случайно скопировала префиксы вида ` 2275: ` из read_file — аккуратно убираем их."""
        lines = snippet.splitlines(keepends=True)
        if len(lines) >= 1 and all(re.match(r"^\s*\d{1,6}:\s?", ln) for ln in lines if ln.strip()):
            return "".join(re.sub(r"^\s*\d{1,6}:\s?", "", ln, count=1) for ln in lines)
        return snippet

    @staticmethod
    def _replace_nearest_occurrence(content: str, old_text: str, new_text: str, start_line: int) -> str:
        lines = content.splitlines(keepends=True)
        approx_pos = sum(len(lines[i]) for i in range(min(len(lines), max(0, int(start_line) - 1))))
        positions: List[int] = []
        pos = 0
        while True:
            idx = content.find(old_text, pos)
            if idx == -1:
                break
            positions.append(idx)
            pos = idx + len(old_text)
        best = min(positions, key=lambda idx: abs(idx - approx_pos))
        return content[:best] + new_text + content[best + len(old_text):]

    @staticmethod
    def _find_unique_indent_insensitive_span(content: str, needle: str) -> Optional[Tuple[int, int]]:
        """
        Ищет единственный участок файла, совпадающий со строками `needle`,
        если отличие ТОЛЬКО в ведущих табах/пробелах.
        """
        needle_lines = [ln.lstrip(" \t").rstrip("\r") for ln in needle.splitlines()]
        if not needle_lines or all(not ln for ln in needle_lines):
            return None

        raw_lines = content.splitlines(keepends=True)
        norm_lines = [ln.lstrip(" \t").rstrip("\r\n") for ln in raw_lines]
        window = len(needle_lines)
        if window > len(norm_lines):
            return None

        line_offsets: List[int] = []
        acc = 0
        for ln in raw_lines:
            line_offsets.append(acc)
            acc += len(ln)
        line_offsets.append(acc)

        matches: List[Tuple[int, int]] = []
        for i in range(len(norm_lines) - window + 1):
            if norm_lines[i:i + window] == needle_lines:
                start_char = line_offsets[i]
                end_char = line_offsets[i + window]
                # Сохраняем завершающий перевод строки, если в needle его не было
                if not needle.endswith("\n") and end_char > start_char and content[end_char - 1] == "\n":
                    end_char -= 1
                    if end_char > start_char and content[end_char - 1] == "\r":
                        end_char -= 1
                matches.append((start_char, end_char))
                if len(matches) > 1:
                    return None  # Неоднозначно — отказываем для безопасности

        return matches[0] if len(matches) == 1 else None

    def as_dispatch_map(self) -> Dict[str, Callable[..., str]]:
        return {
            "list_files": self.list_files,
            "read_file": self.read_file,
            "search_in_driver": self.search_in_driver,
            "search_kernel_headers": self.search_kernel_headers,
            "read_kernel_header": self.read_kernel_header,
            "replace_source_text": self.replace_source_text,
            "write_source_file": self.write_source_file,
            "revert_file": self.revert_file,
            "build_driver": self.build_driver,
            "check_diff": self.check_diff,
        }


# Описание JSON-схемы инструментов для OpenAI / Ollama Tool Calling API
TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List source files and directories inside the driver directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative subdirectory path (default '.')"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read line-numbered source lines from a file inside the driver directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "max_lines": {"type": "integer", "minimum": 1, "maximum": 400},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_driver",
            "description": "Search (regex or text) across all .c/.h/Makefile/Kbuild files in the driver directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Function name, struct name, macro, or regex"},
                    "path": {"type": "string", "description": "Optional relative path filter (default '.')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_kernel_headers",
            "description": (
                "READ-ONLY search inside the target Linux kernel headers (e.g. include/linux, include/media, include/net) "
                "to check exact function signatures, macro arguments, or struct fields in this kernel version."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Identifier or regex to search in kernel headers"},
                    "subpath": {"type": "string", "description": "Subdirectory in kernel tree, default 'include/linux'"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_kernel_header",
            "description": "READ-ONLY: read lines from a header file inside the target Linux kernel tree (e.g. 'include/linux/string.h').",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "max_lines": {"type": "integer", "minimum": 1, "maximum": 300},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_source_text",
            "description": (
                "Replace an exact snippet in an existing .c or .h file in the driver. "
                "Include 2-3 surrounding lines for unique context and preserve Linux kernel TAB (\\t) indentation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "start_line": {"type": "integer"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_source_file",
            "description": "Fallback: overwrite an entire existing .c or .h file only when replace_source_text is impractical.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "revert_file",
            "description": "Revert a modified .c or .h file back to its clean baseline state via git checkout.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_driver",
            "description": "Compile the kernel driver against the target Linux kernel tree. Returns BUILD STATUS: PASS or FAIL.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_diff",
            "description": "Inspect git status, git diff, whitespace errors, and optional checkpatch style output.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ==============================================================================
# РАЗДЕЛ 6. УНИВЕРСАЛЬНЫЙ СИСТЕМНЫЙ ПРОМПТ ДЛЯ РЕМОНТА ЛЮБЫХ ДРАЙВЕРОВ LINUX
# ==============================================================================

def build_system_prompt(ctx: RepairContext) -> str:
    """
    Генерирует универсальный системный промпт без хардкода конкретного драйвера.
    Обучает модель правильной инженерной методике портирования модулей ядра Linux.
    """
    return f"""You are an expert autonomous Linux kernel out-of-tree driver repair agent.

ENVIRONMENT:
- Driver name: {ctx.driver_name}
- Driver source directory: {ctx.driver_dir}
- Target Linux kernel: Linux {ctx.kernel_version}
- Target kernel tree (READ-ONLY headers): {ctx.kernel_dir}

YOUR GOAL:
Fix compilation/build errors in the driver's `.c` / `.h` source files so that `build_driver` succeeds (`BUILD STATUS: PASS` with a valid `.ko` module) against Linux {ctx.kernel_version}, while preserving original driver logic and semantics.

ENGINEERING RULES & KERNEL PORTING PLAYBOOK:
1. FOCUS ON THE FIRST COMPILER ERROR FIRST:
   - In C, later errors are often cascading noise from an earlier syntax or type error.
2. NEVER GUESS KERNEL API SIGNATURES — LOOK THEM UP:
   - When an error mentions `implicit declaration of function`, `too many/few arguments`, `has no member named`, or `incompatible pointer type`, call `search_kernel_headers` and `read_kernel_header` on `{ctx.kernel_dir}/include/...` to see the exact signature in Linux {ctx.kernel_version}!
   - Common cross-kernel API migrations to watch for:
     * `strlcpy(dst, src, sz)` removed in Linux 6.8+ -> use `strscpy(dst, src, sz)`.
     * `class_create(THIS_MODULE, name)` changed in Linux 6.4+ -> `class_create(name)`.
     * `vma->vm_flags |= ...` changed in Linux 6.3+ -> `vm_flags_set(vma, ...)` / `vm_flags_clear(vma, ...)`.
     * `struct platform_driver .remove` changed from `int (*remove)(...)` to `void (*remove)(...)` in Linux 6.11+.
     * `struct file_operations` for `/proc` -> `struct proc_ops` (`proc_open`, `proc_read`, `proc_lseek`, `proc_release`).
     * `PDE_DATA(inode)` -> `pde_data(inode)`.
     * `netif_napi_add(dev, napi, poll, weight)` -> `netif_napi_add(dev, napi, poll)` or `netif_napi_add_weight(...)`.
     * ISO C90 `-Werror=declaration-after-statement`: variable declarations cannot appear after statements in a block. Best fix: move the declaration to the top of the function/block (or wrap the statements in a properly indented `{{ ... }}` block with BOTH opening `{{` and closing `}}`).
3. FIX ALL OCCURRENCES OF A BROKEN API AT ONCE:
   - Before editing, call `search_in_driver` for the broken function/field name so you fix all occurrences across the driver rather than fixing them one by one.
4. STRICT CODE HYGIENE:
   - Linux kernel C uses hard TAB (`\\t`) indentation (width 8). Match the surrounding indentation!
   - NEVER leave an unclosed `{{` or unmatched `}}`. If `replace_source_text` warns about brace balance or a patch causes a huge explosion of cascading errors, immediately inspect with `check_diff` or undo with `revert_file`.
   - NEVER modify `Makefile`, `Kbuild`, or kernel files.
   - NEVER suppress compiler warnings (`#pragma GCC diagnostic`, removing `-Werror`, etc.) or gut driver functionality into empty stubs.

WORKFLOW:
1. Read the initial build failure and inspect the relevant `.c` / `.h` lines with `read_file` (plus `search_in_driver` / `search_kernel_headers` as needed).
2. Apply the minimal, clean fix using `replace_source_text`.
3. Run `build_driver` to test compilation against Linux {ctx.kernel_version}.
4. Repeat if further errors remain. Once `BUILD STATUS: PASS`, run `check_diff` to confirm clean minimal changes, then summarize the root cause and fix.
"""


def build_default_user_task(ctx: RepairContext, files_listing: str, baseline_build_output: str) -> str:
    """
    Формирует стартовое сообщение для LLM, в которое УЖЕ включены список файлов драйвера
    и лог первой (упавшей) сборки. Это экономит 2 итерации на каждом драйвере!
    """
    return (
        f"Repair the Linux kernel driver `{ctx.driver_name}` so that it compiles cleanly "
        f"against Linux {ctx.kernel_version}.\n\n"
        f"=== DRIVER FILES ===\n{files_listing}\n\n"
        f"=== BASELINE BUILD OUTPUT ===\n{baseline_build_output}\n\n"
        "Start by reading the relevant source file(s) around the first compiler error "
        "(and searching kernel headers if an API changed), apply the minimal accurate fix "
        "to `.c`/`.h` files, verify with `build_driver` and `check_diff`, and summarize the root cause and fix."
    )


# ==============================================================================
# РАЗДЕЛ 7. ПАРСИНГ ВЫЗОВОВ ИНСТРУМЕНТОВ (NATIVE + TEXT FALLBACK ДЛЯ OLLAMA)
# ==============================================================================
# Почему нужен двойной парсер:
# Многие локальные модели в Ollama (включая qwen2.5-coder:14b) иногда возвращают
# вызов инструмента не в поле `message.tool_calls`, а прямо текстом в `message.content`
# в виде JSON: `{"name": "read_file", "arguments": {"path": "foo.c"}}` или внутри
# тегов `<tool_call>...</tool_call>`. Парсер ниже прозрачно понимает оба формата!
# ==============================================================================

def _normalize_tool_dict(obj: Any, call_id: str, valid_tools: set[str]) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    # Поддержка вложенного формата {"function": {"name": ..., "arguments": ...}}
    if "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]

    name = obj.get("name")
    if not isinstance(name, str) or name not in valid_tools:
        return None

    # Некоторые модели пишут "parameters" вместо "arguments"
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None

    return {"id": call_id, "name": name, "arguments": args}


def extract_text_tool_calls(content: str, iteration: int, valid_tools: set[str]) -> List[Dict[str, Any]]:
    """Ищет JSON-вызовы инструментов внутри обычного текстового ответа модели."""
    if not content:
        return []

    decoder = json.JSONDecoder()
    calls: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()

    idx = 0
    length = len(content)
    while idx < length:
        brace_pos = content.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_offset = decoder.raw_decode(content[brace_pos:])
            call = _normalize_tool_dict(obj, f"text_{iteration}_{brace_pos}", valid_tools)
            if call is not None:
                sig = (call["name"], json.dumps(call["arguments"], sort_keys=True))
                if sig not in seen:
                    seen.add(sig)
                    call["native"] = False
                    calls.append(call)
                idx = brace_pos + end_offset
                continue
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1

    return calls


def extract_tool_calls(message: Any, iteration: int, valid_tools: set[str]) -> List[Dict[str, Any]]:
    """Извлекает вызовы инструментов из ответа API (сначала нативные, затем текстовые)."""
    native_calls = getattr(message, "tool_calls", None) or []
    if native_calls:
        parsed: List[Dict[str, Any]] = []
        for i, tc in enumerate(native_calls):
            try:
                raw_args = tc.function.arguments or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if isinstance(args, dict):
                    parsed.append({
                        "id": tc.id or f"native_{iteration}_{i}",
                        "name": tc.function.name,
                        "arguments": args,
                        "native": True,
                    })
            except (json.JSONDecodeError, TypeError, AttributeError) as exc:
                print(f"  [ОШИБКА ПАРСЕРА TOOL_CALL] {exc}")
        if parsed:
            return parsed

    return extract_text_tool_calls(message.content or "", iteration, valid_tools)


# ==============================================================================
# РАЗДЕЛ 8. ГЛАВНЫЙ ЦИКЛ РЕМОНТА ОДНОГО ДРАЙВЕРА НА ОДНОМ ЯДРЕ
# ==============================================================================

def repair_driver_on_kernel(
    client: Any,
    model: str,
    ctx: RepairContext,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    custom_task: Optional[str] = None,
    skip_prebuild: bool = False,
    num_ctx: int = DEFAULT_NUM_CTX,
    is_ollama: bool = True,
) -> Dict[str, Any]:
    """
    Полный цикл ремонта одного драйвера (`ctx.driver_dir`) под одно ядро (`ctx.kernel_dir`).
    Возвращает подробный словарь `summary` (который также сохраняется в `summary.json`).
    """
    ctx.log_dir.mkdir(parents=True, exist_ok=True)
    ctx.result_dir.mkdir(parents=True, exist_ok=True)
    ensure_git_repository(ctx.driver_dir)

    transcript_path = ctx.log_dir / "transcript.json"
    events_path = ctx.log_dir / "events.jsonl"

    toolbox = DriverRepairToolbox(ctx)
    dispatch = toolbox.as_dispatch_map()
    valid_tool_names = set(dispatch.keys())
    workflow = WorkflowState()

    transcript: List[Dict[str, Any]] = []
    started_at = time.time()
    prompt_tokens = 0
    completion_tokens = 0

    def record_event(iteration_no: int, tool_name: str, arguments: Dict[str, Any], result: str, native: bool) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "iteration": iteration_no,
            "tool": tool_name,
            "arguments": arguments,
            "result": result,
            "native": native,
        }
        with events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        transcript.append({
            "iteration": iteration_no,
            "type": "tool_call",
            "tool": tool_name,
            "arguments": arguments,
            "result": result,
            "native": native,
            "workflow": workflow.to_dict(),
        })

    print("\n" + "=" * 72)
    print(f"ЗАПУСК РЕМОНТА: {ctx.driver_name}  --->  Linux {ctx.kernel_version}")
    print(f"Run ID        : {ctx.run_id}")
    print(f"Рабочая папка : {ctx.driver_dir}")
    print(f"Папка ядра    : {ctx.kernel_dir}")
    print("=" * 72)

    # --------------------------------------------------------------------------
    # ШАГ 0: Автоматическая базовая сборка ДО вызова нейросети
    # --------------------------------------------------------------------------
    baseline_error_summary = ""
    if not skip_prebuild:
        print("\n[ШАГ 0] Проверка базовой сборки драйвера до запуска LLM...")
        files_listing = toolbox.list_files(".")
        baseline_log = toolbox.build_driver()
        record_event(0, "build_driver", {"phase": "baseline_precheck"}, baseline_log, True)

        workflow.baseline_checked = True
        b_analysis = toolbox.last_build_analysis or {}
        workflow.last_error_count = b_analysis.get("error_count", 0)
        first_errs = b_analysis.get("first_errors") or []
        if first_errs:
            baseline_error_summary = first_errs[0][:240]

        if b_analysis.get("success"):
            workflow.baseline_passed = True
            workflow.built_modules = b_analysis.get("built_modules", [])
            print(f"[ГОТОВО] Драйвер `{ctx.driver_name}` УЖЕ успешно собирается на Linux {ctx.kernel_version} без правок!")
            return _finalize_run(
                ctx=ctx,
                model=model,
                task=custom_task or "(automatic baseline precheck)",
                status="already_passes",
                workflow=workflow,
                transcript=transcript,
                transcript_path=transcript_path,
                started_at=started_at,
                iterations_used=0,
                prompt_tokens=0,
                completion_tokens=0,
                baseline_error=baseline_error_summary,
                agent_explanation="Driver already compiles cleanly against target kernel without modifications.",
            )
        task_prompt = custom_task or build_default_user_task(ctx, files_listing, baseline_log)
    else:
        task_prompt = custom_task or (
            f"Repair the driver `{ctx.driver_name}` so it compiles cleanly against Linux {ctx.kernel_version}."
        )

    # --------------------------------------------------------------------------
    # ЦИКЛ РАБОТЫ LLM-АГЕНТА (ИТЕРАЦИИ 1 .. max_iterations)
    # --------------------------------------------------------------------------
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(ctx)},
        {"role": "user", "content": task_prompt},
    ]

    status = "max_iterations_reached"
    agent_explanation = ""
    no_tool_responses = 0
    last_call_sig: Optional[Tuple[str, str, str]] = None
    consecutive_identical_calls = 0
    iteration = 0

    for iteration in range(1, max_iterations + 1):
        print(f"\n--- [Итерация {iteration}/{max_iterations}] ({ctx.driver_name} @ Linux {ctx.kernel_version}) ---")
        try:
            req_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": TOOLS_SCHEMA,
                "temperature": 0.1,
            }
            # В Ollama контекст по умолчанию всего 2048–4096 токенов, из-за чего
            # обрезается системный промпт и первые ошибки сборки. На GPU 16 ГБ
            # qwen2.5-coder:14b спокойно помещается с num_ctx=16384 (~12 ГБ VRAM).
            if is_ollama and num_ctx > 0:
                req_kwargs["extra_body"] = {"options": {"num_ctx": num_ctx}}
            response = client.chat.completions.create(**req_kwargs)
        except Exception as exc:
            # Если сторонний OpenAI-сервер не принял extra_body.options — повторяем чисто
            if is_ollama and "extra_body" in req_kwargs:
                try:
                    req_kwargs.pop("extra_body", None)
                    is_ollama = False
                    response = client.chat.completions.create(**req_kwargs)
                except Exception as retry_exc:
                    print(f"  [ОШИБКА LLM API] {retry_exc!r}")
                    status = "api_error"
                    agent_explanation = f"LLM API Error: {retry_exc}"
                    break
            else:
                print(f"  [ОШИБКА LLM API] {exc!r}")
                status = "api_error"
                agent_explanation = f"LLM API Error: {exc}"
                break

        message = response.choices[0].message
        if response.usage:
            prompt_tokens += response.usage.prompt_tokens or 0
            completion_tokens += response.usage.completion_tokens or 0

        calls = extract_tool_calls(message, iteration, valid_tool_names)
        native_calls = getattr(message, "tool_calls", None) or []

        # Сохраняем ответ ассистента в историю диалога
        if native_calls:
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": c.id or f"native_{iteration}_{i}",
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": c.function.arguments,
                        },
                    }
                    for i, c in enumerate(native_calls)
                ],
            })
        else:
            messages.append({
                "role": "assistant",
                "content": message.content or "",
            })

        # Случай А: Модель ответила текстом и НЕ вызвала ни одного инструмента
        if not calls:
            no_tool_responses += 1
            text_reply = (message.content or "").strip()
            print("  [Ответ модели без вызова инструментов]:")
            print("  " + (text_reply[:600].replace("\n", "\n  ") if text_reply else "(пустой ответ)"))

            transcript.append({
                "iteration": iteration,
                "type": "non_tool_response",
                "content": text_reply,
                "workflow": workflow.to_dict(),
            })

            # Если сборка УЖЕ прошла и diff чистый — отлично, модель написала финальный отчёт!
            if workflow.source_modified and workflow.build_pass and workflow.diff_clean:
                status = "repaired"
                agent_explanation = text_reply
                break

            if no_tool_responses >= MAX_NO_TOOL_RESPONSES:
                status = "incomplete_no_tool_call"
                agent_explanation = text_reply
                print("  [СТОП] Модель несколько раз подряд не вызвала инструменты до завершения ремонта.")
                break

            # Подсказываем модели, какого конкретно шага не хватает для завершения
            todo: List[str] = []
            if not workflow.source_modified:
                todo.append("apply a fix to `.c`/`.h` using `replace_source_text`")
            if not workflow.build_pass:
                todo.append("compile the driver with `build_driver` until `BUILD STATUS: PASS`")
            messages.append({
                "role": "user",
                "content": (
                    "You did not call any tool, and the repair is not yet verified. "
                    "Please call the next tool now to: " + " and ".join(todo) + "."
                ),
            })
            continue

        # Случай Б: Выполняем все вызванные моделью инструменты
        no_tool_responses = 0
        text_fallback_outputs: List[str] = []

        for call in calls:
            name = call["name"]
            arguments = call["arguments"]
            call_id = call["id"]
            is_native = bool(call.get("native", False))

            # Проверяем, не зациклилась ли модель на абсолютно одинаковом вызове
            # при неизменном состоянии исходников (`fingerprint`)
            fingerprint = get_source_fingerprint(ctx.driver_dir)
            sig = (name, json.dumps(arguments, sort_keys=True), fingerprint)
            if sig == last_call_sig:
                consecutive_identical_calls += 1
            else:
                consecutive_identical_calls = 0
                last_call_sig = sig

            print(f"  [ИНСТРУМЕНТ] {name}({json.dumps(arguments, ensure_ascii=False)})")

            if consecutive_identical_calls >= 2:
                result = (
                    f"LOOP DETECTED: You called `{name}` with identical arguments 3 times in a row "
                    "without any source change. Read more context or try a different action."
                )
            elif name not in dispatch:
                result = f"Unknown tool: {name}"
            else:
                try:
                    result = str(dispatch[name](**arguments))
                except TypeError as exc:
                    result = f"Invalid arguments for `{name}`: {exc}"
                except Exception as exc:
                    result = f"Tool execution error ({type(exc).__name__}): {exc}"

            if len(result) > TOOL_RESULT_LIMIT:
                result = result[:TOOL_RESULT_LIMIT] + "\n...[Tool output truncated]..."

            # Обновляем состояние прогресса (WorkflowState) после каждого инструмента
            if name in {"replace_source_text", "write_source_file", "revert_file"}:
                has_diff = bool(run_git(ctx.driver_dir, "diff", "--name-only").stdout.strip())
                workflow.source_modified = has_diff
                workflow.build_pass = False
                workflow.diff_clean = False

            elif name == "build_driver":
                b_info = toolbox.last_build_analysis or {}
                workflow.last_error_count = b_info.get("error_count", 0)
                has_diff = bool(run_git(ctx.driver_dir, "diff", "--name-only").stdout.strip())
                workflow.source_modified = has_diff

                if b_info.get("success") and has_diff:
                    workflow.build_pass = True
                    workflow.built_modules = b_info.get("built_modules", [])
                    # Автоматически проверяем git diff сразу после успешной сборки!
                    # Модели не нужно тратить лишние итерации только ради формальной галочки.
                    diff_check = run_git(ctx.driver_dir, "diff", "--")
                    if diff_check.stdout.strip():
                        workflow.diff_clean = True
                else:
                    workflow.build_pass = False

            elif name == "check_diff":
                has_diff = bool(run_git(ctx.driver_dir, "diff", "--").stdout.strip())
                workflow.source_modified = has_diff
                if workflow.build_pass and has_diff:
                    workflow.diff_clean = True

            record_event(iteration, name, arguments, result, is_native)
            transcript_path.write_text(
                json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            if is_native:
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": result,
                })
            else:
                text_fallback_outputs.append(f"Tool `{name}` output:\n{result}")

        if text_fallback_outputs:
            messages.append({
                "role": "user",
                "content": "\n\n".join(text_fallback_outputs),
            })

        # Если правка внесена, модуль реально собрался (`*.ko` создан) и `git diff` подтверждён — победа!
        if workflow.source_modified and workflow.build_pass and workflow.diff_clean:
            status = "repaired"
            agent_explanation = (message.content or "").strip() or "Verified build PASS after source modification."
            print(
                f"\n[УСПЕХ] Драйвер `{ctx.driver_name}` успешно исправлен и собран под Linux {ctx.kernel_version}! "
                f"Модули: {', '.join(workflow.built_modules)}"
            )
            break

    return _finalize_run(
        ctx=ctx,
        model=model,
        task=task_prompt,
        status=status,
        workflow=workflow,
        transcript=transcript,
        transcript_path=transcript_path,
        started_at=started_at,
        iterations_used=iteration,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        baseline_error=baseline_error_summary,
        agent_explanation=agent_explanation,
    )


def _finalize_run(
    ctx: RepairContext,
    model: str,
    task: str,
    status: str,
    workflow: WorkflowState,
    transcript: List[Dict[str, Any]],
    transcript_path: Path,
    started_at: float,
    iterations_used: int,
    prompt_tokens: int,
    completion_tokens: int,
    baseline_error: str,
    agent_explanation: str,
) -> Dict[str, Any]:
    """Сохраняет итоговый патч (`final.diff`), `git_status.txt`, `transcript.json` и `summary.json`."""
    duration = round(time.time() - started_at, 2)
    final_diff = run_git(ctx.driver_dir, "diff", "--").stdout
    git_status = run_git(ctx.driver_dir, "status", "--short").stdout
    changed_files = [
        ln.strip()
        for ln in run_git(ctx.driver_dir, "diff", "--name-only").stdout.splitlines()
        if ln.strip()
    ]

    diff_path = ctx.result_dir / "final.diff"
    diff_path.write_text(final_diff, encoding="utf-8")
    (ctx.result_dir / "git_status.txt").write_text(git_status, encoding="utf-8")
    transcript_path.write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary: Dict[str, Any] = {
        "run_id": ctx.run_id,
        "driver_name": ctx.driver_name,
        "source_driver_dir": str(ctx.source_driver_dir),
        "working_driver_dir": str(ctx.driver_dir),
        "kernel_version": ctx.kernel_version,
        "kernel_dir": str(ctx.kernel_dir),
        "model": model,
        "status": status,  # "already_passes" | "repaired" | "max_iterations_reached" | "incomplete_no_tool_call" | "api_error"
        "build_works_at_end": bool(workflow.baseline_passed or workflow.build_pass),
        "duration_seconds": duration,
        "iterations_used": iterations_used,
        "build_attempts": ctx.build_attempt,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "changed_files": changed_files,
        "built_modules": workflow.built_modules,
        "baseline_first_error": baseline_error,
        "remaining_error_count": 0 if (workflow.baseline_passed or workflow.build_pass) else workflow.last_error_count,
        "workflow_verification": workflow.to_dict(),
        "final_diff_path": str(diff_path),
        "log_dir": str(ctx.log_dir),
        "agent_notes": agent_explanation[:2000],
        "task": task[:2000],
    }

    (ctx.result_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "-" * 72)
    print(
        f"ИТОГ [{ctx.driver_name} @ Linux {ctx.kernel_version}]: status={status.upper()} | "
        f"итераций={iterations_used} | время={duration}с | токенов={summary['total_tokens']}"
    )
    if changed_files:
        print(f"Изменённые файлы: {', '.join(changed_files)} (патч: {diff_path})")
    print("-" * 72)
    return summary


# ==============================================================================
# РАЗДЕЛ 9. ПАКЕТНЫЙ РЕЖИМ: МАТРИЦА «МНОГО ДРАЙВЕРОВ × МНОГО ЯДЕР LINUX»
# ==============================================================================

def discover_subdirectories(parent_dir: Path) -> List[Path]:
    """Находит все подпапки первого уровня (например, все ядра в `kernels/`)."""
    if not parent_dir.is_dir():
        raise RuntimeError(f"Директория не найдена: {parent_dir}")
    return sorted(p for p in parent_dir.iterdir() if p.is_dir() and not p.name.startswith("."))


def discover_driver_targets(parent_dir: Path) -> List[Path]:
    """
    Умно находит папки драйверов внутри `parent_dir`.
    Поддерживает ОБА формата раскладки:
    1) Плоский (`drivers/r8168`, `drivers/v4l2loopback`) — когда драйвер лежит сразу в подпапке.
    2) Двухуровневый из `dataset/download_manager.py` (`drivers/v4l2loopback/v0.12.7`,
       `drivers/v4l2loopback/v0.15.4`) — когда папка драйвера содержит только подпапки версий!
    """
    if not parent_dir.is_dir():
        raise RuntimeError(f"Директория драйверов не найдена: {parent_dir}")

    targets: List[Path] = []
    for child in sorted(parent_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        has_root_files = any(item.is_file() for item in child.iterdir())
        subdirs = sorted(item for item in child.iterdir() if item.is_dir() and not item.name.startswith("."))
        # Если в папке `drivers/<name>` нет файлов в корне, а внутри лежат подпапки версий — разворачиваем их
        if not has_root_files and subdirs:
            targets.extend(subdirs)
        else:
            targets.append(child)
    return targets


def format_cell_status(summary: Optional[Dict[str, Any]]) -> str:
    """Короткая и наглядная строка для ячейки таблицы `Драйвер × Ядро`."""
    if not summary:
        return "SKIPPED"
    st = summary["status"]
    iters = summary["iterations_used"]
    if st == "already_passes":
        return "OK (baseline)"
    if st == "repaired":
        return f"FIXED ({iters} it)"
    if st == "invalid_setup":
        return "SETUP_ERR"
    errs = summary.get("remaining_error_count")
    err_tag = f", {errs} err" if errs is not None else ""
    return f"FAIL ({st[:10]}{err_tag})"


def save_and_print_matrix_report(
    batch_id: str,
    batch_dir: Path,
    driver_names: List[str],
    kernel_labels: List[str],
    grid: Dict[Tuple[str, str], Dict[str, Any]],
    all_summaries: List[Dict[str, Any]],
) -> None:
    """
    Строит и сохраняет итоговый матричный отчёт сразу в 3 форматах:
    1) Красивая таблица в терминале + `matrix_report.md` (Markdown с путями к патчам!)
    2) `matrix_report.csv` (удобно открыть в Excel / Google Sheets / pandas)
    3) `matrix_report.json` (полные машиночитаемые данные всех запусков)
    """
    batch_dir.mkdir(parents=True, exist_ok=True)

    # 1. Считаем общую статистику
    total_pairs = len(all_summaries)
    already_ok = sum(1 for s in all_summaries if s["status"] == "already_passes")
    repaired_ok = sum(1 for s in all_summaries if s["status"] == "repaired")
    failed_cnt = total_pairs - already_ok - repaired_ok

    # 2. Печатаем ASCII-таблицу в консоль
    first_col_w = max([len("Driver"), *[len(d) for d in driver_names]], default=12) + 2
    col_widths = {
        k: max([len(k), *[len(format_cell_status(grid.get((d, k)))) for d in driver_names]], default=14) + 2
        for k in kernel_labels
    }

    header_line = "Driver".ljust(first_col_w) + "| " + " | ".join(k.ljust(col_widths[k]) for k in kernel_labels)
    sep_line = "-" * first_col_w + "+-" + "-+-".join("-" * col_widths[k] for k in kernel_labels)

    table_lines = [header_line, sep_line]
    for d in driver_names:
        row = d.ljust(first_col_w) + "| " + " | ".join(
            format_cell_status(grid.get((d, k))).ljust(col_widths[k]) for k in kernel_labels
        )
        table_lines.append(row)

    ascii_table = "\n".join(table_lines)

    print("\n" + "=" * 80)
    print(f"СВОДНАЯ МАТРИЦА РЕМОНТА ДРАЙВЕРОВ (Batch: {batch_id})")
    print("=" * 80)
    print(ascii_table)
    print("-" * 80)
    print(
        f"Всего пар (драйвер × ядро): {total_pairs} | "
        f"Собрались сразу: {already_ok} | "
        f"Исправлены агентом: {repaired_ok} | "
        f"Не исправлены: {failed_cnt}"
    )

    # 3. Сохраняем CSV
    csv_path = batch_dir / "matrix_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["driver", *kernel_labels])
        for d in driver_names:
            writer.writerow([d, *[format_cell_status(grid.get((d, k))) for k in kernel_labels]])

    # 4. Сохраняем JSON
    json_path = batch_dir / "matrix_report.json"
    json_payload = {
        "batch_id": batch_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "totals": {
            "total_pairs": total_pairs,
            "already_passes": already_ok,
            "repaired": repaired_ok,
            "working_after_agent": already_ok + repaired_ok,
            "failed": failed_cnt,
        },
        "drivers": driver_names,
        "kernels": kernel_labels,
        "runs": all_summaries,
    }
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Сохраняем подробный Markdown-отчёт
    md_path = batch_dir / "matrix_report.md"
    md_lines = [
        f"# Отчёт ремонта драйверов Linux (`{batch_id}`)",
        "",
        f"- **Всего проверено пар (драйвер × ядро):** {total_pairs}",
        f"- **Собрались изначально (`already_passes`):** {already_ok}",
        f"- **Успешно исправлены агентом (`repaired`):** {repaired_ok}",
        f"- **Итого работают после агента:** {already_ok + repaired_ok} / {total_pairs}",
        f"- **Не удалось исправить:** {failed_cnt}",
        "",
        "## Матрица совместимости и ремонта",
        "",
        "| Драйвер | " + " | ".join(kernel_labels) + " |",
        "| :--- | " + " | ".join(":---:" for _ in kernel_labels) + " |",
    ]
    for d in driver_names:
        cells = [format_cell_status(grid.get((d, k))) for k in kernel_labels]
        md_lines.append(f"| `{d}` | " + " | ".join(cells) + " |")

    md_lines.extend(["", "## Детали по каждому запуску", ""])
    for s in all_summaries:
        md_lines.append(
            f"- **`{s['driver_name']}` на Linux `{s['kernel_version']}`** — `{s['status']}` "
            f"(итераций: {s['iterations_used']}, время: {s['duration_seconds']}с, "
            f"токенов: {s['total_tokens']})"
        )
        if s.get("baseline_first_error"):
            md_lines.append(f"  - Первая ошибка базы: `{s['baseline_first_error']}`")
        if s.get("changed_files"):
            md_lines.append(f"  - Патч: `{s['final_diff_path']}` (файлы: {', '.join(s['changed_files'])})")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Отчёты сохранены в папку: {batch_dir}")
    print(f"  - Markdown : {md_path}")
    print(f"  - CSV      : {csv_path}")
    print(f"  - JSON     : {json_path}")
    print("=" * 80)


def run_batch_matrix(
    client: Any,
    model: str,
    driver_dirs: List[Path],
    kernel_dirs: List[Path],
    project_root: Path,
    max_iterations: int,
    make_jobs: int,
    keep_sandboxes: bool = True,
    num_ctx: int = DEFAULT_NUM_CTX,
    is_ollama: bool = True,
) -> Dict[str, Any]:
    """
    Прогоняет список драйверов по списку ядер Linux.
    Каждая пара `(driver, kernel)` получает собственную песочницу в `workspaces/<batch_id>/`,
    чтобы правки под одно ядро никогда не ломали и не загрязняли проверку под другое ядро!
    """
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    batch_result_dir = project_root / "results" / "batches" / batch_id
    workspaces_root = project_root / "workspaces" / batch_id

    # Заранее проверяем ядра и определяем их версии
    prepared_kernels: List[Tuple[Path, str, str]] = []  # (path, version, column_label)
    seen_labels: set[str] = set()
    for kdir in kernel_dirs:
        kdir = kdir.resolve()
        ok, reason = validate_kernel_dir(kdir)
        if not ok:
            print(f"[ПРОПУСК ЯДРА] {reason}")
            continue
        kver = detect_kernel_version(kdir)
        label = f"linux-{kver}"
        if label in seen_labels:
            label = f"{kdir.name} ({kver})"
        seen_labels.add(label)
        prepared_kernels.append((kdir, kver, label))

    if not prepared_kernels:
        raise RuntimeError("Не найдено ни одного валидного подготовленного дерева ядра Linux!")

    driver_names: List[str] = []
    kernel_labels = [lbl for _, _, lbl in prepared_kernels]
    grid: Dict[Tuple[str, str], Dict[str, Any]] = {}
    all_summaries: List[Dict[str, Any]] = []

    total_jobs = len(driver_dirs) * len(prepared_kernels)
    job_idx = 0

    for ddir in driver_dirs:
        ddir = ddir.resolve()
        dname = format_driver_display_name(ddir)
        if dname in driver_names:
            dname = f"{dname}_{len(driver_names) + 1}"
        driver_names.append(dname)

        drv_ok, drv_reason = validate_driver_dir(ddir)
        for kdir, kver, klabel in prepared_kernels:
            job_idx += 1
            safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{dname}__{klabel}")
            run_id = f"{batch_id}__{safe_slug}"

            print(f"\n>>> [ЗАДАЧА {job_idx}/{total_jobs}] Драйвер `{dname}` на ядре `{klabel}` <<<")

            if not drv_ok:
                print(f"  [ПРОПУСК ДРАЙВЕРА] {drv_reason}")
                bad_summary = {
                    "run_id": run_id,
                    "driver_name": dname,
                    "source_driver_dir": str(ddir),
                    "working_driver_dir": str(ddir),
                    "kernel_version": kver,
                    "kernel_dir": str(kdir),
                    "model": model,
                    "status": "invalid_setup",
                    "build_works_at_end": False,
                    "duration_seconds": 0.0,
                    "iterations_used": 0,
                    "build_attempts": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "changed_files": [],
                    "built_modules": [],
                    "baseline_first_error": drv_reason,
                    "remaining_error_count": None,
                    "final_diff_path": "",
                }
                grid[(dname, klabel)] = bad_summary
                all_summaries.append(bad_summary)
                continue

            sandbox_dir = prepare_isolated_sandbox(ddir, workspaces_root / safe_slug)
            ctx = RepairContext(
                run_id=run_id,
                driver_name=dname,
                source_driver_dir=ddir,
                driver_dir=sandbox_dir,
                kernel_dir=kdir,
                kernel_version=kver,
                log_dir=project_root / "logs" / "agent_runs" / run_id,
                result_dir=project_root / "results" / "agent_runs" / run_id,
                make_jobs=make_jobs,
                is_isolated=True,
            )

            summary = repair_driver_on_kernel(
                client=client,
                model=model,
                ctx=ctx,
                max_iterations=max_iterations,
                num_ctx=num_ctx,
                is_ollama=is_ollama,
            )
            grid[(dname, klabel)] = summary
            all_summaries.append(summary)

            if not keep_sandboxes and sandbox_dir.exists():
                shutil.rmtree(sandbox_dir, ignore_errors=True)

    save_and_print_matrix_report(
        batch_id=batch_id,
        batch_dir=batch_result_dir,
        driver_names=driver_names,
        kernel_labels=kernel_labels,
        grid=grid,
        all_summaries=all_summaries,
    )
    return {"batch_id": batch_id, "batch_dir": str(batch_result_dir), "runs": all_summaries}


# ==============================================================================
# РАЗДЕЛ 10. CLI (АРГУМЕНТЫ КОМАНДНОЙ СТРОКИ И ИНТЕРАКТИВНЫЙ РЕЖИМ)
# ==============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Автономный LLM-агент для ремонта драйверов ядра Linux (одиночный и матричный режимы).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Примеры использования:\n"
            "  # Прогнать ВСЕ драйверы из ./drivers на ВСЕХ ядрах из ./kernels:\n"
            "  python3 agent.py --drivers-dir ./drivers --kernels-dir ./kernels\n\n"
            "  # Починить один драйвер под конкретное ядро (в изолированной песочнице):\n"
            "  python3 agent.py --driver ./drivers/v4l2loopback --kernel ./kernels/linux-6.12 --isolate\n\n"
            "  # Починить один драйвер прямо на месте (in-place):\n"
            "  python3 agent.py --driver ./experiments/independent/strlcpy --kernel ./kernels/linux-6.12\n"
        ),
    )

    # Выбор драйверов на диске
    parser.add_argument("--driver", type=Path, help="Путь к папке одного драйвера")
    parser.add_argument("--drivers", type=Path, nargs="+", help="Список путей к нескольким драйверам")
    parser.add_argument("--drivers-dir", type=Path, help="Папка с драйверами (поддерживает и drivers/<name>, и drivers/<name>/<ver>)")

    # Автоматическая загрузка драйверов напрямую из базы AUR DKMS (dataset/drivers.db)
    parser.add_argument("--from-db", action="store_true", help="Автоматически скачать драйверы из базы dataset/drivers.db (100 драйверов AUR DKMS) и запустить ремонт")
    parser.add_argument("--db-drivers", type=str, nargs="+", help="Имена драйверов из базы dataset/drivers.db (например: v4l2loopback r8168 it87)")
    parser.add_argument("--top-drivers", type=int, help="Взять топ-N самых популярных драйверов из dataset/drivers.db")
    parser.add_argument("--subsystem", type=str, help="Фильтр подсистемы из базы (например: 'Wireless', 'Media', 'HWMON', 'Input')")
    parser.add_argument("--versions-per-driver", type=int, default=1, help="Сколько версий брать на каждый драйвер из базы (по умолчанию: 1)")
    parser.add_argument("--version-strategy", choices=["latest", "older", "spread"], default="latest", help="Стратегия выбора версий из базы: latest (свежие), older (старые — чаще ломаются на новых ядрах!), spread (срез истории)")
    parser.add_argument("--exclude-drivers", type=str, nargs="*", default=[], help="Исключить драйверы по имени (например: nvidia-open-beta vmware-host-modules)")

    # Выбор ядер Linux
    parser.add_argument("--kernel", type=Path, help="Путь к папке одного подготовленного дерева ядра Linux")
    parser.add_argument("--kernels", type=Path, nargs="+", help="Список путей к нескольким ядрам Linux")
    parser.add_argument("--kernels-dir", type=Path, help="Папка, внутри которой лежат подпапки с ядрами Linux")

    # Настройки модели и цикла
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Имя модели LLM (по умолчанию: {DEFAULT_MODEL})")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"URL OpenAI/Ollama API (по умолчанию: {DEFAULT_BASE_URL})")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="API ключ (для Ollama подходит 'ollama')")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help=f"Размер контекста Ollama num_ctx (по умолчанию {DEFAULT_NUM_CTX} под 16 ГБ VRAM)")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS, help="Максимум итераций агента на 1 запуск")
    parser.add_argument("-j", "--jobs", type=int, default=max(1, os.cpu_count() or 4), help="Потоки сборки make -jN")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT, help="Корневая папка для сохранения logs/ и results/")

    # Режимы работы
    parser.add_argument("--isolate", action="store_true", help="В одиночном режиме копировать драйвер в чистую песочницу")
    parser.add_argument("--clean-sandboxes", action="store_true", help="Удалять временные песочницы после завершения запуска (патчи в results/ остаются)")
    parser.add_argument("--interactive", action="store_true", help="Включить ручной ввод текста задачи в консоли (до строки END)")
    parser.add_argument("--task", type=str, default=None, help="Свой текст задания для агента (опционально)")

    return parser.parse_args(argv)


def interactive_loop(
    client: OpenAI,
    args: argparse.Namespace,
    driver_dir: Path,
    kernel_dir: Path,
    project_root: Path,
) -> None:
    """Классический интерактивный режим (для обратной совместимости с прежним запуском)."""
    kver = detect_kernel_version(kernel_dir)
    print("=" * 68)
    print("LINUX KERNEL DRIVER REPAIR AGENT (ИНТЕРАКТИВНЫЙ РЕЖИМ)")
    print("=" * 68)
    print("Модель  :", args.model)
    print("Драйвер :", driver_dir)
    print("Ядро    : Linux", kver, f"({kernel_dir})")
    print("\nВведите задание (или нажмите Enter и напишите AUTO для авто-ремонта).")
    print("Напишите END на отдельной строке для отправки или EXIT для выхода.")

    while True:
        print("\nЗадание (завершите строкой END):")
        lines: List[str] = []
        while True:
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                print("\nВыход.")
                return
            if line.strip() == "EXIT":
                return
            if line.strip() == "END":
                break
            lines.append(line)

        raw_task = "\n".join(lines).strip()
        custom_task = None if raw_task in {"", "AUTO"} else raw_task

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        work_dir = (
            prepare_isolated_sandbox(driver_dir, project_root / "workspaces" / run_id / driver_dir.name)
            if args.isolate
            else driver_dir
        )
        ctx = RepairContext(
            run_id=run_id,
            driver_name=driver_dir.name,
            source_driver_dir=driver_dir,
            driver_dir=work_dir,
            kernel_dir=kernel_dir,
            kernel_version=kver,
            log_dir=project_root / "logs" / "agent_runs" / run_id,
            result_dir=project_root / "results" / "agent_runs" / run_id,
            make_jobs=args.jobs,
            is_isolated=args.isolate,
        )
        repair_driver_on_kernel(
            client=client,
            model=args.model,
            ctx=ctx,
            max_iterations=args.max_iterations,
            custom_task=custom_task,
        )


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root.expanduser().resolve()

    # Собираем список драйверов: сначала из базы AUR DKMS (если включён --from-db), затем с диска
    driver_list: List[Path] = []
    use_db = bool(args.from_db or args.db_drivers or args.top_drivers or args.subsystem)
    if use_db:
        from dataset.download_manager import DEFAULT_DB_PATH, ensure_drivers_downloaded

        db_path = project_root / "dataset" / "drivers.db"
        if not db_path.is_file():
            db_path = DEFAULT_DB_PATH
        downloaded = ensure_drivers_downloaded(
            db_path=db_path,
            output_root=project_root / "drivers",
            driver_names=args.db_drivers,
            subsystem=args.subsystem,
            top_n=args.top_drivers,
            versions_per_driver=args.versions_per_driver,
            strategy=args.version_strategy,
            exclude_drivers=args.exclude_drivers,
        )
        driver_list.extend(p.resolve() for p in downloaded)

    if args.drivers_dir:
        driver_list.extend(discover_driver_targets(args.drivers_dir.expanduser().resolve()))
    if args.drivers:
        driver_list.extend(p.expanduser().resolve() for p in args.drivers)
    if args.driver:
        driver_list.append(args.driver.expanduser().resolve())

    # Собираем список ядер Linux
    kernel_list: List[Path] = []
    if args.kernels_dir:
        kernel_list.extend(discover_subdirectories(args.kernels_dir.expanduser().resolve()))
    if args.kernels:
        kernel_list.extend(p.expanduser().resolve() for p in args.kernels)
    if args.kernel:
        kernel_list.append(args.kernel.expanduser().resolve())

    # Фоллбэк на переменные окружения / стандартные пути старой версии, если флаги не переданы
    if not driver_list:
        env_exp = os.environ.get("EXPERIMENT_ROOT")
        default_drv = Path(env_exp) if env_exp else (project_root / "experiments/independent/declaration-warning")
        driver_list.append(default_drv.expanduser().resolve())

    if not kernel_list:
        env_kern = os.environ.get("KERNEL_DIR")
        if env_kern:
            kernel_list.append(Path(env_kern).expanduser().resolve())
        elif (project_root / "kernels").is_dir() and len(driver_list) > 1:
            # Если драйверов много и есть папка kernels/ — берём все ядра оттуда
            kernel_list.extend(discover_subdirectories(project_root / "kernels"))
        else:
            kernel_list.append((project_root / "kernels/linux-6.1").resolve())

    if OpenAI is None:
        print(
            "[ОШИБКА] Не установлен пакет `openai`. Установите его командой: pip install openai",
            file=sys.stderr,
        )
        return 1

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    is_ollama = ("11434" in args.base_url) or (args.api_key.lower() == "ollama")

    # Режим 1: Матричный пакетный прогон (несколько драйверов/ядер или запуск из базы --from-db)
    is_batch = (len(driver_list) > 1) or (len(kernel_list) > 1) or bool(args.drivers_dir) or bool(args.kernels_dir) or use_db
    if is_batch:
        run_batch_matrix(
            client=client,
            model=args.model,
            driver_dirs=driver_list,
            kernel_dirs=kernel_list,
            project_root=project_root,
            max_iterations=args.max_iterations,
            make_jobs=args.jobs,
            keep_sandboxes=not args.clean_sandboxes,
            num_ctx=args.num_ctx,
            is_ollama=is_ollama,
        )
        return 0

    # Режим 2: Один драйвер и одно ядро
    single_driver = driver_list[0]
    single_kernel = kernel_list[0]

    drv_ok, drv_msg = validate_driver_dir(single_driver)
    if not drv_ok:
        print(f"[ОШИБКА] {drv_msg}", file=sys.stderr)
        return 1
    krn_ok, krn_msg = validate_kernel_dir(single_kernel)
    if not krn_ok:
        print(f"[ОШИБКА] {krn_msg}", file=sys.stderr)
        return 1

    if args.interactive:
        interactive_loop(client, args, single_driver, single_kernel, project_root)
        return 0

    kver = detect_kernel_version(single_kernel)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    work_dir = (
        prepare_isolated_sandbox(single_driver, project_root / "workspaces" / run_id / single_driver.name)
        if args.isolate
        else single_driver
    )

    ctx = RepairContext(
        run_id=run_id,
        driver_name=single_driver.name,
        source_driver_dir=single_driver,
        driver_dir=work_dir,
        kernel_dir=single_kernel,
        kernel_version=kver,
        log_dir=project_root / "logs" / "agent_runs" / run_id,
        result_dir=project_root / "results" / "agent_runs" / run_id,
        make_jobs=args.jobs,
        is_isolated=args.isolate,
    )

    summary = repair_driver_on_kernel(
        client=client,
        model=args.model,
        ctx=ctx,
        max_iterations=args.max_iterations,
        custom_task=args.task,
        num_ctx=args.num_ctx,
        is_ollama=is_ollama,
    )
    return 0 if summary["build_works_at_end"] else 2


if __name__ == "__main__":
    sys.exit(main())
