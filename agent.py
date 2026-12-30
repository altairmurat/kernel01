import os
import re
import csv
import sys
import json
import time
import uuid
import signal
import shutil
import argparse
import subprocess
from pathlib import Path
from datetime import datetime, timezone

from openai import OpenAI


# Базовые настройки (локальная Ollama + Qwen 14B под 16 ГБ VRAM)
# num_ctx=8192 целиком помещается в 16 ГБ VRAM (~11.5 ГБ) без медленного сброса слоёв на CPU.
DEFAULT_MODEL = "qwen2.5-coder:14b"
DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_NUM_CTX = 8192
DEFAULT_MAX_ITERATIONS = 12
BUILD_TIMEOUT = 90
LLM_TIMEOUT = 240.0
MAX_FILE_SIZE = 2_000_000

PROJECT_ROOT = Path(__file__).resolve().parent
TRIALS_ROOT = PROJECT_ROOT / "results" / "trials"
HISTORY_CSV = PROJECT_ROOT / "results" / "trials_history.csv"
HISTORY_JSONL = PROJECT_ROOT / "results" / "trials_history.jsonl"


# ------------------------------------------------------------
# Вспомогательные функции для папок, Git и версий
# ------------------------------------------------------------

def run_git(cwd, *args):
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )


def get_project_git_commit():
    """Возвращает текущий git commit репозитория, чтобы знать на какой версии кода шёл эксперимент."""
    try:
        res = run_git(PROJECT_ROOT, "rev-parse", "--short", "HEAD")
        if res.returncode == 0:
            dirty = run_git(PROJECT_ROOT, "status", "--porcelain").stdout.strip()
            suffix = "-dirty" if dirty else ""
            return res.stdout.strip() + suffix
    except Exception:
        pass
    return "unknown"


def get_kernel_version(kernel_dir):
    """Читает версию ядра из include/config/kernel.release или имени папки."""
    release_file = kernel_dir / "include/config/kernel.release"
    if release_file.is_file():
        ver = release_file.read_text(errors="replace").strip()
        if ver:
            return ver
    name = kernel_dir.name
    return name.replace("linux-", "") if name.startswith("linux-") else name


def find_module_dir(driver_dir):
    """
    Находит папку, где лежит ядерный Makefile/Kbuild с obj-m (или obj-$).
    Если в репозитории вообще нет ядерного Kbuild-файла (например, там CMake или userspace),
    возвращает None, чтобы не запускать бесконечный рекурсивный make.
    """
    kbuild_re = re.compile(r"^\s*obj-(?:m|\$)", re.MULTILINE)
    if (driver_dir / "Kbuild").is_file():
        return driver_dir

    root_mk = driver_dir / "Makefile"
    if root_mk.is_file() and kbuild_re.search(root_mk.read_text(errors="replace")):
        return driver_dir

    skip = {".git", "tests", "test", "examples", "utils", "doc", "docs"}
    for mk in sorted(driver_dir.rglob("*")):
        if not mk.is_file() or mk.name not in {"Kbuild", "Makefile"}:
            continue
        parts = set(mk.relative_to(driver_dir).parts[:-1])
        if parts & skip:
            continue
        if mk.name == "Kbuild" or kbuild_re.search(mk.read_text(errors="replace")):
            return mk.parent

    return None


def prepare_workdir(src_dir, work_dir):
    """
    Копирует драйвер в изолированную рабочую папку и создаёт базовый git-коммит.
    Оригинальные исходники драйвера никогда не перезаписываются.
    """
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.parent.mkdir(parents=True, exist_ok=True)

    def ignore_junk(_dir, names):
        ignored = []
        for n in names:
            if n in {".git", "__pycache__", "Module.symvers", "modules.order"}:
                ignored.append(n)
            elif n.endswith((".o", ".ko", ".mod", ".mod.c", ".cmd")):
                ignored.append(n)
        return ignored

    shutil.copytree(src_dir, work_dir, ignore=ignore_junk)

    run_git(work_dir, "init")
    run_git(work_dir, "config", "user.email", "agent@local")
    run_git(work_dir, "config", "user.name", "Repair Agent")
    run_git(work_dir, "add", "-A")
    run_git(work_dir, "commit", "-m", "baseline")
    return work_dir


def resolve_driver_path(driver_dir, rel_path):
    """Не даёт агенту выйти за пределы папки драйвера."""
    target = Path(rel_path)
    if not target.is_absolute():
        target = driver_dir / target
    target = target.resolve()
    try:
        target.relative_to(driver_dir.resolve())
    except ValueError:
        raise ValueError(f"Access outside driver directory is forbidden: {rel_path}")
    return target


def resolve_kernel_path(kernel_dir, rel_path):
    """Разрешает путь ТОЛЬКО внутри папки целевого ядра (строго для чтения заголовков)."""
    target = Path(rel_path)
    if not target.is_absolute():
        target = kernel_dir / target
    target = target.resolve()
    try:
        target.relative_to(kernel_dir.resolve())
    except ValueError:
        raise ValueError(f"Access outside kernel directory is forbidden: {rel_path}")
    return target


def grep_kernel_headers(k_dir, query, subdir="include", max_hits=25):
    """Быстрый read-only поиск идентификатора или .h файла в заголовках ядра."""
    target = resolve_kernel_path(k_dir, subdir)
    if not target.exists():
        return []

    # Если ищут переехавший заголовок (например 'unaligned.h') — ищем по именам файлов
    if query.endswith(".h"):
        base_name = Path(query).name
        found_files = [
            f"HEADER FILE: {p.relative_to(k_dir).as_posix()}"
            for p in sorted(target.rglob(f"*{base_name}"))
            if p.is_file()
        ]
        if found_files:
            return found_files[:max_hits]

    # Быстрый системный rg или grep на Linux
    for cmd in (
        ["rg", "-n", "-F", "--no-heading", "--max-count", "15", query, str(target)],
        ["grep", "-rnF", "--max-count=15", query, str(target)],
    ):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=15)
            prefix = str(k_dir.resolve())
            hits = []
            for ln in res.stdout.splitlines():
                if not ln.strip():
                    continue
                if ln.startswith(prefix):
                    ln = ln[len(prefix):].lstrip("/\\")
                hits.append(ln[:200])
                if len(hits) >= max_hits:
                    break
            return hits
        except Exception:
            break

    # Python fallback (если нет rg/grep)
    hits = []
    files = [target] if target.is_file() else sorted(target.rglob("*.h"))
    for hdr in files:
        if not hdr.is_file() or hdr.stat().st_size > MAX_FILE_SIZE:
            continue
        rel = hdr.relative_to(k_dir).as_posix()
        for i, line in enumerate(hdr.read_text(errors="replace").splitlines(), 1):
            if query in line:
                hits.append(f"{rel}:{i}: {line.strip()[:160]}")
                if len(hits) >= max_hits:
                    return hits
    return hits


def build_auto_kernel_context(build_text, search_kernel_fn):
    """
    Автоматически вытаскивает из первой ошибки компилятора проблемные функции/макросы/заголовки
    и сразу подгружает контекст из целевого ядра к первому шагу агента.
    """
    queries = []
    patterns = [
        r"fatal error:\s*([\w./+-]+\.h):\s*No such file",
        r"implicit declaration of function\s*[‘'\"`](\w+)[’'\"`]",
        r"[‘'\"`](\w+)[’'\"`]\s*undeclared",
        r"too (?:many|few) arguments to function\s*[‘'\"`](\w+)[’'\"`]",
        r"struct\s+(\w+)[’'\"`]?\s+has no member named",
    ]
    for pat in patterns:
        for m in re.finditer(pat, build_text):
            q = m.group(1).strip()
            if q and q not in queries:
                queries.append(q)
            if len(queries) >= 3:
                break
        if len(queries) >= 3:
            break

    sections = []
    for q in queries:
        sections.append(f"[Lookup `{q}`]\n{search_kernel_fn(q)}")
    return "\n\n".join(sections)


def collect_driver_dirs(drivers_dir):
    """Поддерживает и drivers/r8168, и drivers/v4l2loopback/v0.12.7."""
    result = []
    for item in sorted(drivers_dir.iterdir()):
        if not item.is_dir() or item.name.startswith("."):
            continue
        has_files = any(x.is_file() for x in item.iterdir())
        subdirs = sorted(x for x in item.iterdir() if x.is_dir() and not x.name.startswith("."))
        if not has_files and subdirs:
            result.extend(subdirs)
        else:
            result.append(item)
    return result


def get_driver_label(driver_dir):
    parent = driver_dir.parent.name
    if parent not in {"drivers", "downloads", "experiments", "independent", "cumulative", "workspaces"}:
        return f"{parent}@{driver_dir.name}"
    return driver_dir.name


def extract_first_error(build_text):
    """Вытаскивает первую строку с ошибкой компилятора или modpost для сводной статистики."""
    for line in build_text.splitlines():
        if ": error:" in line or ": fatal error:" in line or "ERROR: modpost:" in line:
            return line.strip()[:240]
    return ""


def count_errors(build_text):
    count = 0
    for line in build_text.splitlines():
        if ": error:" in line or ": fatal error:" in line or "ERROR: modpost:" in line:
            count += 1
    return count


# ------------------------------------------------------------
# Создание неизменяемой папки эксперимента (Trial)
# Ни один старый запуск никогда не перезаписывается!
# ------------------------------------------------------------

def create_trial_directory(tag, model, note, drivers, kernels, max_iterations, num_ctx, kernel_context=False):
    """
    Создаёт новую уникальную папку вида:
      results/trials/trial_001_20261214T163500Z_baseline/
    и сохраняет туда снимок текущего agent.py + конфиг запуска.
    Старые папки (results/agent_runs, results/repairs и прошлые trial_*) остаются нетронутыми.
    """
    TRIALS_ROOT.mkdir(parents=True, exist_ok=True)

    # Находим следующий порядковый номер trial_NNN
    existing_nums = []
    for p in TRIALS_ROOT.iterdir():
        if p.is_dir():
            m = re.match(r"^trial_(\d+)_", p.name)
            if m:
                existing_nums.append(int(m.group(1)))
    next_num = (max(existing_nums) + 1) if existing_nums else 1

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    clean_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", (tag or "baseline").strip()).strip("_") or "run"
    trial_id = f"trial_{next_num:03d}_{ts}_{clean_tag}"
    trial_dir = TRIALS_ROOT / trial_id

    # На случай запуска двух процессов в одну и ту же секунду — добавляем короткий uuid
    if trial_dir.exists():
        trial_id = f"{trial_id}_{uuid.uuid4().hex[:4]}"
        trial_dir = TRIALS_ROOT / trial_id

    trial_dir.mkdir(parents=True, exist_ok=False)
    (trial_dir / "runs").mkdir()

    # Сохраняем точную копию кода agent.py на момент этого эксперимента
    shutil.copy2(Path(__file__).resolve(), trial_dir / "agent_snapshot.py")

    config = {
        "trial_id": trial_id,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag or "baseline",
        "note": note or "",
        "git_commit": get_project_git_commit(),
        "model": model,
        "kernel_context": kernel_context,
        "num_ctx": num_ctx,
        "max_iterations": max_iterations,
        "drivers_requested": [str(d) for d in drivers],
        "kernels_requested": [str(k) for k in kernels],
    }
    (trial_dir / "trial_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return trial_id, trial_dir, config


# ------------------------------------------------------------
# Инструменты агента (только код драйвера + сборка и ошибки консоли)
# ------------------------------------------------------------

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the driver directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a file inside the driver directory with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "max_lines": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_text",
            "description": "Replace an exact text snippet in an existing .c or .h driver file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_file",
            "description": "Revert a .c or .h file back to its original state via git checkout.",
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
            "description": "Compile the driver against the target Linux kernel and return console output.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show current git diff of modified driver files.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# Дополнительные read-only инструменты для режима --kernel-context
KERNEL_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_kernel",
            "description": (
                "READ-ONLY: Search target Linux kernel headers (include/) for a function, macro, struct, "
                "or moved .h header filename. If removed in target kernel, also reports where it lived in older kernels."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Symbol name or header filename (e.g. 'strscpy', 'class_create', 'unaligned.h')"},
                    "subdir": {"type": "string", "description": "Kernel subdirectory to search (default 'include')"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_kernel_file",
            "description": "READ-ONLY: Read line-numbered source lines from a header inside the target Linux kernel tree (e.g. 'include/linux/string.h').",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "max_lines": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
]


def make_tools(driver_dir, kernel_dir, kernel_version, builds_log_dir, use_kernel_context=False):
    module_dir = find_module_dir(driver_dir)
    stats = {
        "builds": 0,
        "edits": 0,
        "resets": 0,
        "last_full_build_log": "",
        "built_modules": [],
    }

    def list_files(path="."):
        target = resolve_driver_path(driver_dir, path)
        if not target.exists():
            return f"Path not found: {path}"
        if target.is_file():
            return target.relative_to(driver_dir).as_posix()

        lines = []
        for p in sorted(target.rglob("*")):
            rel = p.relative_to(driver_dir)
            if ".git" in rel.parts or len(rel.parts) > 3:
                continue
            if p.name.endswith((".o", ".ko", ".cmd", ".mod", ".mod.c", ".d")):
                continue
            kind = "DIR " if p.is_dir() else "FILE"
            lines.append(f"{kind} {rel.as_posix()}")
        return "\n".join(lines[:200]) if lines else "(empty)"

    def read_file(path, start_line=1, max_lines=200):
        target = resolve_driver_path(driver_dir, path)
        if not target.is_file():
            return f"Not a file: {path}"
        if target.stat().st_size > MAX_FILE_SIZE:
            return "File is too large."

        start_line = max(1, int(start_line))
        max_lines = max(1, min(400, int(max_lines)))
        all_lines = target.read_text(errors="replace").splitlines()
        if start_line > len(all_lines):
            return f"File has only {len(all_lines)} lines."

        end_line = min(len(all_lines), start_line + max_lines - 1)
        out = [f"{i:5d}: {all_lines[i - 1]}" for i in range(start_line, end_line + 1)]
        return f"FILE: {path} (lines {start_line}-{end_line} of {len(all_lines)})\n" + "\n".join(out)

    def replace_text(path, old_text, new_text):
        target = resolve_driver_path(driver_dir, path)
        if target.suffix not in {".c", ".h"} or target.name in {"Makefile", "Kbuild"}:
            return "REJECTED: Only existing .c and .h files can be edited (Makefile/Kbuild are protected)."
        if not target.is_file():
            return f"REJECTED: File does not exist: {path}"

        content = target.read_text(errors="replace")
        count = content.count(old_text)
        if count == 0:
            return f"REJECTED: Exact old_text not found in {path}. Read the lines again and check tabs/spaces."
        if count > 1:
            return f"REJECTED: old_text appears {count} times in {path}. Include 2-3 surrounding lines for context."

        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        stats["edits"] += 1

        old_braces = content.count("{") - content.count("}")
        new_braces = updated.count("{") - updated.count("}")
        warn = ""
        if old_braces != new_braces:
            warn = " WARNING: Number of '{' vs '}' changed! Make sure all braces are properly closed."
        return f"Successfully updated {path}.{warn}"

    def reset_file(path):
        target = resolve_driver_path(driver_dir, path)
        if target.suffix not in {".c", ".h"}:
            return "REJECTED: Only .c and .h files can be reset."
        rel = target.relative_to(driver_dir).as_posix()
        run_git(driver_dir, "checkout", "--", rel)
        stats["resets"] += 1
        return f"Reverted {rel} to original baseline."

    def git_diff():
        diff = run_git(driver_dir, "diff", "--").stdout
        return diff[:8000] if diff.strip() else "(no changes)"

    def build_driver():
        stats["builds"] += 1
        for ko in driver_dir.rglob("*.ko"):
            if ".git" not in ko.parts:
                ko.unlink(missing_ok=True)

        jobs = max(1, os.cpu_count() or 4)
        cmd = ["make", f"-j{jobs}", "-C", str(kernel_dir), f"M={module_dir}", "modules"]
        t0 = time.time()
        proc = None
        try:
            # stdin=DEVNULL + start_new_session защищают от зависания дочерних процессов make!
            proc = subprocess.Popen(
                cmd,
                cwd=str(driver_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=(os.name != "nt"),
            )
            out_s, err_s = proc.communicate(timeout=BUILD_TIMEOUT)
            elapsed = time.time() - t0
            returncode = proc.returncode
            output = (out_s or "") + ("\n" + err_s if err_s else "")
        except subprocess.TimeoutExpired:
            if proc is not None:
                if os.name != "nt":
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                else:
                    proc.kill()
                proc.communicate()
            stats["last_full_build_log"] = f"BUILD STATUS: TIMEOUT (exceeded {BUILD_TIMEOUT}s)"
            print(f"  [build #{stats['builds']}] TIMEOUT ({BUILD_TIMEOUT}s)", flush=True)
            return stats["last_full_build_log"]

        ko_files = [
            p.relative_to(driver_dir).as_posix()
            for p in driver_dir.rglob("*.ko")
            if ".git" not in p.parts and p.stat().st_size > 0
        ]
        passed = (returncode == 0) and (len(ko_files) > 0)
        status = "PASS" if passed else "FAIL"
        stats["built_modules"] = ko_files

        header = (
            f"TARGET KERNEL: Linux {kernel_version}\n"
            f"COMMAND: {' '.join(cmd)}\n"
            f"EXIT CODE: {returncode}\n"
            f"BUILD STATUS: {status}\n"
            f"BUILT MODULES: {', '.join(ko_files) if ko_files else 'none'}\n"
            f"BUILD TIME: {elapsed:.2f} seconds\n\n"
        )
        full_log = header + output
        stats["last_full_build_log"] = full_log
        (builds_log_dir / f"build_{stats['builds']:02d}_{status.lower()}.log").write_text(
            full_log, encoding="utf-8"
        )
        print(f"  [build #{stats['builds']}] {status} ({elapsed:.2f}s)", flush=True)

        if len(output) > 8000:
            output = output[:6000] + "\n\n... [middle of compiler output truncated] ...\n\n" + output[-2000:]
        return header + output

    def search_kernel(query, subdir="include"):
        query = (query or "").strip()
        if len(query) < 2:
            return "Query must be at least 2 characters."

        hits = grep_kernel_headers(kernel_dir, query, subdir=subdir, max_hits=25)
        if hits:
            return f"Matches in target Linux {kernel_version} ({subdir}):\n" + "\n".join(hits)

        # Если символ УДАЛЁН в целевом ядре — проверяем соседние версии ядер в папке kernels/,
        # чтобы подсказать агенту, в каком именно .h-файле он раньше жил и что пришло ему на смену!
        kernels_parent = kernel_dir.parent
        if kernels_parent.is_dir():
            for sib in sorted(kernels_parent.iterdir()):
                if not sib.is_dir() or sib.resolve() == kernel_dir.resolve() or not (sib / "include").is_dir():
                    continue
                sib_hits = grep_kernel_headers(sib, query, subdir="include", max_hits=8)
                if sib_hits:
                    sib_ver = get_kernel_version(sib)
                    first_hdr = sib_hits[0].split(":", 1)[0]
                    return (
                        f"`{query}` was NOT found in target Linux {kernel_version} (removed or renamed).\n"
                        f"Cross-kernel hint — in Linux {sib_ver} it existed at:\n  "
                        + "\n  ".join(sib_hits)
                        + f"\nTip: call read_kernel_file('{first_hdr}') to inspect what replaced `{query}` in target Linux {kernel_version}."
                    )
        return f"No matches for `{query}` in target Linux {kernel_version} ({subdir})."

    def read_kernel_file(path, start_line=1, max_lines=120):
        target = resolve_kernel_path(kernel_dir, path)
        if not target.is_file():
            return f"Kernel file not found: {path}"
        if target.stat().st_size > MAX_FILE_SIZE:
            return "Kernel file is too large."

        start_line = max(1, int(start_line))
        max_lines = max(1, min(250, int(max_lines)))
        all_lines = target.read_text(errors="replace").splitlines()
        if start_line > len(all_lines):
            return f"File has only {len(all_lines)} lines."

        end_line = min(len(all_lines), start_line + max_lines - 1)
        out = [f"{i:5d}: {all_lines[i - 1]}" for i in range(start_line, end_line + 1)]
        rel = target.relative_to(kernel_dir).as_posix()
        return f"KERNEL FILE (READ-ONLY, Linux {kernel_version}): {rel} (lines {start_line}-{end_line} of {len(all_lines)})\n" + "\n".join(out)

    tools_map = {
        "list_files": list_files,
        "read_file": read_file,
        "replace_text": replace_text,
        "reset_file": reset_file,
        "build_driver": build_driver,
        "git_diff": git_diff,
    }
    if use_kernel_context:
        tools_map["search_kernel"] = search_kernel
        tools_map["read_kernel_file"] = read_kernel_file
    return tools_map, stats


# ------------------------------------------------------------
# Парсинг вызовов инструментов (нативный + JSON в тексте для Ollama)
# ------------------------------------------------------------

def parse_tool_calls(message, valid_names):
    native = getattr(message, "tool_calls", None) or []
    if native:
        calls = []
        for i, tc in enumerate(native):
            try:
                args = json.loads(tc.function.arguments or "{}")
                if isinstance(args, dict):
                    calls.append({
                        "id": tc.id or f"call_{i}",
                        "name": tc.function.name,
                        "arguments": args,
                        "native": True,
                    })
            except json.JSONDecodeError:
                pass
        if calls:
            return calls

    # strict=False нужен, потому что Qwen иногда вставляет сырой символ табуляции \t внутрь JSON-строк
    content = message.content or ""
    decoder = json.JSONDecoder(strict=False)
    calls = []
    idx = 0
    while idx < len(content):
        pos = content.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(content[pos:])
            if isinstance(obj, dict) and "function" in obj and isinstance(obj["function"], dict):
                obj = obj["function"]
            if isinstance(obj, dict) and obj.get("name") in valid_names:
                args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    calls.append({
                        "id": f"text_{pos}",
                        "name": obj["name"],
                        "arguments": args,
                        "native": False,
                    })
                    idx = pos + end
                    continue
        except Exception:
            pass
        idx = pos + 1
    return calls


# ------------------------------------------------------------
# Основной цикл ремонта одного драйвера на одном ядре
# ------------------------------------------------------------

def make_system_prompt(driver_name, kernel_version, use_kernel_context=False):
    if not use_kernel_context:
        return f"""You are an autonomous Linux kernel driver repair agent.
Your task is to fix compilation errors in the out-of-tree driver `{driver_name}` so that it builds cleanly against Linux {kernel_version}.

You only have access to the driver's own directory and the compiler output from `build_driver`.

Rules:
1. Read the compiler errors carefully, starting from the FIRST error in the log.
2. Read the relevant `.c` / `.h` lines using `read_file` before making changes.
3. Apply minimal, accurate fixes to `.c` or `.h` files using `replace_text` (keep surrounding tab indentation and balanced braces).
4. If an edit makes things worse or breaks syntax, undo it with `reset_file`.
5. Do NOT modify `Makefile` or `Kbuild`.
6. Do NOT disable compiler warnings (no `#pragma GCC diagnostic` or stubbing out driver logic).
7. Always verify your fix by running `build_driver` until you get `BUILD STATUS: PASS`.
8. Once `BUILD STATUS: PASS` is achieved, inspect `git_diff` and briefly explain the root cause and fix.
"""

    return f"""You are an autonomous Linux kernel driver repair agent equipped with target kernel header inspection.
Your task is to fix compilation errors in the out-of-tree driver `{driver_name}` so that it builds cleanly against Linux {kernel_version}.

In addition to driver tools, you have READ-ONLY access to the target Linux {kernel_version} headers via:
- `search_kernel(query, subdir="include")`: find exact function prototypes, struct definitions, macros, or relocated `.h` header paths in Linux {kernel_version} (and cross-version hints if a symbol was removed).
- `read_kernel_file(path, start_line, max_lines)`: read the exact declaration/comments inside a Linux {kernel_version} header file.

Rules:
1. Focus on the FIRST compiler error in the log.
2. Do NOT guess changed kernel API signatures or write fake `#define X 0` stubs — look up the real declaration in Linux {kernel_version} using `search_kernel` and `read_kernel_file`!
3. Read the broken driver `.c` / `.h` lines with `read_file` and copy exact tab (`\\t`) indentation into `old_text` when calling `replace_text`.
4. If an edit makes things worse, undo it with `reset_file`.
5. Do NOT modify `Makefile`, `Kbuild`, or kernel files, and do NOT suppress compiler warnings.
6. Verify every fix with `build_driver` until `BUILD STATUS: PASS`, then briefly explain the root cause and fix.
"""


def run_agent_on_driver(client, model, trial_id, trial_dir, src_driver_dir, kernel_dir, max_iterations, num_ctx, is_ollama, use_kernel_context=False):
    driver_name = get_driver_label(src_driver_dir)
    kernel_version = get_kernel_version(kernel_dir)

    safe_pair = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{driver_name}__linux-{kernel_version}")
    run_id = f"{trial_id}__{safe_pair}"

    # Все артефакты конкретного (драйвер × ядро) складываются в одну понятную папку внутри trial_dir/runs/
    run_dir = trial_dir / "runs" / safe_pair
    if run_dir.exists():
        run_dir = trial_dir / "runs" / f"{safe_pair}_{uuid.uuid4().hex[:4]}"
    builds_dir = run_dir / "builds"
    builds_dir.mkdir(parents=True, exist_ok=True)

    if find_module_dir(src_driver_dir) is None:
        now_s = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{now_s}] === [{driver_name}] -> Linux {kernel_version} [SKIP: no Kbuild/obj-m] ===", flush=True)
        return {
            "trial_id": trial_id,
            "run_id": run_id,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "driver": driver_name,
            "kernel": kernel_version,
            "model": model,
            "status": "skipped_no_kbuild",
            "compiles_at_end": False,
            "iterations": 0,
            "duration_sec": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "build_attempts": 0,
            "edit_attempts": 0,
            "reset_attempts": 0,
            "changed_files": [],
            "lines_added": 0,
            "lines_removed": 0,
            "built_modules": [],
            "initial_error_count": 0,
            "initial_first_error": "No Kbuild/Makefile with obj-m found",
            "final_error_count": 0,
            "final_first_error": "No Kbuild/Makefile with obj-m found",
            "agent_explanation": "Skipped non-Kbuild repository.",
            "source_dir": str(src_driver_dir),
            "work_dir": "",
            "kernel_dir": str(kernel_dir),
            "run_dir": str(run_dir),
            "diff_path": "",
        }

    work_dir = prepare_workdir(src_driver_dir, PROJECT_ROOT / "workspaces" / trial_id / safe_pair)
    tools, stats = make_tools(work_dir, kernel_dir, kernel_version, builds_dir, use_kernel_context=use_kernel_context)

    transcript = []
    started = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()

    now_s = datetime.now().strftime("%H:%M:%S")
    print(f"\n[{now_s}] === [{driver_name}] -> Linux {kernel_version} ===", flush=True)

    # Шаг 0: базовая сборка до вызова LLM
    initial_build_short = tools["build_driver"]()
    initial_full_log = stats["last_full_build_log"]
    (run_dir / "initial_build.log").write_text(initial_full_log, encoding="utf-8")

    initial_error = extract_first_error(initial_full_log)
    initial_error_count = count_errors(initial_full_log)
    transcript.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "iteration": 0,
        "tool": "build_driver",
        "result": initial_build_short,
    })

    if "BUILD STATUS: PASS" in initial_build_short:
        print("  -> Уже собирается изначально (0 итераций LLM).")
        return save_run_details(
            trial_id=trial_id,
            run_id=run_id,
            run_dir=run_dir,
            driver_name=driver_name,
            src_dir=src_driver_dir,
            work_dir=work_dir,
            kernel_dir=kernel_dir,
            kernel_version=kernel_version,
            model=model,
            status="already_passes",
            started_utc=started_utc,
            duration=time.time() - started,
            iterations=0,
            prompt_tokens=0,
            completion_tokens=0,
            stats=stats,
            initial_error="",
            initial_error_count=0,
            agent_notes="Driver already compiled cleanly without modifications.",
            transcript=transcript,
        )

    files_list = tools["list_files"]().splitlines()
    files_preview = "\n".join(files_list[:60])
    if len(files_list) > 60:
        files_preview += f"\n... ({len(files_list) - 60} more files; call list_files(path) if needed)"

    user_prompt = (
        f"Fix the driver `{driver_name}` so it compiles on Linux {kernel_version}.\n\n"
        f"Driver files:\n{files_preview}\n\n"
        f"Initial build output:\n{initial_build_short}"
    )
    if use_kernel_context and "search_kernel" in tools:
        auto_kctx = build_auto_kernel_context(initial_full_log, tools["search_kernel"])
        if auto_kctx:
            user_prompt += f"\n\nTarget Linux {kernel_version} header context for initial error:\n{auto_kctx}"

    active_tools_schema = (TOOLS_SCHEMA + KERNEL_TOOLS_SCHEMA) if use_kernel_context else TOOLS_SCHEMA
    messages = [
        {"role": "system", "content": make_system_prompt(driver_name, kernel_version, use_kernel_context=use_kernel_context)},
        {"role": "user", "content": user_prompt},
    ]

    status = "failed_max_iterations"
    prompt_tokens = 0
    completion_tokens = 0
    build_passed = False
    no_tool_turns = 0
    iteration = 0
    last_assistant_text = ""

    for iteration in range(1, max_iterations + 1):
        now_s = datetime.now().strftime("%H:%M:%S")
        print(f"  [{now_s}] [Итерация {iteration}/{max_iterations}] запрос к LLM...", flush=True)
        kwargs = {
            "model": model,
            "messages": messages,
            "tools": active_tools_schema,
            "temperature": 0.1,
        }
        if is_ollama and num_ctx > 0:
            kwargs["extra_body"] = {"options": {"num_ctx": num_ctx}}

        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:
            print(f"  [API error] {e}")
            status = "api_error"
            last_assistant_text = f"API error: {e}"
            break

        msg = resp.choices[0].message
        if msg.content:
            last_assistant_text = msg.content.strip()
        if resp.usage:
            prompt_tokens += resp.usage.prompt_tokens or 0
            completion_tokens += resp.usage.completion_tokens or 0

        calls = parse_tool_calls(msg, set(tools.keys()))
        native_calls = getattr(msg, "tool_calls", None) or []

        if native_calls:
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": c.id or f"call_{i}",
                        "type": "function",
                        "function": {"name": c.function.name, "arguments": c.function.arguments},
                    }
                    for i, c in enumerate(native_calls)
                ],
            })
        else:
            messages.append({"role": "assistant", "content": msg.content or ""})

        if not calls:
            no_tool_turns += 1
            transcript.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "iteration": iteration,
                "type": "assistant_text",
                "content": msg.content or "",
            })
            if build_passed:
                status = "repaired"
                break
            if no_tool_turns >= 3:
                status = "stopped_without_tools"
                break
            messages.append({
                "role": "user",
                "content": "You did not call any tool. Edit the source file with `replace_text` and verify with `build_driver`.",
            })
            continue

        no_tool_turns = 0
        text_outputs = []

        for call in calls:
            t_name = call["name"]
            t_args = call["arguments"]
            print(f"    -> {t_name}({json.dumps(t_args, ensure_ascii=False)})")

            try:
                result = str(tools[t_name](**t_args))
            except Exception as e:
                result = f"Tool error: {e}"

            transcript.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "iteration": iteration,
                "tool": t_name,
                "arguments": t_args,
                "result": result,
            })

            if t_name in {"replace_text", "reset_file"}:
                build_passed = False
            elif t_name == "build_driver":
                has_changes = bool(run_git(work_dir, "diff", "--name-only").stdout.strip())
                build_passed = ("BUILD STATUS: PASS" in result) and has_changes

            if call["native"]:
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            else:
                text_outputs.append(f"Tool `{t_name}` result:\n{result}")

        if text_outputs:
            messages.append({"role": "user", "content": "\n\n".join(text_outputs)})

        # Сохраняем промежуточный transcript на каждом шаге, чтобы ничего не пропало при прерывании
        (run_dir / "transcript.json").write_text(
            json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if build_passed:
            status = "repaired"
            print(f"  -> УСПЕХ! Исправлен за {iteration} итер.")
            break

    return save_run_details(
        trial_id=trial_id,
        run_id=run_id,
        run_dir=run_dir,
        driver_name=driver_name,
        src_dir=src_driver_dir,
        work_dir=work_dir,
        kernel_dir=kernel_dir,
        kernel_version=kernel_version,
        model=model,
        status=status,
        started_utc=started_utc,
        duration=time.time() - started,
        iterations=iteration,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        stats=stats,
        initial_error=initial_error,
        initial_error_count=initial_error_count,
        agent_notes=last_assistant_text,
        transcript=transcript,
    )


def save_run_details(
    trial_id, run_id, run_dir, driver_name, src_dir, work_dir, kernel_dir, kernel_version,
    model, status, started_utc, duration, iterations, prompt_tokens, completion_tokens,
    stats, initial_error, initial_error_count, agent_notes, transcript,
):
    """Сохраняет абсолютно все детали одного запуска (патч, логи до/после, транскрипт, метрики)."""
    diff = run_git(work_dir, "diff", "--").stdout
    changed_files = [
        f.strip() for f in run_git(work_dir, "diff", "--name-only").stdout.splitlines() if f.strip()
    ]
    lines_added = sum(
        1 for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")
    )
    lines_removed = sum(
        1 for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")
    )

    final_log = stats["last_full_build_log"]
    (run_dir / "final_build.log").write_text(final_log, encoding="utf-8")
    (run_dir / "final.diff").write_text(diff, encoding="utf-8")
    (run_dir / "transcript.json").write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    works_now = status in {"already_passes", "repaired"}
    final_error = "" if works_now else extract_first_error(final_log)
    final_error_count = 0 if works_now else count_errors(final_log)

    summary = {
        "trial_id": trial_id,
        "run_id": run_id,
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "driver": driver_name,
        "kernel": kernel_version,
        "model": model,
        "status": status,
        "compiles_at_end": works_now,
        "iterations": iterations,
        "duration_sec": round(duration, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "build_attempts": stats["builds"],
        "edit_attempts": stats["edits"],
        "reset_attempts": stats["resets"],
        "changed_files": changed_files,
        "lines_added": lines_added,
        "lines_removed": lines_removed,
        "built_modules": stats["built_modules"],
        "initial_error_count": initial_error_count,
        "initial_first_error": initial_error,
        "final_error_count": final_error_count,
        "final_first_error": final_error,
        "agent_explanation": agent_notes[:1500],
        "source_dir": str(src_dir),
        "work_dir": str(work_dir),
        "kernel_dir": str(kernel_dir),
        "run_dir": str(run_dir),
        "diff_path": str(run_dir / "final.diff"),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # Удаляем временную копию исходников из workspaces/, чтобы при прогоне 100 драйверов
    # не забивать диск сервера сотнями копий (патч final.diff и все логи уже сохранены в run_dir).
    shutil.rmtree(work_dir, ignore_errors=True)
    return summary


# ------------------------------------------------------------
# Сохранение матричного отчёта и общего журнала прогресса всех Trial-ов
# ------------------------------------------------------------

def compute_trial_metrics(trial_config, driver_labels, kernel_labels, all_runs):
    valid_runs = [r for r in all_runs if r["status"] != "skipped_no_kbuild"]
    total_pairs = len(valid_runs)
    already_ok = sum(1 for r in valid_runs if r["status"] == "already_passes")
    broken_at_start = total_pairs - already_ok
    repaired = sum(1 for r in valid_runs if r["status"] == "repaired")
    still_failing = broken_at_start - repaired

    # Главная метрика прогресса: какой % реально сломанных драйверов агент смог починить!
    repair_rate = round((repaired / broken_at_start) * 100.0, 2) if broken_at_start > 0 else 0.0
    pass_rate_after = round(((already_ok + repaired) / total_pairs) * 100.0, 2) if total_pairs > 0 else 0.0

    repaired_iters = [r["iterations"] for r in all_runs if r["status"] == "repaired"]
    avg_iters = round(sum(repaired_iters) / len(repaired_iters), 2) if repaired_iters else 0.0

    return {
        "trial_id": trial_config["trial_id"],
        "started_at_utc": trial_config["started_at_utc"],
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tag": trial_config["tag"],
        "note": trial_config["note"],
        "git_commit": trial_config["git_commit"],
        "model": trial_config["model"],
        "num_ctx": trial_config["num_ctx"],
        "max_iterations": trial_config["max_iterations"],
        "drivers_count": len(driver_labels),
        "kernels_count": len(kernel_labels),
        "total_pairs": total_pairs,
        "already_passing": already_ok,
        "broken_at_start": broken_at_start,
        "repaired_by_agent": repaired,
        "still_failing": still_failing,
        "repair_rate_pct": repair_rate,
        "overall_working_pct": pass_rate_after,
        "avg_iterations_when_repaired": avg_iters,
        "total_tokens": sum(r["total_tokens"] for r in all_runs),
        "total_duration_sec": round(sum(r["duration_sec"] for r in all_runs), 2),
    }


def write_trial_files(trial_dir, trial_config, drivers, kernels, results_grid, all_runs):
    """
    Вызывается после КАЖДОГО драйвера: обновляет matrix.csv, runs_detailed.csv
    и trial_summary.json внутри папки текущего trial_NNN.
    Даже если сервер прервётся посередине ночи, все готовые результаты уже сохранены!
    """
    metrics = compute_trial_metrics(trial_config, drivers, kernels, all_runs)

    # 1. Матрица Драйвер × Ядро
    matrix_rows = [["driver", *kernels]]
    for d in drivers:
        row = [d]
        for k in kernels:
            r = results_grid.get((d, k))
            if not r:
                row.append("-")
            elif r["status"] == "already_passes":
                row.append("OK (baseline)")
            elif r["status"] == "repaired":
                row.append(f"FIXED ({r['iterations']} it)")
            else:
                row.append(f"FAIL ({r['status']})")
        matrix_rows.append(row)

    with (trial_dir / "matrix.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(matrix_rows)

    # 2. Подробная плоская таблица по каждому запуску (удобно фильтровать в Excel / pandas)
    detail_fields = [
        "driver", "kernel", "status", "compiles_at_end", "iterations",
        "build_attempts", "edit_attempts", "reset_attempts",
        "lines_added", "lines_removed", "duration_sec", "total_tokens",
        "initial_error_count", "initial_first_error",
        "final_error_count", "final_first_error", "diff_path",
    ]
    with (trial_dir / "runs_detailed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fields, extrasaction="ignore")
        writer.writeheader()
        for r in all_runs:
            writer.writerow(r)

    # 3. Полный JSON со сводкой и всеми запусками
    payload = {
        "metrics": metrics,
        "config": trial_config,
        "runs": all_runs,
    }
    (trial_dir / "trial_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


def append_to_global_history(metrics, trial_dir):
    """
    Добавляет строку в общий журнал `results/trials_history.csv` и `trials_history.jsonl`.
    Этот файл ТОЛЬКО дописывается в конец (append-only) — по нему видно весь прогресс проекта!
    """
    HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    record = dict(metrics)
    record["trial_dir"] = str(trial_dir)

    columns = [
        "trial_id", "started_at_utc", "tag", "git_commit", "model",
        "drivers_count", "kernels_count", "total_pairs",
        "already_passing", "broken_at_start", "repaired_by_agent", "still_failing",
        "repair_rate_pct", "overall_working_pct", "avg_iterations_when_repaired",
        "total_tokens", "total_duration_sec", "note", "trial_dir",
    ]
    file_exists = HISTORY_CSV.is_file()
    with HISTORY_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)

    with HISTORY_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_trial_summary_table(trial_dir, drivers, kernels, results_grid, metrics):
    col_w = 18
    drv_w = max([len(d) for d in drivers] + [16]) + 2
    header = "Driver".ljust(drv_w) + "| " + " | ".join(k.ljust(col_w) for k in kernels)

    print("\n" + "=" * len(header))
    print(f"TRIAL: {metrics['trial_id']}  (model: {metrics['model']}, commit: {metrics['git_commit']})")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for d in drivers:
        cells = []
        for k in kernels:
            r = results_grid.get((d, k))
            if not r:
                cell = "-"
            elif r["status"] == "already_passes":
                cell = "OK (baseline)"
            elif r["status"] == "repaired":
                cell = f"FIXED ({r['iterations']} it)"
            else:
                cell = "FAIL"
            cells.append(cell)
        print(d.ljust(drv_w) + "| " + " | ".join(c.ljust(col_w) for c in cells))

    print("-" * len(header))
    print(
        f"Всего пар: {metrics['total_pairs']} | "
        f"Уже собирались: {metrics['already_passing']} | "
        f"Были сломаны: {metrics['broken_at_start']} | "
        f"Починено агентом: {metrics['repaired_by_agent']} ({metrics['repair_rate_pct']}%) | "
        f"Остались сломаны: {metrics['still_failing']}"
    )
    print(f"Папка этого эксперимента : {trial_dir}")
    print(f"Общий журнал прогресса   : {HISTORY_CSV}")
    print("=" * len(header))


def show_history():
    """Печатает таблицу всех прошлых экспериментов из results/trials_history.csv."""
    if not HISTORY_CSV.is_file():
        print("Журнал экспериментов пока пуст (results/trials_history.csv ещё не создан).")
        return

    with HISTORY_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"\n{'Trial ID':<38} {'Model':<20} {'Pairs':<6} {'Broken':<7} {'Fixed':<6} {'Repair%':<8} {'AvgIt':<6} {'Note'}")
    print("-" * 115)
    for r in rows:
        print(
            f"{r['trial_id'][:37]:<38} "
            f"{r['model'][:19]:<20} "
            f"{r['total_pairs']:<6} "
            f"{r['broken_at_start']:<7} "
            f"{r['repaired_by_agent']:<6} "
            f"{(r['repair_rate_pct'] + '%'):<8} "
            f"{r['avg_iterations_when_repaired']:<6} "
            f"{r.get('note', '')}"
        )


# ------------------------------------------------------------
# Точка входа CLI
# ------------------------------------------------------------

def parse_kernel_tuple(ver_str):
    """Извлекает (major, minor) из '6.12.0' или 'linux-6.12.0'."""
    m = re.search(r"(\d+)\.(\d+)", str(ver_str or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def load_driver_eras(csv_path):
    """Читает dataset/driver_kernel_era.csv -> {driver_label: (major, minor)}."""
    eras = {}
    if not csv_path or not Path(csv_path).is_file():
        return eras
    with Path(csv_path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            kv = parse_kernel_tuple(row.get("estimated_target_kernel", ""))
            if kv:
                eras[row["driver_label"]] = kv
    return eras


def main():
    parser = argparse.ArgumentParser(description="Simple Baseline Linux Driver Repair Agent")
    parser.add_argument("--history", action="store_true", help="Показать таблицу прогресса всех прошлых экспериментов")
    parser.add_argument("--driver", type=Path, help="Папка одного драйвера")
    parser.add_argument("--drivers-dir", type=Path, help="Папка со множеством драйверов (например ./drivers)")
    parser.add_argument("--kernel", type=Path, help="Папка одного ядра Linux")
    parser.add_argument("--kernels-dir", type=Path, help="Папка с несколькими ядрами Linux (например ./kernels)")
    parser.add_argument("--tag", default="baseline", help="Короткая метка эксперимента для имени папки (например baseline_v1)")
    parser.add_argument("--note", default="", help="Комментарий к эксперименту (запишется в журнал прогресса)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Модель (по умолчанию {DEFAULT_MODEL})")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="URL Ollama / OpenAI API")
    parser.add_argument("--api-key", default="ollama", help="API ключ")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help="Размер контекста для Ollama")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS, help="Лимит шагов агента")
    parser.add_argument("--kernel-context", action="store_true", help="Включить read-only доступ к заголовкам целевого (и соседних) ядер Linux")
    parser.add_argument("--forward-only", action="store_true", help="Пропускать backward-пары (где целевое ядро СТАРШЕ эпохи драйвера из era CSV)")
    parser.add_argument("--era-csv", type=Path, default=PROJECT_ROOT / "dataset" / "driver_kernel_era.csv", help="CSV с эпохами драйверов (из dataset/kernel_era.py)")
    parser.add_argument("--benchmark", type=Path, help="JSON-файл со списком 100%% подтверждённых пар (из dataset/build_confirmed_benchmark.py)")
    args = parser.parse_args()

    if args.history:
        show_history()
        return

    benchmark_pairs = None
    if args.benchmark:
        bench_data = json.loads(args.benchmark.read_text(encoding="utf-8"))
        benchmark_pairs = bench_data.get("pairs", [])
        if not benchmark_pairs:
            print(f"Error: В {args.benchmark} нет ни одной пары.")
            sys.exit(1)
        valid_drivers = sorted({Path(p["source_dir"]).resolve() for p in benchmark_pairs})
        valid_kernels = sorted({Path(p["target_kernel_dir"]).resolve() for p in benchmark_pairs})
    else:
        drivers = []
        if args.driver:
            drivers.append(args.driver.resolve())
        if args.drivers_dir:
            drivers.extend(collect_driver_dirs(args.drivers_dir.resolve()))

        kernels = []
        if args.kernel:
            kernels.append(args.kernel.resolve())
        if args.kernels_dir:
            kernels.extend(
                sorted(p.resolve() for p in args.kernels_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
            )

        if not drivers or not kernels:
            parser.print_help()
            print("\nПосмотреть историю всех прошлых экспериментов:")
            print("  python3 agent.py --history")
            print("\nЗапуск эксперимента с меткой и заметкой для журнала прогресса:")
            print("  python3 dataset/download_manager.py --top 20 --versions 1 --older")
            print('  python3 agent.py --drivers-dir ./drivers --kernels-dir ./kernels --tag baseline_v1 --note "Qwen 14B console errors only"')
            sys.exit(1)

        valid_drivers = [d for d in drivers if d.is_dir()]
        valid_kernels = [k for k in kernels if (k / "Makefile").is_file()]
        if not valid_drivers or not valid_kernels:
            print("Error: Не найдено валидных папок драйверов или ядер.")
            sys.exit(1)

    trial_id, trial_dir, trial_config = create_trial_directory(
        tag=args.tag,
        model=args.model,
        note=args.note,
        drivers=valid_drivers,
        kernels=valid_kernels,
        max_iterations=args.max_iterations,
        num_ctx=args.num_ctx,
        kernel_context=args.kernel_context,
    )
    print(f"[*] Создан новый эксперимент: {trial_id}")
    print(f"[*] Все детали сохраняются в : {trial_dir}")

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=LLM_TIMEOUT, max_retries=1)
    is_ollama = ("11434" in args.base_url) or (args.api_key == "ollama")

    era_map = load_driver_eras(args.era_csv) if args.forward_only else {}
    if args.forward_only:
        print(f"[*] Режим --forward-only: загружено {len(era_map)} эпох драйверов из {args.era_csv}")

    allowed_pairs = None
    if benchmark_pairs is not None:
        allowed_pairs = {
            (Path(p["source_dir"]).resolve(), Path(p["target_kernel_dir"]).resolve())
            for p in benchmark_pairs
        }
        print(f"[*] Режим --benchmark: {len(allowed_pairs)} подтверждённых пар из {args.benchmark}")

    driver_labels = []
    kernel_labels = [f"linux-{get_kernel_version(k)}" for k in valid_kernels]
    grid = {}
    all_runs = []
    metrics = None

    try:
        for d_dir in valid_drivers:
            d_label = get_driver_label(d_dir)
            if d_label in driver_labels:
                d_label = f"{d_label}_{len(driver_labels) + 1}"
            driver_labels.append(d_label)

            drv_era = era_map.get(d_label)
            for k_dir, k_label in zip(valid_kernels, kernel_labels):
                if allowed_pairs is not None and (d_dir, k_dir) not in allowed_pairs:
                    continue
                if args.forward_only and drv_era:
                    target_kv = parse_kernel_tuple(k_label)
                    if target_kv and target_kv < drv_era:
                        print(f"  [skip backward] {d_label} (era {drv_era[0]}.{drv_era[1]}) -> {k_label}")
                        continue

                summary = run_agent_on_driver(
                    client=client,
                    model=args.model,
                    trial_id=trial_id,
                    trial_dir=trial_dir,
                    src_driver_dir=d_dir,
                    kernel_dir=k_dir,
                    max_iterations=args.max_iterations,
                    num_ctx=args.num_ctx,
                    is_ollama=is_ollama,
                    use_kernel_context=args.kernel_context,
                )
                grid[(d_label, k_label)] = summary
                all_runs.append(summary)

                # Сразу сохраняем прогресс на диск после каждого драйвера
                metrics = write_trial_files(
                    trial_dir, trial_config, driver_labels, kernel_labels, grid, all_runs
                )
    except KeyboardInterrupt:
        print("\n[!] Прервано пользователем (Ctrl+C). Сохраняем уже выполненные запуски...")
        if all_runs:
            trial_config["note"] = (trial_config["note"] + " [INTERRUPTED]").strip()
            metrics = write_trial_files(
                trial_dir, trial_config, driver_labels, kernel_labels, grid, all_runs
            )

    if metrics:
        append_to_global_history(metrics, trial_dir)
        print_trial_summary_table(trial_dir, driver_labels, kernel_labels, grid, metrics)


if __name__ == "__main__":
    main()
