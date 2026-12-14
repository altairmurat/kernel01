import os
import re
import csv
import sys
import json
import time
import uuid
import shutil
import argparse
import subprocess
from pathlib import Path
from datetime import datetime, timezone

from openai import OpenAI


# Базовые настройки (локальная Ollama + Qwen 14B под 16 ГБ VRAM)
DEFAULT_MODEL = "qwen2.5-coder:14b"
DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_NUM_CTX = 16384
DEFAULT_MAX_ITERATIONS = 20
BUILD_TIMEOUT = 180
MAX_FILE_SIZE = 2_000_000

PROJECT_ROOT = Path(__file__).resolve().parent


# ------------------------------------------------------------
# Вспомогательные функции для работы с папками и Git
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
    Находит папку, где лежит ядерный Makefile/Kbuild с obj-m.
    У большинства драйверов это корень, но у некоторых — src/ или module/.
    """
    if (driver_dir / "Kbuild").is_file():
        return driver_dir

    root_mk = driver_dir / "Makefile"
    if root_mk.is_file() and "obj-m" in root_mk.read_text(errors="replace"):
        return driver_dir

    skip = {".git", "tests", "test", "examples", "utils", "doc", "docs"}
    for mk in sorted(driver_dir.rglob("Makefile")):
        parts = set(mk.relative_to(driver_dir).parts[:-1])
        if parts & skip:
            continue
        if "obj-m" in mk.read_text(errors="replace"):
            return mk.parent

    return driver_dir


def prepare_workdir(src_dir, work_dir):
    """
    Копирует драйвер во временную рабочую папку и создаёт базовый git-коммит.
    Так оригинальные исходники не портятся, и всегда работает git diff / git checkout.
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
    """Не даёт агенту выйти за пределы папки драйвера (например, в папку ядра)."""
    target = Path(rel_path)
    if not target.is_absolute():
        target = driver_dir / target
    target = target.resolve()
    try:
        target.relative_to(driver_dir.resolve())
    except ValueError:
        raise ValueError(f"Access outside driver directory is forbidden: {rel_path}")
    return target


def collect_driver_dirs(drivers_dir):
    """
    Собирает список папок с драйверами.
    Поддерживает и drivers/r8168, и drivers/v4l2loopback/v0.12.7 (из download_manager.py).
    """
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


# ------------------------------------------------------------
# Инструменты агента (только код драйвера + сборка и ошибки консоли)
# Никакого чтения исходников или коммитов самого ядра Linux!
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


def make_tools(driver_dir, kernel_dir, kernel_version, log_dir):
    module_dir = find_module_dir(driver_dir)
    build_count = {"n": 0}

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

        # Простая проверка: не забыла ли модель закрыть фигурную скобку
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
        return f"Reverted {rel} to original baseline."

    def git_diff():
        diff = run_git(driver_dir, "diff", "--").stdout
        return diff[:8000] if diff.strip() else "(no changes)"

    def build_driver():
        build_count["n"] += 1
        # Удаляем старые .ko перед сборкой
        for ko in driver_dir.rglob("*.ko"):
            if ".git" not in ko.parts:
                ko.unlink(missing_ok=True)

        jobs = max(1, os.cpu_count() or 4)
        cmd = ["make", f"-j{jobs}", "-C", str(kernel_dir), f"M={module_dir}", "modules"]
        t0 = time.time()
        try:
            res = subprocess.run(
                cmd,
                cwd=str(driver_dir),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=BUILD_TIMEOUT,
            )
            elapsed = time.time() - t0
            output = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
        except subprocess.TimeoutExpired:
            return f"BUILD STATUS: TIMEOUT (exceeded {BUILD_TIMEOUT}s)"

        ko_files = [
            p.relative_to(driver_dir).as_posix()
            for p in driver_dir.rglob("*.ko")
            if ".git" not in p.parts and p.stat().st_size > 0
        ]
        passed = (res.returncode == 0) and (len(ko_files) > 0)
        status = "PASS" if passed else "FAIL"

        header = (
            f"TARGET KERNEL: Linux {kernel_version}\n"
            f"EXIT CODE: {res.returncode}\n"
            f"BUILD STATUS: {status}\n"
            f"BUILT MODULES: {', '.join(ko_files) if ko_files else 'none'}\n"
            f"BUILD TIME: {elapsed:.2f} seconds\n\n"
        )
        (log_dir / f"build_{build_count['n']:02d}_{status.lower()}.log").write_text(
            header + output, encoding="utf-8"
        )
        print(f"  [build #{build_count['n']}] {status} ({elapsed:.2f}s)")

        # Важно: оставляем НАЧАЛО вывода компилятора (там всегда первая настоящая ошибка C),
        # а не только конец, где идут сотни каскадных ошибок.
        if len(output) > 8000:
            output = output[:6000] + "\n\n... [middle of compiler output truncated] ...\n\n" + output[-2000:]
        return header + output

    return {
        "list_files": list_files,
        "read_file": read_file,
        "replace_text": replace_text,
        "reset_file": reset_file,
        "build_driver": build_driver,
        "git_diff": git_diff,
    }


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

    # Fallback: Qwen в Ollama часто пишет JSON вызова прямо в текст ответа
    content = message.content or ""
    decoder = json.JSONDecoder()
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

def make_system_prompt(driver_name, kernel_version):
    """
    Чистый промпт без подсказок по конкретным коммитам ядра:
    агент ориентируется только на код драйвера и ошибки компилятора из консоли.
    """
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


def run_agent_on_driver(client, model, src_driver_dir, kernel_dir, max_iterations, num_ctx, is_ollama):
    driver_name = get_driver_label(src_driver_dir)
    kernel_version = get_kernel_version(kernel_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]

    work_dir = prepare_workdir(src_driver_dir, PROJECT_ROOT / "workspaces" / run_id / driver_name.replace("@", "_"))
    log_dir = PROJECT_ROOT / "logs" / "agent_runs" / run_id
    res_dir = PROJECT_ROOT / "results" / "agent_runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    tools = make_tools(work_dir, kernel_dir, kernel_version, log_dir)
    transcript = []
    started = time.time()

    print(f"\n=== [{driver_name}] на ядре Linux {kernel_version} (run: {run_id}) ===")

    # Шаг 0: проверяем сборку до запуска LLM.
    # Если драйвер уже собирается на этом ядре — не тратим время GPU.
    initial_build = tools["build_driver"]()
    transcript.append({"iteration": 0, "tool": "build_driver", "result": initial_build})

    if "BUILD STATUS: PASS" in initial_build:
        print(f"  -> Уже собирается без ошибок (0 итераций LLM).")
        return save_run_result(
            run_id, driver_name, src_driver_dir, work_dir, kernel_dir, kernel_version,
            model, "already_passes", 0, time.time() - started, 0, transcript, log_dir, res_dir,
        )

    user_prompt = (
        f"Fix the driver `{driver_name}` so it compiles on Linux {kernel_version}.\n\n"
        f"Driver files:\n{tools['list_files']()}\n\n"
        f"Initial build output:\n{initial_build}"
    )
    messages = [
        {"role": "system", "content": make_system_prompt(driver_name, kernel_version)},
        {"role": "user", "content": user_prompt},
    ]

    status = "failed_max_iterations"
    total_tokens = 0
    build_passed = False
    no_tool_turns = 0
    iteration = 0

    for iteration in range(1, max_iterations + 1):
        print(f"  [Итерация {iteration}/{max_iterations}]")
        kwargs = {
            "model": model,
            "messages": messages,
            "tools": TOOLS_SCHEMA,
            "temperature": 0.1,
        }
        if is_ollama and num_ctx > 0:
            kwargs["extra_body"] = {"options": {"num_ctx": num_ctx}}

        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:
            print(f"  [API error] {e}")
            status = "api_error"
            break

        msg = resp.choices[0].message
        if resp.usage:
            total_tokens += (resp.usage.prompt_tokens or 0) + (resp.usage.completion_tokens or 0)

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
            transcript.append({"iteration": iteration, "type": "text", "content": msg.content or ""})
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

        if build_passed:
            status = "repaired"
            print(f"  -> УСПЕХ! Драйвер исправлен за {iteration} итер.")
            break

    return save_run_result(
        run_id, driver_name, src_driver_dir, work_dir, kernel_dir, kernel_version,
        model, status, iteration, time.time() - started, total_tokens, transcript, log_dir, res_dir,
    )


def save_run_result(
    run_id, driver_name, src_dir, work_dir, kernel_dir, kernel_version,
    model, status, iterations, duration, total_tokens, transcript, log_dir, res_dir,
):
    diff = run_git(work_dir, "diff", "--").stdout
    (res_dir / "final.diff").write_text(diff, encoding="utf-8")
    (log_dir / "transcript.json").write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "run_id": run_id,
        "driver": driver_name,
        "kernel": kernel_version,
        "model": model,
        "status": status,
        "iterations": iterations,
        "duration_sec": round(duration, 2),
        "total_tokens": total_tokens,
        "source_dir": str(src_dir),
        "work_dir": str(work_dir),
        "kernel_dir": str(kernel_dir),
        "diff_path": str(res_dir / "final.diff"),
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ------------------------------------------------------------
# Сводная таблица по всем драйверам и ядрам + точка входа CLI
# ------------------------------------------------------------

def save_matrix_report(drivers, kernels, results_grid, all_runs):
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / f"batch_{batch_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Печатаем понятную таблицу в консоль
    col_w = 18
    drv_w = max([len(d) for d in drivers] + [16]) + 2
    header = "Driver".ljust(drv_w) + "| " + " | ".join(k.ljust(col_w) for k in kernels)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    csv_rows = [["driver", *kernels]]
    for d in drivers:
        cells = []
        for k in kernels:
            r = results_grid.get((d, k))
            if not r:
                cell = "-"
            elif r["status"] == "already_passes":
                cell = "OK (no fix needed)"
            elif r["status"] == "repaired":
                cell = f"FIXED ({r['iterations']} it)"
            else:
                cell = "FAIL"
            cells.append(cell)
        print(d.ljust(drv_w) + "| " + " | ".join(c.ljust(col_w) for c in cells))
        csv_rows.append([d, *cells])

    print("=" * len(header))

    with (out_dir / "matrix.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)
    (out_dir / "runs.json").write_text(json.dumps(all_runs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Отчёт сохранён: {out_dir / 'matrix.csv'} и {out_dir / 'runs.json'}")


def main():
    parser = argparse.ArgumentParser(description="Simple Baseline Linux Driver Repair Agent")
    parser.add_argument("--driver", type=Path, help="Папка одного драйвера")
    parser.add_argument("--drivers-dir", type=Path, help="Папка со множеством драйверов (например ./drivers)")
    parser.add_argument("--kernel", type=Path, help="Папка одного ядра Linux")
    parser.add_argument("--kernels-dir", type=Path, help="Папка с несколькими ядрами Linux (например ./kernels)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Модель (по умолчанию {DEFAULT_MODEL})")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="URL Ollama / OpenAI API")
    parser.add_argument("--api-key", default="ollama", help="API ключ")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help="Размер контекста для Ollama")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS, help="Лимит шагов агента")
    args = parser.parse_args()

    # Собираем список драйверов
    drivers = []
    if args.driver:
        drivers.append(args.driver.resolve())
    if args.drivers_dir:
        drivers.extend(collect_driver_dirs(args.drivers_dir.resolve()))

    # Собираем список ядер
    kernels = []
    if args.kernel:
        kernels.append(args.kernel.resolve())
    if args.kernels_dir:
        kernels.extend(
            sorted(p.resolve() for p in args.kernels_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
        )

    if not drivers or not kernels:
        parser.print_help()
        print("\nПример запуска на одном драйвере:")
        print("  python3 agent.py --driver ./drivers/v4l2loopback/v0.12.7 --kernel ./kernels/linux-6.12")
        print("\nПример запуска на куче драйверов и всех ядрах:")
        print("  python3 dataset/download_manager.py --top 20 --versions 1 --strategy older")
        print("  python3 agent.py --drivers-dir ./drivers --kernels-dir ./kernels")
        sys.exit(1)

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    is_ollama = ("11434" in args.base_url) or (args.api_key == "ollama")

    driver_labels = []
    kernel_labels = [f"linux-{get_kernel_version(k)}" for k in kernels]
    grid = {}
    all_runs = []

    for d_dir in drivers:
        if not d_dir.is_dir():
            print(f"[Пропуск] Папка драйвера не найдена: {d_dir}")
            continue
        d_label = get_driver_label(d_dir)
        driver_labels.append(d_label)

        for k_dir, k_label in zip(kernels, kernel_labels):
            if not (k_dir / "Makefile").is_file():
                print(f"[Пропуск] Некорректная папка ядра: {k_dir}")
                continue

            summary = run_agent_on_driver(
                client=client,
                model=args.model,
                src_driver_dir=d_dir,
                kernel_dir=k_dir,
                max_iterations=args.max_iterations,
                num_ctx=args.num_ctx,
                is_ollama=is_ollama,
            )
            grid[(d_label, k_label)] = summary
            all_runs.append(summary)

    if len(all_runs) > 1:
        save_matrix_report(driver_labels, kernel_labels, grid, all_runs)


if __name__ == "__main__":
    main()
