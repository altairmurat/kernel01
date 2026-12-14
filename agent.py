import os
import json
import time
import uuid
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime, timezone

from openai import OpenAI


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "qwen2.5-coder:14b"
BASE_URL = "http://localhost:11434/v1"

PROJECT_ROOT = Path(
    os.path.expanduser("~/kernel-agent-experiment")
).resolve()

EXPERIMENT_ROOT = Path(
    os.environ.get(
        "EXPERIMENT_ROOT",
        str(PROJECT_ROOT / "experiments/independent/declaration-warning"),
    )
).resolve()

KERNEL_DIR = (PROJECT_ROOT / "kernels/linux-6.1").resolve()
KERNEL_VERSION = "6.1.0"

MAX_ITERATIONS = 24
MAX_NO_TOOL_RESPONSES = 3
MAX_FILE_SIZE = 1_000_000
MAX_LOG_OUTPUT = 12000
TOOL_RESULT_LIMIT = 16000
TOOL_TIMEOUT = 180

LOG_ROOT = PROJECT_ROOT / "logs/agent_runs"
RESULT_ROOT = PROJECT_ROOT / "results/agent_runs"

client = OpenAI(base_url=BASE_URL, api_key="ollama")
CURRENT_RUN_LOG_DIR = None


# ============================================================
# VALIDATION AND HELPERS
# ============================================================

def validate_environment():
    if not EXPERIMENT_ROOT.is_dir():
        raise RuntimeError(f"Experiment directory does not exist: {EXPERIMENT_ROOT}")
    if not KERNEL_DIR.is_dir():
        raise RuntimeError(f"Kernel directory does not exist: {KERNEL_DIR}")
    if not (EXPERIMENT_ROOT / ".git").exists():
        raise RuntimeError("Experiment directory is not a Git repository.")
    if not (EXPERIMENT_ROOT / "v4l2loopback.c").is_file():
        raise RuntimeError("v4l2loopback.c was not found.")
    if not (KERNEL_DIR / "Module.symvers").is_file():
        raise RuntimeError("Kernel Module.symvers was not found.")


def resolve_path(path):
    target = Path(path)
    if not target.is_absolute():
        target = EXPERIMENT_ROOT / target
    target = target.resolve()
    try:
        target.relative_to(EXPERIMENT_ROOT)
    except ValueError:
        raise ValueError("Access outside the experiment directory is forbidden.")
    return target


def git_command(*args):
    return subprocess.run(
        ["git", *args],
        cwd=str(EXPERIMENT_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )


def get_git_diff():
    return git_command("diff", "--").stdout


def get_git_status():
    return git_command("status", "--short").stdout


def source_fingerprint():
    diff = git_command("diff", "--binary").stdout
    return hashlib.sha256(diff.encode()).hexdigest()


def save_build_log(name, content):
    if CURRENT_RUN_LOG_DIR:
        (CURRENT_RUN_LOG_DIR / name).write_text(content)


# ============================================================
# TOOLS
# ============================================================

def list_files(path="."):
    target = resolve_path(path)
    if not target.exists():
        return f"Path does not exist: {path}"
    if target.is_file():
        return target.name
    lines = []
    for item in sorted(target.iterdir()):
        if item.name == ".git":
            continue
        lines.append(f"{'DIR ' if item.is_dir() else 'FILE'} {item.name}")
    return "\n".join(lines) if lines else "(empty directory)"


def read_file(path, start_line=1, max_lines=250):
    """Read a bounded, line-numbered section of a file in the experiment."""
    target = resolve_path(path)
    if not target.is_file():
        return f"Not a file: {path}"
    if target.stat().st_size > MAX_FILE_SIZE:
        return "File is too large to read."
    if not isinstance(start_line, int) or start_line < 1:
        return "READ REJECTED: start_line must be an integer >= 1."
    if not isinstance(max_lines, int) or not 1 <= max_lines <= 500:
        return "READ REJECTED: max_lines must be between 1 and 500."

    lines = target.read_text(errors="replace").splitlines()
    if start_line > len(lines):
        return f"Requested line {start_line}; file has only {len(lines)} lines."
    end_line = min(len(lines), start_line + max_lines - 1)
    numbered = [
        f"{line_no:5d}: {lines[line_no - 1]}"
        for line_no in range(start_line, end_line + 1)
    ]
    return (
        f"FILE: {target.name}\nLINES: {start_line}-{end_line} "
        f"of {len(lines)}\n" + "\n".join(numbered)
    )


def write_source_file(path, content):
    """Whole-file write, retained as a fallback. Prefer replace_source_text."""
    target = resolve_path(path)
    if target.suffix not in {".c", ".h"}:
        return "WRITE REJECTED: Only .c and .h source files may be modified."
    if target.name in {"Makefile", "Kbuild"}:
        return "WRITE REJECTED: Build files are protected."
    if not target.is_file():
        return "WRITE REJECTED: Target source file must already exist."
    if len(content.encode()) > MAX_FILE_SIZE:
        return "WRITE REJECTED: New content is too large."
    target.write_text(content)
    return f"Successfully updated source file: {target.name}"


def replace_source_text(path, old_text, new_text, start_line=None):
    """Safely replace one exact source snippet."""
    target = resolve_path(path)
    if target.suffix not in {".c", ".h"} or target.name in {"Makefile", "Kbuild"}:
        return "WRITE REJECTED: Only C source/header files may be modified."
    if not target.is_file():
        return "WRITE REJECTED: Target source file must already exist."

    content = target.read_text(errors="replace")
    count = content.count(old_text)
    if count == 0:
        return (
            f"REPLACEMENT REJECTED: Exact old_text was not found in {target.name}. "
            "Check whitespace and indentation against read_file output."
        )

    if count == 1:
        updated = content.replace(old_text, new_text, 1)
    else:
        if start_line is None:
            return (
                f"REPLACEMENT REJECTED: Exact old_text occurs {count} times in {target.name}. "
                "Include 1-2 surrounding lines in old_text/new_text, or provide start_line."
            )

        lines = content.splitlines(keepends=True)
        target_char_idx = sum(
            len(lines[i]) for i in range(min(len(lines), max(0, start_line - 1)))
        )

        matches = []
        pos = 0
        while True:
            idx = content.find(old_text, pos)
            if idx == -1:
                break
            matches.append(idx)
            pos = idx + len(old_text)

        best_match = min(matches, key=lambda m: abs(m - target_char_idx))
        updated = (
            content[:best_match]
            + new_text
            + content[best_match + len(old_text):]
        )

    if len(updated.encode()) > MAX_FILE_SIZE:
        return "REPLACEMENT REJECTED: Resulting file is too large."
    target.write_text(updated)
    return (
        f"Successfully replaced one exact snippet in {target.name}. "
        "Use check_diff to inspect the change."
    )


def build_driver():
    """Clean-build the experiment driver against the prepared Linux 6.1 tree."""
    ko_file = EXPERIMENT_ROOT / "v4l2loopback.ko"
    if ko_file.exists():
        ko_file.unlink()

    command = [
        "make", "-C", str(KERNEL_DIR),
        f"M={EXPERIMENT_ROOT}", "modules",
    ]
    print(f"\n[BUILD] Target: Linux {KERNEL_VERSION}")
    print("[BUILD] Command:", " ".join(command))

    started = time.time()
    try:
        result = subprocess.run(
            command,
            cwd=str(EXPERIMENT_ROOT),
            capture_output=True,
            text=True,
            timeout=TOOL_TIMEOUT,
        )
        elapsed = time.time() - started
        output = result.stdout
        if result.stderr:
            output += "\n[STDERR]\n" + result.stderr

        success = (
            result.returncode == 0
            and ko_file.is_file()
            and ko_file.stat().st_size > 0
        )
        status = "PASS" if success else "FAIL"
        log = (
            f"TARGET: Linux {KERNEL_VERSION}\n"
            f"COMMAND: {' '.join(command)}\n"
            f"EXIT CODE: {result.returncode}\n"
            f"BUILD STATUS: {status}\n"
            f"BUILD TIME: {elapsed:.2f} seconds\n\n"
            f"{output}"
        )
        save_build_log(
            f"build-{int(time.time() * 1000)}.log",
            log,
        )
        print(f"[BUILD] {status} ({elapsed:.2f}s)")
        return log[-MAX_LOG_OUTPUT:]

    except subprocess.TimeoutExpired as exc:
        output = f"stdout:\n{exc.stdout}\nstderr:\n{exc.stderr}"
        log = f"BUILD STATUS: TIMEOUT\nTARGET: Linux {KERNEL_VERSION}\n{output}"
        save_build_log("build-timeout.log", log)
        return log[-MAX_LOG_OUTPUT:]


def check_diff():
    diff = get_git_diff()
    whitespace = git_command("diff", "--check")
    status = get_git_status()
    names = git_command("diff", "--name-only")
    changed_files = names.stdout.strip() or "(no tracked files changed)"
    return (
        "GIT STATUS:\n" + (status or "(clean)")
        + "\n\nCHANGED TRACKED FILES:\n" + changed_files
        + "\n\nGIT DIFF:\n" + (diff or "(no tracked changes)")
        + "\n\nDIFF CHECK:\n"
        + (whitespace.stdout or "(no whitespace errors)")
        + f"\nEXIT CODE: {whitespace.returncode}"
    )


FUNCTIONS = {
    "list_files": list_files,
    "read_file": read_file,
    "write_source_file": write_source_file,
    "replace_source_text": replace_source_text,
    "build_driver": build_driver,
    "check_diff": check_diff,
}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the experiment directory. path defaults to '.'.",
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
            "description": "Read a file inside the experiment directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "max_lines": {"type": "integer", "minimum": 1, "maximum": 500},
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
                "Safely replace an exact source snippet in an existing .c or .h file. "
                "Include surrounding context lines or pass start_line to resolve multiple occurrences."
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
            "description": "Rewrite an existing .c or .h source file only when replace_source_text is not practical.",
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
            "name": "build_driver",
            "description": "Build the driver against Linux 6.1.0 kernel source. Returns BUILD STATUS: PASS or FAIL.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_diff",
            "description": "Show Git status, source diff, and git diff --check.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


SYSTEM_PROMPT = f"""
You are an autonomous Linux out-of-tree driver repair research agent.

Experiment directory: {EXPERIMENT_ROOT}
Target kernel: Linux {KERNEL_VERSION}
Kernel source: {KERNEL_DIR}

You have these tools:
- list_files, read_file, replace_source_text, write_source_file, check_diff, build_driver

CRITICAL INSTRUCTIONS FOR C90 'declaration-after-statement' FIX:
In Linux C90, variable declarations cannot follow executable code in the same block.
There are TWO valid ways to fix it:
1. BEST WAY: Move the variable declaration to the top of the function where other local variables are declared (read lines 2240-2260 of v4l2loopback.c to find the top of v4l2_loopback_mmap), and leave only the assignment 'index = offset / dev->buffer_size;' at line 2275.
2. SCOPED BLOCK: If enclosing in braces {{ ... }}, you MUST include BOTH the opening '{{' AND the closing '}}' around the entire case block before 'break;':
   example:
   old_text:
\t\tu32 index = offset / dev->buffer_size;
\t\tbuffer = &dev->buffers[index];
\t\taddr = dev->image + offset;
\t\tbreak;
   new_text:
\t\t{{
\t\t\tu32 index = offset / dev->buffer_size;
\t\t\tbuffer = &dev->buffers[index];
\t\t\taddr = dev->image + offset;
\t\t\tbreak;
\t\t}}
NEVER output an unclosed opening brace '{{'!

Mandatory workflow:
1. Reproduce the baseline error with build_driver.
2. Inspect the file around line 2240-2285 with read_file.
3. Apply the minimal correct fix with replace_source_text.
4. Verify diff with check_diff.
5. Compile with build_driver.
6. Once PASS, run check_diff one last time.
7. Finish by reporting root cause, exact fix, and verified PASS.
"""


# ============================================================
# TOOL-CALL PARSING
# ============================================================

def _normalise_call(obj, call_id):
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    return {"id": call_id, "name": obj["name"], "arguments": args}


def extract_text_tool_calls(content, iteration):
    if not content:
        return []

    decoder = json.JSONDecoder()
    calls = []
    seen = set()

    for index, char in enumerate(content):
        if char != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(content[index:])
        except json.JSONDecodeError:
            continue

        call = _normalise_call(obj, f"text_{iteration}_{index}")
        if call and call["name"] in FUNCTIONS:
            signature = (
                call["name"],
                json.dumps(call["arguments"], sort_keys=True),
            )
            if signature not in seen:
                seen.add(signature)
                calls.append(call)

    return calls


def extract_calls(message, iteration):
    native_calls = getattr(message, "tool_calls", None) or []
    if native_calls:
        calls = []
        for index, call in enumerate(native_calls):
            try:
                args = json.loads(call.function.arguments or "{}")
                if isinstance(args, dict):
                    calls.append({
                        "id": call.id or f"native_{iteration}_{index}",
                        "name": call.function.name,
                        "arguments": args,
                        "native": True,
                    })
            except (json.JSONDecodeError, TypeError) as exc:
                print("[PARSER ERROR]", exc)
        return calls

    calls = extract_text_tool_calls(message.content or "", iteration)
    for call in calls:
        call["native"] = False
    return calls


# ============================================================
# AGENT LOOP
# ============================================================

def run_agent(task):
    global CURRENT_RUN_LOG_DIR

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_" + uuid.uuid4().hex[:8]
    )
    run_log_dir = LOG_ROOT / run_id
    run_result_dir = RESULT_ROOT / run_id
    run_log_dir.mkdir(parents=True, exist_ok=True)
    run_result_dir.mkdir(parents=True, exist_ok=True)
    CURRENT_RUN_LOG_DIR = run_log_dir

    transcript_path = run_log_dir / "transcript.json"
    events_path = run_log_dir / "events.jsonl"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    transcript = []
    started = time.time()
    prompt_tokens = 0
    completion_tokens = 0
    status = "max_iterations_reached"
    
    last_action = None
    consecutive_repeats = 0
    no_tool_responses = 0
    iteration = 0

    workflow = {
        "source_modified": False,
        "diff_validated": False,
        "build_pass": False,
        "final_diff_validated": False,
    }

    def record_event(iteration_number, tool_name, arguments, result, native):
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "iteration": iteration_number,
            "tool": tool_name,
            "arguments": arguments,
            "result": result,
            "native": native,
        }
        with events_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def diff_is_valid(result):
        return (
            "DIFF CHECK:" in result
            and "EXIT CODE: 0" in result
            and "GIT DIFF:\n(no tracked changes)" not in result
        )

    print("\nRun ID:", run_id)
    print("Experiment:", EXPERIMENT_ROOT)
    print("Target: Linux", KERNEL_VERSION)
    print("-" * 60)

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n[Iteration {iteration}/{MAX_ITERATIONS}]")
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                temperature=0.1,
            )
        except Exception as exc:
            print("[API ERROR]", repr(exc))
            status = "api_error"
            break

        message = response.choices[0].message
        if response.usage:
            prompt_tokens += response.usage.prompt_tokens or 0
            completion_tokens += response.usage.completion_tokens or 0

        calls = extract_calls(message, iteration)
        native_calls = getattr(message, "tool_calls", None) or []

        if native_calls:
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": c.function.arguments,
                        },
                    }
                    for c in native_calls
                ],
            })
        else:
            messages.append({
                "role": "assistant",
                "content": message.content or "",
            })

        if not calls:
            no_tool_responses += 1
            print("\n[Model response without tool calls]")
            print(message.content or "(Empty response)")
            transcript.append({
                "iteration": iteration,
                "type": "non_tool_response",
                "content": message.content or "",
                "workflow": dict(workflow),
            })

            if (
                workflow["source_modified"]
                and workflow["diff_validated"]
                and workflow["build_pass"]
                and workflow["final_diff_validated"]
            ):
                status = "completed_verified"
                break

            if no_tool_responses >= MAX_NO_TOOL_RESPONSES:
                status = "incomplete_no_tool_call"
                print(
                    "[STOP] Model repeatedly returned text without tool calls; "
                    "verification requirements were not satisfied."
                )
                break

            missing = []
            if not workflow["source_modified"]:
                missing.append("make the minimal source edit using replace_source_text")
            if not workflow["diff_validated"]:
                missing.append("run check_diff and inspect the patch")
            if not workflow["build_pass"]:
                missing.append("run build_driver and repair any compiler errors")
            if not workflow["final_diff_validated"]:
                missing.append("run check_diff again after a successful build")

            messages.append({
                "role": "user",
                "content": (
                    "Your previous response did not call any tool, so the task "
                    "is not complete. Continue by calling the next required tool now. "
                    "Remaining requirements: " + "; ".join(missing)
                ),
            })
            continue

        no_tool_responses = 0
        fallback_results = []

        for call in calls:
            name = call["name"]
            arguments = call["arguments"]
            call_id = call["id"]
            is_native = call.get("native", False)

            call_signature = (name, json.dumps(arguments, sort_keys=True))
            
            # Check for consecutive identical calls only
            if call_signature == last_action:
                consecutive_repeats += 1
            else:
                consecutive_repeats = 0
                last_action = call_signature

            if consecutive_repeats >= 2 and name in {"replace_source_text", "write_source_file"}:
                result = (
                    "STOP: This identical source edit has been attempted 3 times consecutively. "
                    "Read the relevant lines with read_file and provide proper context."
                )
            elif name not in FUNCTIONS:
                result = f"Unknown tool: {name}"
            else:
                try:
                    result = FUNCTIONS[name](**arguments)
                except Exception as exc:
                    result = f"Tool execution error: {type(exc).__name__}: {exc}"

            result = str(result)
            if len(result) > TOOL_RESULT_LIMIT:
                result = result[:TOOL_RESULT_LIMIT] + "\n[Tool output truncated]"

            print(f"\n[TOOL] {name}")
            print(json.dumps(arguments, indent=2, ensure_ascii=False))
            print(result[:3000])

            # Reset consecutive repeat tracking if file was modified
            if name in {"replace_source_text", "write_source_file"} and result.startswith("Successfully"):
                workflow["source_modified"] = True
                workflow["diff_validated"] = False
                workflow["build_pass"] = False
                workflow["final_diff_validated"] = False
                consecutive_repeats = 0

            if name == "check_diff" and diff_is_valid(result):
                if workflow["source_modified"]:
                    if workflow["build_pass"]:
                        workflow["final_diff_validated"] = True
                    else:
                        workflow["diff_validated"] = True

            if name == "build_driver":
                workflow["build_pass"] = (
                    workflow["source_modified"]
                    and "BUILD STATUS: PASS" in result
                )
                workflow["final_diff_validated"] = False

            transcript.append({
                "iteration": iteration,
                "type": "tool_call",
                "tool": name,
                "arguments": arguments,
                "result": result,
                "native": is_native,
                "workflow": dict(workflow),
            })
            record_event(iteration, name, arguments, result, is_native)

            if is_native:
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": result,
                })
            else:
                fallback_results.append(f"Tool `{name}` returned:\n{result}")

        if fallback_results:
            messages.append({
                "role": "user",
                "content": (
                    "Tool results are below. Continue the repair workflow:\n\n"
                    + "\n\n".join(fallback_results)
                ),
            })

        transcript_path.write_text(
            json.dumps(transcript, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if (
            workflow["source_modified"]
            and workflow["diff_validated"]
            and workflow["build_pass"]
            and workflow["final_diff_validated"]
        ):
            status = "completed_verified"
            print("\n[VERIFIED] Source edit, diff checks, and build all passed.")
            break

    duration = time.time() - started
    diff = get_git_diff()
    git_status = get_git_status()
    (run_result_dir / "final.diff").write_text(diff, encoding="utf-8")
    (run_result_dir / "git_status.txt").write_text(git_status, encoding="utf-8")

    summary = {
        "run_id": run_id,
        "task": task,
        "model": MODEL,
        "experiment_root": str(EXPERIMENT_ROOT),
        "kernel_version": KERNEL_VERSION,
        "kernel_dir": str(KERNEL_DIR),
        "duration_seconds": round(duration, 2),
        "iterations_used": iteration,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "status": status,
        "workflow_verification": workflow,
        "git_status": git_status,
        "final_diff_path": str(run_result_dir / "final.diff"),
    }
    (run_result_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    transcript_path.write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("RUN SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nLogs:", run_log_dir)
    print("Results:", run_result_dir)

    CURRENT_RUN_LOG_DIR = None
    return summary


# ============================================================
# MULTILINE INPUT
# ============================================================

def main():
    validate_environment()

    print("=" * 60)
    print("LINUX KERNEL DRIVER REPAIR AGENT")
    print("=" * 60)
    print("Model:", MODEL)
    print("Experiment:", EXPERIMENT_ROOT)
    print("Target kernel: Linux", KERNEL_VERSION)
    print("\nEnter your task. Type END on a separate line to submit.")
    print("Type EXIT on a separate line to quit.")

    while True:
        print("\nTask (finish with END):")
        lines = []
        while True:
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                return
            if line.strip() == "END":
                break
            if line.strip() == "EXIT":
                return
            lines.append(line)

        task = "\n".join(lines).strip()
        if task:
            run_agent(task)


if __name__ == "__main__":
    main()
