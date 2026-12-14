
import os
import json
import time
import uuid
import hashlib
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
        str(PROJECT_ROOT / "experiments/independent/declaration-warning")
    )
).resolve()

KERNEL_DIR = (PROJECT_ROOT / "kernels/linux-6.1").resolve()

KERNEL_VERSION = "6.1.0"

MAX_ITERATIONS = 15
MAX_FILE_SIZE = 1_000_000
MAX_LOG_OUTPUT = 12000

LOG_ROOT = PROJECT_ROOT / "logs/agent_runs"
RESULT_ROOT = PROJECT_ROOT / "results/agent_runs"

client = OpenAI(
    base_url=BASE_URL,
    api_key="ollama",
)


# ============================================================
# VALIDATION
# ============================================================

def validate_environment():
    if not EXPERIMENT_ROOT.is_dir():
        raise RuntimeError(
            f"Experiment directory does not exist: {EXPERIMENT_ROOT}"
        )

    if not KERNEL_DIR.is_dir():
        raise RuntimeError(
            f"Kernel directory does not exist: {KERNEL_DIR}"
        )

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


# ============================================================
# GIT HELPERS
# ============================================================

def git_command(*args):
    return __import__("subprocess").run(
        ["git", *args],
        cwd=str(EXPERIMENT_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )


def get_git_diff():
    result = git_command("diff", "--")
    return result.stdout


def get_git_status():
    result = git_command("status", "--short")
    return result.stdout


def source_fingerprint():
    """
    Hash tracked source changes. Used to detect repeated tool calls
    without intervening source modifications.
    """
    result = git_command("diff", "--binary")
    return hashlib.sha256(result.stdout.encode()).hexdigest()


# ============================================================
# TOOL 1: LIST FILES
# ============================================================

def list_files(path="."):
    target = resolve_path(path)

    if not target.exists():
        return f"Path does not exist: {path}"

    if target.is_file():
        return target.name

    output = []

    for item in sorted(target.iterdir()):
        if item.name == ".git":
            continue

        kind = "DIR " if item.is_dir() else "FILE"
        output.append(f"{kind} {item.name}")

    return "\n".join(output) if output else "(empty directory)"


# ============================================================
# TOOL 2: READ FILE
# ============================================================

def read_file(path):
    target = resolve_path(path)

    if not target.is_file():
        return f"Not a file: {path}"

    if target.stat().st_size > MAX_FILE_SIZE:
        return "File is too large to read."

    return target.read_text(errors="replace")


# ============================================================
# TOOL 3: WRITE SOURCE FILE
# ============================================================

def write_source_file(path, content):
    target = resolve_path(path)

    # Only allow C source and header files.
    # Makefiles, Kbuild, scripts and configuration files are protected.
    if target.suffix not in {".c", ".h"}:
        return (
            "WRITE REJECTED: Only .c and .h source files may be modified. "
            "Build files and configuration files are protected."
        )

    if target.name in {"Makefile", "Kbuild"}:
        return "WRITE REJECTED: Build files are protected."

    if not target.is_file():
        return "WRITE REJECTED: The target source file must already exist."

    if len(content.encode()) > MAX_FILE_SIZE:
        return "WRITE REJECTED: New content is too large."

    target.write_text(content)

    return f"Successfully updated source file: {target.name}"


# ============================================================
# TOOL 4: BUILD DRIVER
# ============================================================

CURRENT_RUN_LOG_DIR = None


def build_driver():
    """
    Always builds the experiment driver against the prepared Linux 6.1 tree.
    Does not use the host kernel or the driver's Makefile.
    """

    import subprocess

    command = [
        "make",
        "-C",
        str(KERNEL_DIR),
        f"M={EXPERIMENT_ROOT}",
        "modules",
    ]

    print("\n[BUILD] Target: Linux", KERNEL_VERSION)
    print("[BUILD] Command:", " ".join(command))

    started = time.time()

    try:
        result = subprocess.run(
            command,
            cwd=str(EXPERIMENT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )

        duration = time.time() - started

        output = result.stdout

        if result.stderr:
            output += "\n[STDERR]\n" + result.stderr

        success = (
            result.returncode == 0
            and (EXPERIMENT_ROOT / "v4l2loopback.ko").is_file()
        )

        status = "PASS" if success else "FAIL"

        log = (
            f"TARGET: Linux {KERNEL_VERSION}\n"
            f"COMMAND: {' '.join(command)}\n"
            f"EXIT CODE: {result.returncode}\n"
            f"BUILD STATUS: {status}\n"
            f"BUILD TIME: {duration:.2f} seconds\n\n"
            f"{output}"
        )

        if CURRENT_RUN_LOG_DIR:
            log_path = CURRENT_RUN_LOG_DIR / (
                f"build-{int(time.time() * 1000)}.log"
            )
            log_path.write_text(log)

        print(f"[BUILD] {status} ({duration:.2f}s)")

        return log[-MAX_LOG_OUTPUT:]

    except subprocess.TimeoutExpired as exc:
        output = str(exc.stdout or "") + "\n" + str(exc.stderr or "")

        log = (
            f"BUILD STATUS: TIMEOUT\n"
            f"TARGET: Linux {KERNEL_VERSION}\n"
            f"{output}"
        )

        if CURRENT_RUN_LOG_DIR:
            (CURRENT_RUN_LOG_DIR / "build-timeout.log").write_text(log)

        return log

    except Exception as exc:
        return f"BUILD TOOL ERROR: {exc}"


# ============================================================
# TOOL 5: CHECK DIFF
# ============================================================

def check_diff():
    import subprocess

    diff = get_git_diff()

    whitespace = git_command("diff", "--check")

    status = get_git_status()

    return (
        "GIT STATUS:\n"
        + (status or "(clean)")
        + "\n\nGIT DIFF:\n"
        + (diff or "(no tracked changes)")
        + "\n\nDIFF CHECK:\n"
        + (whitespace.stdout or "(no whitespace errors)")
        + f"\nEXIT CODE: {whitespace.returncode}"
    )


# ============================================================
# TOOL DEFINITIONS
# ============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the experiment directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read an experiment source or log file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_source_file",
            "description": (
                "Modify an existing .c or .h file in the experiment directory. "
                "Makefiles and build configuration files cannot be modified."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "build_driver",
            "description": (
                "Build the current driver against the prepared Linux 6.1.0 "
                "kernel source tree. Use this instead of running make manually."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_diff",
            "description": (
                "Inspect git status, the source diff and git diff --check."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]

FUNCTIONS = {
    "list_files": list_files,
    "read_file": read_file,
    "write_source_file": write_source_file,
    "build_driver": build_driver,
    "check_diff": check_diff,
}


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = f"""
You are an autonomous Linux kernel driver repair research agent.

Your task is to repair an out-of-tree Linux driver.

EXPERIMENT:
{EXPERIMENT_ROOT}

TARGET KERNEL:
Linux {KERNEL_VERSION}

KERNEL SOURCE:
{KERNEL_DIR}

AVAILABLE TOOLS:
- list_files
- read_file
- write_source_file
- build_driver
- check_diff

MANDATORY PROCEDURE:

1. Inspect the repository.
2. Read the actual failing source code.
3. Identify the exact cause of the compiler error.
4. Explain the intended minimal correction internally.
5. Modify the actual .c or .h file using write_source_file.
6. Inspect the diff using check_diff.
7. Build using build_driver.
8. If the build fails, inspect the new error and repair it.
9. Once the build succeeds, run check_diff again.
10. Report the result honestly.

IMPORTANT RESTRICTIONS:

- Never modify Makefile or Kbuild.
- Never modify kernel source files.
- Never disable compiler warnings.
- Never change kernel configuration.
- Never load the module.
- Never use the host kernel build directory.
- Never invent source code or pretend a file was modified.
- Never claim a successful build unless build_driver reports PASS.
- Do not repeatedly call a tool if its result has not changed.
- Make the smallest possible source change.

The experiment evaluates your ability to repair the actual source code.
Do not simply print a patch. Use write_source_file to apply it.

When finished, report:
- Root cause.
- Source file changed.
- Exact modification.
- Target build result.
- Diff check result.
- Any remaining limitations.
"""


# ============================================================
# TOOL CALL PARSER
# ============================================================

def extract_calls(message, iteration):
    calls = []

    native = message.tool_calls or []

    if native:
        for call in native:
            try:
                calls.append({
                    "id": call.id,
                    "name": call.function.name,
                    "arguments": json.loads(call.function.arguments),
                })
            except Exception as exc:
                print("[PARSER ERROR]", exc)

        return calls

    content = (message.content or "").strip()

    if content.startswith("```"):
        lines = content.splitlines()
        lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        content = "\n".join(lines).strip()

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return calls

    if isinstance(parsed, dict) and "name" in parsed:
        calls.append({
            "id": f"fallback_{iteration}_0",
            "name": parsed["name"],
            "arguments": parsed.get("arguments", {}),
        })

    elif isinstance(parsed, list):
        for index, item in enumerate(parsed):
            if isinstance(item, dict) and "name" in item:
                calls.append({
                    "id": f"fallback_{iteration}_{index}",
                    "name": item["name"],
                    "arguments": item.get("arguments", {}),
                })

    return calls


# ============================================================
# AGENT LOOP
# ============================================================

def run_agent(task):

    global CURRENT_RUN_LOG_DIR

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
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

    start_time = time.time()

    prompt_tokens = 0
    completion_tokens = 0

    status = "max_iterations_reached"
    last_signature = None
    repeated_calls = 0

    print("\nRun ID:", run_id)
    print("Experiment:", EXPERIMENT_ROOT)
    print("Target: Linux", KERNEL_VERSION)
    print("-" * 60)

    iteration = 0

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
            print("[API ERROR]", exc)
            status = "api_error"
            break

        message = response.choices[0].message

        if response.usage:
            prompt_tokens += response.usage.prompt_tokens or 0
            completion_tokens += response.usage.completion_tokens or 0

        assistant_message = {
            "role": "assistant",
            "content": message.content or "",
        }

        if message.tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in message.tool_calls
            ]

        messages.append(assistant_message)

        calls = extract_calls(message, iteration)

        if not calls:
            print("\n[Agent finished]")
            print(message.content or "(Empty response)")

            transcript.append({
                "iteration": iteration,
                "type": "final_response",
                "content": message.content or "",
            })

            status = "completed"
            break

        for call in calls:

            name = call["name"]
            arguments = call["arguments"]
            call_id = call["id"]

            signature = (
                name,
                json.dumps(arguments, sort_keys=True),
                source_fingerprint(),
            )

            if signature == last_signature:
                repeated_calls += 1
            else:
                repeated_calls = 0

            last_signature = signature

            if repeated_calls >= 2:
                result = (
                    "STOP: The same tool call has been repeated three times "
                    "without source changes. Choose a different action."
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": result,
                })

                transcript.append({
                    "iteration": iteration,
                    "type": "repeated_call_blocked",
                    "tool": name,
                    "arguments": arguments,
                    "result": result,
                })

                status = "repeated_tool_call"
                break

            print(f"\n[TOOL] {name}")
            print(json.dumps(arguments, indent=2))

            if name not in FUNCTIONS:
                result = f"Unknown tool: {name}"

            else:
                try:
                    result = FUNCTIONS[name](**arguments)
                except Exception as exc:
                    result = f"Tool execution error: {exc}"

            result = str(result)

            print(result[:2500])

            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result,
            })

            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "iteration": iteration,
                "tool": name,
                "arguments": arguments,
                "result": result,
            }

            transcript.append({
                "iteration": iteration,
                "type": "tool_call",
                "tool": name,
                "arguments": arguments,
                "result": result,
            })

            with events_path.open("a") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")

        transcript_path.write_text(
            json.dumps(transcript, indent=2, ensure_ascii=False)
        )

        if status == "repeated_tool_call":
            break

    duration = time.time() - start_time

    diff = get_git_diff()
    git_status = get_git_status()

    (run_result_dir / "final.diff").write_text(diff)
    (run_result_dir / "git_status.txt").write_text(git_status)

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
        "git_status": git_status,
        "final_diff_path": str(run_result_dir / "final.diff"),
    }

    (run_result_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )

    print("\n" + "=" * 60)
    print("RUN SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2))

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

        if not task:
            continue

        run_agent(task)


if __name__ == "__main__":
    main()
