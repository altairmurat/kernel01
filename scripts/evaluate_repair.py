#!/usr/bin/env python3

import difflib
import json
import re
import subprocess
import sys
from pathlib import Path


EXPRESSIONS = [
    "offset / dev->buffer_size",
    "buffer = &dev->buffers[index];",
    "addr = dev->image + offset;",
    "goto exit_mmap_unlock;",
]


def count_diff_lines(old_text, new_text):
    old = old_text.splitlines()
    new = new_text.splitlines()
    matcher = difflib.SequenceMatcher(None, old, new)

    added = removed = 0
    hunks = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        if tag in ("insert", "replace"):
            added += j2 - j1
        if tag in ("delete", "replace"):
            removed += i2 - i1

        hunks.append({
            "operation": tag,
            "baseline_lines": [i1 + 1, i2],
            "repaired_lines": [j1 + 1, j2],
            "removed_lines": old[i1:i2],
            "added_lines": new[j1:j2],
        })

    return {
        "lines_added": added,
        "lines_removed": removed,
        "total_changed_lines": added + removed,
        "net_line_change": added - removed,
        "hunks": hunks,
    }


def analyze_transcript(transcript):
    builds = []
    edits = 0
    reads = 0

    for event in transcript:
        tool = event.get("tool", "")
        result = str(event.get("result", ""))

        if tool == "build_driver":
            status = re.search(r"BUILD STATUS:\s*(PASS|FAIL)", result)
            timing = re.search(r"BUILD TIME:\s*([\d.]+)\s*seconds", result)

            builds.append({
                "status": status.group(1) if status else "UNKNOWN",
                "time_seconds": (
                    float(timing.group(1)) if timing else None
                ),
            })

        elif tool == "replace_source_text":
            edits += 1

        elif tool == "read_file":
            reads += 1

    return {
        "builds": builds,
        "edits": edits,
        "reads": reads,
    }


def find_repair_block(source):
    default = re.search(r"\bdefault\s*:", source)

    if not default:
        return None

    section = source[default.end():]

    pattern = re.compile(
        r"if\s*\(\s*offset\s*>=\s*dev->image_size\s*\)"
        r"\s*\{.*?goto\s+exit_mmap_unlock\s*;.*?\}"
        r"\s*\{"
        r"\s*u32\s+index\s*=\s*offset\s*/\s*dev->buffer_size\s*;"
        r"\s*buffer\s*=\s*&dev->buffers\s*\[\s*index\s*\]\s*;"
        r"\s*addr\s*=\s*dev->image\s*\+\s*offset\s*;"
        r"\s*break\s*;"
        r"\s*\}",
        re.DOTALL,
    )

    match = pattern.search(section)
    return match.group(0) if match else None


def find_local_block(source):
    lines = source.splitlines()

    declaration_index = next(
        (
            i for i, line in enumerate(lines)
            if "u32 index = offset / dev->buffer_size;" in line
        ),
        None,
    )

    if declaration_index is None:
        return None

    opening_index = None

    for i in range(declaration_index - 1, -1, -1):
        if lines[i].strip() == "{":
            opening_index = i
            break

    closing_index = None

    for i in range(declaration_index + 1, len(lines)):
        if lines[i].strip() == "}":
            closing_index = i
            break

    if opening_index is None or closing_index is None:
        return None

    return {
        "opening_index": opening_index,
        "closing_index": closing_index,
        "lines": lines[opening_index:closing_index + 1],
    }


def check_presence(baseline, repaired):
    checks = {
        expr: {
            "in_baseline": expr in baseline,
            "in_repaired": expr in repaired,
        }
        for expr in EXPRESSIONS
    }

    passed = all(
        item["in_baseline"] and item["in_repaired"]
        for item in checks.values()
    )

    return {
        "status": "PASS" if passed else "REVIEW_REQUIRED",
        "checks": checks,
    }


def check_structure(source):
    block = find_repair_block(source)

    return {
        "status": "PASS" if block else "REVIEW_REQUIRED",
        "description": (
            "Expected bounds check and local block found."
            if block else "Expected structure not found."
        ),
    }


def check_operation_order(source):
    block = find_repair_block(source)

    if not block:
        return {"status": "NOT_CHECKED"}

    patterns = [
        r"u32\s+index\s*=",
        r"buffer\s*=",
        r"addr\s*=",
        r"break\s*;",
    ]

    positions = []

    for pattern in patterns:
        match = re.search(pattern, block)

        if not match:
            return {
                "status": "FAIL",
                "missing": pattern,
            }

        positions.append(match.start())

    return {
        "status": (
            "PASS" if positions == sorted(positions) else "FAIL"
        ),
        "positions": positions,
    }


def check_formatting(source):
    local = find_local_block(source)

    if local is None:
        return {
            "status": "NOT_CHECKED",
            "reason": "Local block could not be isolated.",
        }

    lines = local["lines"]
    opening_indent = re.match(r"^[ \t]*", lines[0]).group(0)
    expected_inner = opening_indent + "\t"

    inner_lines = lines[1:-1]

    inner_results = []

    for offset, line in enumerate(inner_lines, start=1):
        actual_indent = re.match(r"^[ \t]*", line).group(0)

        inner_results.append({
            "line": local["opening_index"] + offset + 1,
            "actual_indent": repr(actual_indent),
            "expected_indent": repr(expected_inner),
            "passed": actual_indent == expected_inner,
            "code": line.lstrip(),
        })

    closing_indent = re.match(r"^[ \t]*", lines[-1]).group(0)
    closing_ok = closing_indent == opening_indent

    closing_result = {
        "line": local["closing_index"] + 1,
        "actual_indent": repr(closing_indent),
        "expected_indent": repr(opening_indent),
        "passed": closing_ok,
    }

    indentation_errors = sum(
        not item["passed"] for item in inner_results
    )
    if not closing_ok:
        indentation_errors += 1

    return {
        "status": (
            "PASS" if indentation_errors == 0 else "REVIEW_REQUIRED"
        ),
        "indentation_errors": indentation_errors,
        "opening_indent": repr(opening_indent),
        "inner_lines": inner_results,
        "closing_brace": closing_result,
        "actual_block": "\n".join(lines),
    }


def run_checkpatch(root, patch):
    script = root / "kernels/linux-6.1/scripts/checkpatch.pl"

    if not script.exists():
        return {"status": "NOT_AVAILABLE"}

    command = [
        "perl",
        str(script),
        "--no-tree",
        "--strict",
        "--no-signoff",
        str(patch),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "status": "ERROR",
            "reason": str(exc),
        }

    output = (result.stdout + "\n" + result.stderr).strip()

    totals = re.search(
        r"total:\s*(\d+)\s+errors?,\s*"
        r"(\d+)\s+warnings?,\s*(\d+)\s+checks?",
        output,
    )

    if not totals:
        return {
            "status": "REVIEW_REQUIRED",
            "output": output,
        }

    errors, warnings, checks = map(int, totals.groups())

    metadata = int("Missing commit description" in output)
    effective_warnings = max(0, warnings - metadata)

    return {
        "status": (
            "PASS"
            if errors == 0 and effective_warnings == 0
            else "REVIEW_REQUIRED"
        ),
        "errors": errors,
        "raw_warnings": warnings,
        "metadata_warnings": metadata,
        "effective_warnings": effective_warnings,
        "checks": checks,
        "output": output,
    }


def main():
    if len(sys.argv) != 2:
        sys.exit(
            "Usage: python3 scripts/evaluate_repair.py <RUN_ID>"
        )

    root = Path(__file__).resolve().parent.parent
    run_id = sys.argv[1]
    archive = root / "results" / "repairs" / run_id

    required = [
        "baseline.c",
        "repaired.c",
        "transcript.json",
        "repair.patch",
    ]

    for name in required:
        if not (archive / name).is_file():
            sys.exit(f"Missing required file: {archive / name}")

    baseline = (archive / "baseline.c").read_text()
    repaired = (archive / "repaired.c").read_text()
    transcript = json.loads(
        (archive / "transcript.json").read_text()
    )

    diff = count_diff_lines(baseline, repaired)
    activity = analyze_transcript(transcript)

    presence = check_presence(baseline, repaired)
    structure = check_structure(repaired)
    order = check_operation_order(repaired)
    formatting = check_formatting(repaired)
    checkpatch = run_checkpatch(
        root,
        archive / "repair.patch",
    )

    builds = activity["builds"]

    report = {
        "run_id": run_id,
        "diff": diff,
        "agent_activity": {
            "source_edit_calls": activity["edits"],
            "read_file_calls": activity["reads"],
            "build_attempts": len(builds),
        },
        "builds": builds,
        "build_summary": {
            "passed": sum(
                b["status"] == "PASS" for b in builds
            ),
            "failed": sum(
                b["status"] == "FAIL" for b in builds
            ),
            "unknown": sum(
                b["status"] == "UNKNOWN" for b in builds
            ),
        },
        "code_checks": {
            "expression_presence": presence,
            "bounds_and_local_block": structure,
            "operation_order": order,
            "formatting": formatting,
        },
        "checkpatch": checkpatch,
        "overall": {
            "build_passed": any(
                b["status"] == "PASS" for b in builds
            ),
            "structure_check": structure["status"],
            "operation_order_check": order["status"],
            "formatting_check": formatting["status"],
            "runtime_tested": False,
            "semantic_equivalence_proven": False,
        },
    }

    output = archive / "evaluation_v4.json"
    output.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()
