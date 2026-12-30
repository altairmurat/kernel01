"""
build_confirmed_benchmark.py — Строит 100% подтверждённый компилятором бенчмарк forward-porting.

Что делает скрипт (БЕЗ GPU и БЕЗ LLM — чистая сборка `make`):
  1. (Опционально с --download) Скачивает по N равномерно распределённых версий каждого
     драйвера из dataset/drivers.db в --driver-pool (существующие папки не перекачиваются).
  2. Прогоняет чистую сборку `make` для каждой (версия драйвера × ядро Linux) в изолированной
     временной копии и сохраняет матрицу PASS/FAIL в dataset/preflight_matrix.json
     (с автосохранением и возобновлением при прерывании).
  3. Отбирает ТОЛЬКО 100% подтверждённые пары forward-porting:
       - версия v_old УСПЕШНО собралась (PASS, появился .ko) на старом ядре K_old,
       - та же самая v_old СЛОМАЛАСЬ (FAIL) на более новом ядре K_new > K_old.
  4. Если у того же драйвера есть более новая версия v_new, которая УСПЕШНО собирается на K_new,
     автоматически привязывает её как ground_truth_version (эталонный патч автора драйвера!).
  5. Сохраняет готовый бенчмарк в dataset/confirmed_benchmark.json и dataset/confirmed_benchmark.csv.

Примеры запуска на сервере:
  # 1) Только по уже скачанному driver_pool (быстро, ~5-10 мин):
  python3 dataset/build_confirmed_benchmark.py --driver-pool ./driver_pool --kernels-dir ./kernels

  # 2) Скачать по 4 версии на драйвер (от старой к новой) и построить расширенный бенчмарк с ground-truth:
  python3 dataset/build_confirmed_benchmark.py --download --versions-per-driver 4 --driver-pool ./driver_pool --kernels-dir ./kernels
"""

import os
import re
import csv
import sys
import json
import time
import signal
import shutil
import sqlite3
import tempfile
import argparse
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BASE_DIR))

import agent  # noqa: E402
import download_manager as dm  # noqa: E402

DB_PATH = BASE_DIR / "drivers.db"
DEFAULT_MATRIX = BASE_DIR / "preflight_matrix.json"
DEFAULT_BENCH_JSON = BASE_DIR / "confirmed_benchmark.json"
DEFAULT_BENCH_CSV = BASE_DIR / "confirmed_benchmark.csv"


def parse_kver(ver_str):
    """'6.12.0' или 'linux-6.12' -> (6, 12)."""
    m = re.search(r"(\d+)\.(\d+)", str(ver_str or ""))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def pick_spaced_versions(versions, count):
    """Выбирает count равномерно распределённых версий (от самой старой до самой новой)."""
    if len(versions) <= count:
        return list(versions)
    if count == 1:
        return [versions[-1]]
    picked = []
    used = set()
    for i in range(count):
        idx = round(i * (len(versions) - 1) / (count - 1))
        if idx not in used:
            used.add(idx)
            picked.append(versions[idx])
    return picked


def download_multi_versions(pool_dir, versions_per_driver, top_n=None):
    """Скачивает по несколько версий (от старых к новым) для каждого драйвера из drivers.db."""
    conn = sqlite3.connect(str(DB_PATH))
    query = "SELECT id, name, upstream_url FROM drivers ORDER BY id"
    if top_n:
        query += f" LIMIT {int(top_n)}"
    drivers = conn.execute(query).fetchall()

    print(f"=== [Этап 1] Скачивание до {versions_per_driver} версий на драйвер в {pool_dir} ===", flush=True)
    ok_count = 0
    for idx, (drv_id, name, repo_url) in enumerate(drivers, 1):
        if name in dm.HEAVY_SKIP_DEFAULT:
            continue
        vers = conn.execute(
            "SELECT version_tag, download_url_zip FROM driver_versions WHERE driver_id = ?",
            (drv_id,),
        ).fetchall()
        if not vers:
            continue
        # Сортируем от старой версии к новой
        vers.sort(key=lambda r: dm.version_key(r[0]))
        chosen = pick_spaced_versions(vers, versions_per_driver)
        print(f"[{idx:3d}/{len(drivers)}] {name}: {[v[0] for v in chosen]}", flush=True)
        for vtag, zip_url in chosen:
            if dm.download_version(name, repo_url, vtag, zip_url, str(pool_dir)):
                ok_count += 1

    conn.close()
    print(f"Готово! Успешно доступно версий в {pool_dir}: {ok_count}\n", flush=True)


def list_driver_version_dirs(pool_dir):
    """Возвращает список (driver_name, version_tag, path) для всех папок в pool_dir."""
    items = []
    for entry in sorted(Path(pool_dir).iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        subdirs = [d for d in sorted(entry.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        has_root_code = any((entry / f).is_file() for f in ("Makefile", "Kbuild", "dkms.conf"))
        if has_root_code or not subdirs:
            items.append((entry.name, "default", entry.resolve()))
        else:
            for sd in subdirs:
                items.append((entry.name, sd.name, sd.resolve()))
    return items


def run_make(module_dir, kernel_dir, timeout=60):
    """Запускает чистую Kbuild-сборку `make -C kernel_dir M=module_dir modules`."""
    jobs = max(1, min(os.cpu_count() or 4, 16))
    cmd = ["make", f"-j{jobs}", "-C", str(kernel_dir), f"M={module_dir}", "modules"]
    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=(os.name != "nt"),
        )
        output, _ = proc.communicate(timeout=timeout)
        rc = proc.returncode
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
        return {"success": False, "output": f"BUILD TIMEOUT ({timeout}s)", "built_modules": []}

    ko_files = [
        p.relative_to(module_dir).as_posix()
        for p in Path(module_dir).rglob("*.ko")
        if ".git" not in p.parts and p.stat().st_size > 0
    ]
    return {"success": (rc == 0 and len(ko_files) > 0), "output": output, "built_modules": ko_files}


def check_single_build(src_dir, kernel_dir):
    """Копирует драйвер во временную папку и проверяет, собирается ли он под kernel_dir."""
    t0 = time.time()
    tmp_root = Path(tempfile.mkdtemp(prefix="kpreflight_"))
    try:
        work_dir = tmp_root / "drv"
        shutil.copytree(src_dir, work_dir, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        module_dir = agent.find_module_dir(work_dir)
        if module_dir is None:
            return {
                "status": "skipped_no_kbuild",
                "compiles": False,
                "duration_sec": round(time.time() - t0, 2),
                "first_error": "No Kbuild module Makefile (obj-m) found",
                "built_modules": [],
            }

        res = run_make(module_dir, kernel_dir)
        first_err = ""
        if not res["success"]:
            for ln in res["output"].splitlines():
                if "error:" in ln.lower() or "fatal error:" in ln.lower() or "no such file" in ln.lower():
                    first_err = ln.strip()[:220]
                    break
            if not first_err:
                lines = [ln.strip() for ln in res["output"].splitlines() if ln.strip()]
                first_err = lines[-1][:220] if lines else "Build failed"

        return {
            "status": "pass" if res["success"] else "fail",
            "compiles": bool(res["success"]),
            "duration_sec": round(time.time() - t0, 2),
            "first_error": first_err,
            "built_modules": res["built_modules"],
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_preflight_sweep(pool_dir, kernels_dir, matrix_path, refresh=False):
    """Прогоняет `make` по всем (driver@version × kernel) и сохраняет кэш в preflight_matrix.json."""
    kernels = sorted(
        [k.resolve() for k in Path(kernels_dir).iterdir() if k.is_dir() and (k / "Makefile").is_file()],
        key=lambda k: parse_kver(agent.get_kernel_version(k)),
    )
    if not kernels:
        print(f"Ошибка: не найдено подготовленных ядер в {kernels_dir}")
        sys.exit(1)

    kernel_info = [(agent.get_kernel_version(k), k) for k in kernels]
    items = list_driver_version_dirs(pool_dir)

    matrix = {}
    if Path(matrix_path).is_file() and not refresh:
        matrix = json.loads(Path(matrix_path).read_text(encoding="utf-8"))

    print(f"=== [Этап 2] Preflight-сборка: {len(items)} версий драйверов × {len(kernel_info)} ядер ===", flush=True)
    print("Ядра:", ", ".join(kv for kv, _ in kernel_info), flush=True)

    for idx, (drv_name, vtag, src_dir) in enumerate(items, 1):
        key = f"{drv_name}@{vtag}"
        entry = matrix.setdefault(key, {
            "driver_name": drv_name,
            "version_tag": vtag,
            "source_dir": str(src_dir),
            "results": {},
        })
        entry["source_dir"] = str(src_dir)

        row_status = []
        changed = False
        for kver, kdir in kernel_info:
            if kver in entry["results"] and not refresh:
                st = entry["results"][kver]["status"]
            else:
                res = check_single_build(src_dir, kdir)
                res["kernel_dir"] = str(kdir)
                entry["results"][kver] = res
                st = res["status"]
                changed = True
                # Если в папке вообще нет Kbuild-модуля, нет смысла проверять остальные ядра
                if st == "skipped_no_kbuild":
                    for other_kv, other_kd in kernel_info:
                        if other_kv not in entry["results"]:
                            entry["results"][other_kv] = dict(res, kernel_dir=str(other_kd))
                    row_status.append(f"{kver}:SKIP")
                    break
            tag_short = "PASS" if st == "pass" else ("SKIP" if st == "skipped_no_kbuild" else "FAIL")
            row_status.append(f"{kver}:{tag_short}")

        if changed:
            Path(matrix_path).write_text(
                json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        print(f"  [{idx:3d}/{len(items)}] {key:<40} | " + "  ".join(row_status), flush=True)

    return matrix, kernel_info


def build_confirmed_pairs(matrix, kernel_info, out_json, out_csv):
    """Отбирает 100% подтверждённые пары forward-porting и привязывает ground-truth версии."""
    # Группируем версии по имени драйвера (от старой к новой)
    by_driver = {}
    for key, entry in matrix.items():
        by_driver.setdefault(entry["driver_name"], []).append(entry)
    for drv_name in by_driver:
        by_driver[drv_name].sort(key=lambda e: dm.version_key(e["version_tag"]))

    pairs = []
    for drv_name in sorted(by_driver):
        versions = by_driver[drv_name]
        for v_idx, entry in enumerate(versions):
            results = entry["results"]
            passing_kvers = sorted(
                [kv for kv, r in results.items() if r.get("compiles")],
                key=parse_kver,
            )
            if not passing_kvers:
                continue  # Эта версия вообще нигде не собирается — пропускаем!

            # Ищем все ядра K_new, которые СТРОГО НОВЕЕ хотя бы одного рабочего K_old, но дали FAIL
            for kver, _ in kernel_info:
                r = results.get(kver)
                if not r or r.get("status") != "fail":
                    continue
                older_ok = [ok for ok in passing_kvers if parse_kver(ok) < parse_kver(kver)]
                if not older_ok:
                    continue  # Это backward-porting — не берём!

                # Берём самое новое рабочее ядро перед поломкой (точная граница API-изменения)
                confirmed_k_old = older_ok[-1]

                # Ищем ground-truth: более новую версию ЭТОГО ЖЕ драйвера, которая собирается на kver
                gt_ver = ""
                gt_dir = ""
                for newer_entry in versions[v_idx + 1:]:
                    nr = newer_entry["results"].get(kver)
                    if nr and nr.get("compiles"):
                        gt_ver = newer_entry["version_tag"]
                        gt_dir = newer_entry["source_dir"]
                        break

                pairs.append({
                    "driver": f"{drv_name}@{entry['version_tag']}",
                    "driver_name": drv_name,
                    "version_tag": entry["version_tag"],
                    "source_dir": entry["source_dir"],
                    "confirmed_working_kernel": confirmed_k_old,
                    "target_broken_kernel": kver,
                    "target_kernel_dir": r["kernel_dir"],
                    "first_error": r.get("first_error", ""),
                    "ground_truth_version": gt_ver,
                    "ground_truth_dir": gt_dir,
                })

    payload = {
        "total_confirmed_pairs": len(pairs),
        "pairs_with_ground_truth": sum(1 for p in pairs if p["ground_truth_version"]),
        "unique_drivers": len({p["driver_name"] for p in pairs}),
        "pairs": pairs,
    }
    Path(out_json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_fields = [
        "driver", "driver_name", "version_tag",
        "confirmed_working_kernel", "target_broken_kernel",
        "ground_truth_version", "first_error", "source_dir", "target_kernel_dir", "ground_truth_dir",
    ]
    with Path(out_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(pairs)

    print("\n" + "=" * 95)
    print("ИТОГ 100% ПОДТВЕРЖДЁННОГО БЕНЧМАРКА FORWARD-PORTING:")
    print(f"  Уникальных драйверов           : {payload['unique_drivers']}")
    print(f"  100% подтверждённых пар        : {payload['total_confirmed_pairs']}")
    print(f"  Пар с эталонным патчем автора  : {payload['pairs_with_ground_truth']} (ground_truth_version)")
    print(f"  JSON для agent.py --benchmark  : {out_json}")
    print(f"  CSV таблица                    : {out_csv}")
    print("=" * 95)


def main():
    parser = argparse.ArgumentParser(description="Построение 100% подтверждённого бенчмарка forward-porting")
    parser.add_argument("--download", action="store_true", help="Сначала скачать по N версий каждого драйвера из drivers.db")
    parser.add_argument("--versions-per-driver", type=int, default=4, help="Сколько версий скачивать на драйвер (по умолчанию 4)")
    parser.add_argument("--top", type=int, default=None, help="Ограничить числом первых N драйверов из drivers.db (для теста)")
    parser.add_argument("--driver-pool", type=Path, default=PROJECT_ROOT / "driver_pool", help="Папка с драйверами")
    parser.add_argument("--kernels-dir", type=Path, default=PROJECT_ROOT / "kernels", help="Папка с подготовленными ядрами Linux")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX, help="Файл кэша preflight-сборок")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_BENCH_JSON, help="Куда сохранить confirmed_benchmark.json")
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_BENCH_CSV, help="Куда сохранить confirmed_benchmark.csv")
    parser.add_argument("--refresh", action="store_true", help="Пересобрать всё заново, игнорируя кэш preflight_matrix.json")
    args = parser.parse_args()

    if args.download:
        download_multi_versions(args.driver_pool, args.versions_per_driver, top_n=args.top)

    matrix, kernel_info = run_preflight_sweep(args.driver_pool, args.kernels_dir, args.matrix, refresh=args.refresh)
    build_confirmed_pairs(matrix, kernel_info, args.out_json, args.out_csv)


if __name__ == "__main__":
    main()
