"""
kernel_era.py — Определяет, под какие версии ядра Linux писались драйверы из датасета.

Как работает:
  1. Берёт список (драйвер, версия) из driver_pool/ или из результатов экспериментов (results/trials/).
  2. По drivers.db находит upstream_url и commit_hash для каждой версии.
  3. Получает дату коммита (из локального git, GitHub Atom feed или GitLab API) и сопоставляет
     с таблицей дат релиза mainline-ядер Linux -> estimated_kernel_by_date.
  4. Если доступна локальная папка --driver-pool (например, на сервере), дополнительно сканирует
     исходники (.c/.h) на макросы KERNEL_VERSION(x, y, z) и dkms.conf -> max_code_kernel.
  5. Сохраняет таблицу в dataset/driver_kernel_era.csv и (с флагом --analyze-trials)
     раскладывает результаты прошлых трайалов на Forward-porting vs Same-era vs Backward-porting.

Примеры запуска:
  python dataset/kernel_era.py --analyze-trials
  python dataset/kernel_era.py --driver-pool ./driver_pool --analyze-trials
"""

import os
import re
import csv
import json
import glob
import sqlite3
import argparse
import subprocess
import urllib.parse
import urllib.request
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DB_PATH = os.path.join(BASE_DIR, "drivers.db")
DEFAULT_CSV = os.path.join(BASE_DIR, "driver_kernel_era.csv")
TRIALS_DIR = os.path.join(PROJECT_ROOT, "results", "trials")

# Официальные даты релизов mainline-ядер Linux (kernel.org)
LINUX_RELEASES = [
    ("2.6",  "2003-12-17"),
    ("3.0",  "2011-07-22"),
    ("3.3",  "2012-03-18"),
    ("3.10", "2013-06-30"),
    ("3.16", "2014-08-03"),
    ("3.18", "2014-12-07"),
    ("4.0",  "2015-04-12"),
    ("4.4",  "2016-01-10"),
    ("4.9",  "2016-12-11"),
    ("4.14", "2017-11-12"),
    ("4.19", "2018-10-22"),
    ("5.0",  "2019-03-03"),
    ("5.4",  "2019-11-24"),
    ("5.8",  "2020-08-02"),
    ("5.10", "2020-12-13"),
    ("5.11", "2021-02-14"),
    ("5.12", "2021-04-25"),
    ("5.13", "2021-06-27"),
    ("5.14", "2021-08-29"),
    ("5.15", "2021-10-31"),
    ("5.16", "2022-01-09"),
    ("5.17", "2022-03-20"),
    ("5.18", "2022-05-22"),
    ("5.19", "2022-07-31"),
    ("6.0",  "2022-10-02"),
    ("6.1",  "2022-12-11"),
    ("6.2",  "2023-02-19"),
    ("6.3",  "2023-04-23"),
    ("6.4",  "2023-06-25"),
    ("6.5",  "2023-08-27"),
    ("6.6",  "2023-10-29"),
    ("6.7",  "2024-01-07"),
    ("6.8",  "2024-03-10"),
    ("6.9",  "2024-05-12"),
    ("6.10", "2024-07-14"),
    ("6.11", "2024-09-15"),
    ("6.12", "2024-11-17"),
    ("6.13", "2025-01-19"),
    ("6.14", "2025-03-24"),
    ("6.15", "2025-05-25"),
    ("6.16", "2025-07-27"),
    ("6.17", "2025-09-28"),
    ("6.18", "2025-11-30"),
    ("6.19", "2026-02-01"),
]


def parse_kver(ver_str):
    """Превращает '6.12.0' или '6.1' в кортеж (6, 12)."""
    if not ver_str:
        return None
    m = re.match(r"(\d+)\.(\d+)", str(ver_str).strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def date_to_kernel(date_str):
    """Возвращает самую свежую версию Linux, вышедшую до или в день commit_date."""
    if not date_str:
        return ""
    day = date_str[:10]
    best = "<3.10"
    for kver, rel_date in LINUX_RELEASES:
        if day >= rel_date:
            best = kver
        else:
            break
    return best


def fetch_url_text(url, timeout=12):
    headers = {"User-Agent": "kernel01-era-analyzer/1.0"}
    token = os.environ.get("GITHUB_TOKEN")
    if token and "github.com" in url:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_commit_date(upstream_url, commit_hash, version_tag="", local_dir=None):
    """Пытается получить дату коммита (YYYY-MM-DD): сначала из локального git, потом с GitHub/GitLab."""
    # 1. Локальный git (если папка драйвера есть и содержит .git)
    if local_dir and os.path.isdir(os.path.join(local_dir, ".git")):
        try:
            out = subprocess.check_output(
                ["git", "-C", local_dir, "log", "-1", "--format=%cI"],
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).decode("utf-8", errors="replace").strip()
            if out and len(out) >= 10:
                return out[:10], "local_git"
        except Exception:
            pass

    parsed = urllib.parse.urlparse(upstream_url.rstrip("/"))
    host = parsed.netloc.lower()
    path = parsed.path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]

    ref = commit_hash or version_tag
    if not ref:
        return "", "none"

    # 2. GitHub: публичный Atom feed не упирается в лимит 60 req/hr REST API
    if "github.com" in host:
        parts = path.split("/")
        if len(parts) >= 2:
            owner, repo = parts[0], parts[1]
            atom_url = f"https://github.com/{owner}/{repo}/commits/{urllib.parse.quote(ref)}.atom"
            try:
                xml = fetch_url_text(atom_url)
                m = re.search(r"<entry>.*?<updated>(\d{4}-\d{2}-\d{2})", xml, re.S)
                if not m:
                    m = re.search(r"<updated>(\d{4}-\d{2}-\d{2})", xml)
                if m:
                    return m.group(1), "github_atom"
            except Exception:
                pass
            # Запасной вариант: GitHub REST API (если есть токен или для редких тегов)
            api_url = f"https://api.github.com/repos/{owner}/{repo}/commits/{urllib.parse.quote(ref)}"
            try:
                data = json.loads(fetch_url_text(api_url))
                dt = data.get("commit", {}).get("committer", {}).get("date") or ""
                if len(dt) >= 10:
                    return dt[:10], "github_api"
            except Exception:
                pass

    # 3. GitLab REST API
    if "gitlab.com" in host:
        proj = urllib.parse.quote(path, safe="")
        api_url = f"https://gitlab.com/api/v4/projects/{proj}/repository/commits/{urllib.parse.quote(ref)}"
        try:
            data = json.loads(fetch_url_text(api_url))
            dt = data.get("committed_date") or data.get("created_at") or ""
            if len(dt) >= 10:
                return dt[:10], "gitlab_api"
        except Exception:
            pass

    return "", "failed"


def scan_driver_source(driver_dir):
    """Ищет максимальную KERNEL_VERSION(x,y,z) в .c/.h и BUILD_EXCLUSIVE_KERNEL в dkms.conf."""
    if not driver_dir or not os.path.isdir(driver_dir):
        return "", ""

    max_ver = None
    dkms_rule = ""
    kv_re = re.compile(r"KERNEL_VERSION\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")

    for root, dirs, files in os.walk(driver_dir):
        dirs[:] = [d for d in dirs if d != ".git"]
        for fname in files:
            fpath = os.path.join(root, fname)
            if fname == "dkms.conf":
                try:
                    txt = open(fpath, "r", encoding="utf-8", errors="ignore").read()
                    m = re.search(r'BUILD_EXCLUSIVE_KERNEL\s*=\s*"?([^"\n]+)"?', txt)
                    if m:
                        dkms_rule = m.group(1).strip()
                except Exception:
                    pass
            elif fname.endswith((".c", ".h")):
                try:
                    txt = open(fpath, "r", encoding="utf-8", errors="ignore").read()
                except Exception:
                    continue
                for maj_s, min_s, _ in kv_re.findall(txt):
                    maj, minor = int(maj_s), int(min_s)
                    # Отбрасываем тестовые заглушки вроде KERNEL_VERSION(99, 0, 0)
                    if 2 <= maj <= 7 and 0 <= minor <= 40:
                        if max_ver is None or (maj, minor) > max_ver:
                            max_ver = (maj, minor)

    max_ver_str = f"{max_ver[0]}.{max_ver[1]}" if max_ver else ""
    return max_ver_str, dkms_rule


def collect_target_drivers(driver_pool_dir=None):
    """Собирает список драйверов: из driver_pool/ (если есть), иначе из последнего trial_summary.json."""
    items = []  # список словарей: {driver_label, db_name, version_tag, local_dir}

    if driver_pool_dir and os.path.isdir(driver_pool_dir):
        for entry in sorted(os.listdir(driver_pool_dir)):
            full = os.path.join(driver_pool_dir, entry)
            if not os.path.isdir(full):
                continue
            # Если внутри папки лежат подпапки версий (обычный формат download_manager.py)
            subdirs = [
                d for d in sorted(os.listdir(full))
                if os.path.isdir(os.path.join(full, d)) and not d.startswith(".")
            ]
            # Проверяем, не лежит ли Makefile/Kbuild прямо в корне (как у ajantv2 / rtw88)
            has_root_code = any(
                os.path.isfile(os.path.join(full, f))
                for f in ("Makefile", "Kbuild", "dkms.conf")
            )
            if has_root_code or not subdirs:
                items.append({
                    "driver_label": f"driver_pool@{entry}",
                    "db_name": entry,
                    "version_tag": "",
                    "local_dir": full,
                })
            else:
                for ver in subdirs:
                    items.append({
                        "driver_label": f"{entry}@{ver}",
                        "db_name": entry,
                        "version_tag": ver,
                        "local_dir": os.path.join(full, ver),
                    })
        return items

    # Иначе берём точный список драйверов из последнего эксперимента в results/trials/
    trial_files = sorted(glob.glob(os.path.join(TRIALS_DIR, "trial_*", "trial_summary.json")))
    if not trial_files:
        return items

    data = json.load(open(trial_files[-1], "r", encoding="utf-8"))
    seen = set()
    for r in data.get("runs", []):
        label = r["driver"]
        if label in seen:
            continue
        seen.add(label)
        if "@" in label:
            left, right = label.split("@", 1)
            if left == "driver_pool":
                db_name, ver = right, ""
            else:
                db_name, ver = left, right
        else:
            db_name, ver = label, ""
        items.append({
            "driver_label": label,
            "db_name": db_name,
            "version_tag": ver,
            "local_dir": None,
        })
    return items


def lookup_in_db(conn, db_name, version_tag):
    """Находит upstream_url и commit_hash в dataset/drivers.db."""
    drv = conn.execute(
        "SELECT id, upstream_url, latest_version FROM drivers WHERE name = ?",
        (db_name,),
    ).fetchone()
    if not drv:
        return "", "", ""

    drv_id, upstream_url, latest_ver = drv
    target_tag = version_tag or latest_ver or ""

    # 1. Точное совпадение тега
    row = conn.execute(
        "SELECT version_tag, commit_hash FROM driver_versions WHERE driver_id = ? AND version_tag = ?",
        (drv_id, target_tag),
    ).fetchone()
    if row:
        return upstream_url, row[0], row[1] or ""

    # 2. Совпадение после нормализации спецсимволов (как делает download_manager.py)
    all_vers = conn.execute(
        "SELECT version_tag, commit_hash FROM driver_versions WHERE driver_id = ?",
        (drv_id,),
    ).fetchall()
    for vtag, chash in all_vers:
        clean = re.sub(r"[^A-Za-z0-9._+-]+", "_", vtag)
        if clean == target_tag:
            return upstream_url, vtag, chash or ""

    return upstream_url, target_tag, ""


def classify_direction(driver_kver_str, target_kver_str):
    """Сравнивает предполагаемое ядро драйвера и целевое ядро эксперимента."""
    dk = parse_kver(driver_kver_str)
    tk = parse_kver(target_kver_str)
    if not dk or not tk:
        return "unknown"
    if tk > dk:
        return "forward"
    if tk == dk:
        return "same_era"
    return "backward"


def build_era_table(driver_pool_dir, csv_path, refresh=False):
    """Собирает/обновляет dataset/driver_kernel_era.csv."""
    cached = {}
    if os.path.exists(csv_path) and not refresh:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                cached[row["driver_label"]] = row

    items = collect_target_drivers(driver_pool_dir)
    if not items:
        print("Не найдено драйверов ни в driver_pool, ни в results/trials.")
        return {}

    conn = sqlite3.connect(DB_PATH)
    rows = []
    print(f"Проверяем {len(items)} драйверов...", flush=True)

    for idx, item in enumerate(items, 1):
        label = item["driver_label"]
        prev = cached.get(label, {})

        upstream_url, matched_tag, commit_hash = lookup_in_db(
            conn, item["db_name"], item["version_tag"]
        )

        # Берём дату из кэша, если уже находили ранее и не включён --refresh
        commit_date = prev.get("commit_date", "")
        date_source = prev.get("date_source", "")
        if not commit_date:
            commit_date, date_source = fetch_commit_date(
                upstream_url, commit_hash, matched_tag, item["local_dir"]
            )
            print(f"  [{idx:2d}/{len(items)}] {label:<38} -> {commit_date or 'UNKNOWN':<10} ({date_source})", flush=True)

        # Сканируем исходники, если папка драйвера есть локально
        max_code_kernel = prev.get("max_code_kernel", "")
        dkms_rule = prev.get("dkms_exclusive_kernel", "")
        if item["local_dir"] and os.path.isdir(item["local_dir"]):
            max_code_kernel, dkms_rule = scan_driver_source(item["local_dir"])

        est_by_date = date_to_kernel(commit_date)
        # Итоговая оценка ядра: берём максимум из (ядро по дате коммита, KERNEL_VERSION в коде)
        est_final = est_by_date
        if parse_kver(max_code_kernel) and (
            not parse_kver(est_final) or parse_kver(max_code_kernel) > parse_kver(est_final)
        ):
            est_final = max_code_kernel

        rows.append({
            "driver_label": label,
            "db_name": item["db_name"],
            "version_tag": matched_tag,
            "commit_hash": commit_hash[:12],
            "commit_date": commit_date,
            "date_source": date_source,
            "est_kernel_by_date": est_by_date,
            "max_code_kernel": max_code_kernel,
            "dkms_exclusive_kernel": dkms_rule,
            "estimated_target_kernel": est_final,
            "upstream_url": upstream_url,
        })

    conn.close()

    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nСохранено {len(rows)} записей в: {csv_path}")
    return {r["driver_label"]: r for r in rows}


def analyze_trials(era_map):
    """Раскладывает все сохранённые эксперименты на Forward / Same-era / Backward."""
    trial_files = sorted(glob.glob(os.path.join(TRIALS_DIR, "trial_*", "trial_summary.json")))
    if not trial_files:
        print("Нет сохранённых трайалов в results/trials/.")
        return

    # 1. Сначала покажем распределение драйверов по эпохам ядер
    era_buckets = {"<=5.15": 0, "6.0-6.1": 0, "6.2-6.6": 0, "6.7-6.12": 0, ">6.12": 0, "unknown": 0}
    for r in era_map.values():
        kv = parse_kver(r["estimated_target_kernel"])
        if not kv:
            era_buckets["unknown"] += 1
        elif kv <= (5, 15):
            era_buckets["<=5.15"] += 1
        elif kv <= (6, 1):
            era_buckets["6.0-6.1"] += 1
        elif kv <= (6, 6):
            era_buckets["6.2-6.6"] += 1
        elif kv <= (6, 12):
            era_buckets["6.7-6.12"] += 1
        else:
            era_buckets[">6.12"] += 1

    print("\n" + "=" * 95)
    print("РАСПРЕДЕЛЕНИЕ ДРАЙВЕРОВ ПО ПРЕДПОЛАГАЕМОМУ ЯДРУ (ПО ДАТЕ КОММИТА / КОДУ):")
    print("  " + " | ".join(f"{k}: {v}" for k, v in era_buckets.items()))
    print("=" * 95)

    # 2. Таблица по всем трайалам на полном пуле (>=100 пар)
    print("\nРАЗБИВКА ЭКСПЕРИМЕНТОВ: FORWARD-PORTING (старый драйвер -> новое ядро) vs BACKWARD (новый -> старое)")
    header = (
        f"{'Trial':<38} | {'All Broken':<13} | {'Forward-port':<15} | "
        f"{'Same-era':<11} | {'Backward':<13} | {'Strict Emp.Fwd*':<15}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for tf in trial_files:
        data = json.load(open(tf, "r", encoding="utf-8"))
        metrics = data.get("metrics", {})
        if metrics.get("total_pairs", 0) < 50:
            continue

        runs = data.get("runs", [])
        # Узнаём, на каких ядрах каждый драйвер УЖЕ собирался без агента (baseline OK)
        passing_kernels_by_drv = {}
        for r in runs:
            if r["status"] == "already_passes":
                kv = parse_kver(r["kernel"])
                if kv:
                    passing_kernels_by_drv.setdefault(r["driver"], []).append(kv)

        stats = {
            "all": [0, 0],
            "forward": [0, 0],
            "same_era": [0, 0],
            "backward": [0, 0],
            "unknown": [0, 0],
            "emp_fwd": [0, 0],  # Драйвер УЖЕ собрался на более старом ядре, но сломался на более новом!
        }

        for r in runs:
            if r["status"] in ("already_passes", "skipped_no_kbuild"):
                continue
            repaired = 1 if r["status"] == "repaired" else 0
            stats["all"][0] += 1
            stats["all"][1] += repaired

            era = era_map.get(r["driver"], {})
            direction = classify_direction(era.get("estimated_target_kernel", ""), r["kernel"])
            stats[direction][0] += 1
            stats[direction][1] += repaired

            # Эмпирический forward-porting: собрался на более старом ядре из нашего набора (6.1/6.6),
            # но сломался на более новом (6.6/6.12)
            tk = parse_kver(r["kernel"])
            older_ok = any(pk < tk for pk in passing_kernels_by_drv.get(r["driver"], []))
            if older_ok:
                stats["emp_fwd"][0] += 1
                stats["emp_fwd"][1] += repaired

        def fmt(pair):
            tot, rep = pair
            if tot == 0:
                return "-"
            return f"{rep}/{tot} ({rep / tot * 100:.1f}%)"

        short_name = metrics.get("trial_id", os.path.basename(os.path.dirname(tf)))[:38]
        print(
            f"{short_name:<38} | {fmt(stats['all']):<13} | {fmt(stats['forward']):<15} | "
            f"{fmt(stats['same_era']):<11} | {fmt(stats['backward']):<13} | {fmt(stats['emp_fwd']):<15}"
        )

    print("-" * len(header))
    print("* Strict Emp.Fwd = пары, где драйвер УЖЕ собирался без правок на более старом ядре (6.1 или 6.6),")
    print("  но сломался при переходе на более новое ядро (6.6 или 6.12) — 100% чистый API-дрейф ядра!")


def main():
    parser = argparse.ArgumentParser(description="Определение целевого ядра Linux для драйверов датасета.")
    parser.add_argument("--driver-pool", default=None, help="Папка с исходниками драйверов (опционально, для сканирования KERNEL_VERSION)")
    parser.add_argument("--output", default=DEFAULT_CSV, help="Куда сохранить CSV (по умолчанию dataset/driver_kernel_era.csv)")
    parser.add_argument("--refresh", action="store_true", help="Перезапросить даты коммитов заново (игнорируя кэш CSV)")
    parser.add_argument("--analyze-trials", action="store_true", help="Показать разбивку прошлых трайалов на Forward vs Backward")
    args = parser.parse_args()

    era_map = build_era_table(args.driver_pool, args.output, refresh=args.refresh)
    if args.analyze_trials and era_map:
        analyze_trials(era_map)


if __name__ == "__main__":
    main()
