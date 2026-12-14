#!/usr/bin/env python3
"""
================================================================================
МЕНЕДЖЕР ЗАГРУЗКИ ДРАЙВЕРОВ ИЗ БАЗЫ AUR DKMS (dataset/download_manager.py)
================================================================================

ЧТО ДЕЛАЕТ ЭТОТ СКРИПТ:
Работает с готовой базой `dataset/drivers.db` (100 реальных out-of-tree драйверов
Linux и 5113 их исторических версий из Arch Linux AUR DKMS):
1. Показывает список всех драйверов и подсистем (`--list`) или все версии
   конкретного драйвера (`--list-versions v4l2loopback`).
2. Умно сортирует версии по семантическим правилам (`v0.15.4` > `v0.12.7` > `v0.9.1`).
3. Поддерживает 3 стратегии выбора версий (`--strategy`):
   - `latest` : самые свежие релизы драйвера;
   - `older`  : более старые исторические релизы (~середина истории версий),
                которые чаще ломаются на новых ядрах Linux 6.6 / 6.12 — идеально
                для проверки того, как LLM-агент чинит сломанные драйверы!
   - `spread` : равномерный срез истории (старая + средняя + свежая версии).
4. Скачивает выбранные драйверы в папку `./drivers/<имя>/<версия>/`
   (сначала быстрым `git clone --depth 1`, а при неудаче — архивом `.tar.gz`/`.zip`
   с автоматической распаковкой без лишней вложенной папки).

ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ:
  # Посмотреть все 100 драйверов в базе:
  python3 dataset/download_manager.py --list

  # Посмотреть версии конкретного драйвера:
  python3 dataset/download_manager.py --list-versions v4l2loopback

  # Скачать топ-20 популярных драйверов (по 1 исторической версии для теста ремонта):
  python3 dataset/download_manager.py --top 20 --versions 1 --strategy older

  # Скачать все 100 драйверов (по 1 последней версии) в ./drivers:
  python3 dataset/download_manager.py --download-all --versions 1
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DATASET_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DATASET_DIR.parent
DEFAULT_DB_PATH = DATASET_DIR / "drivers.db"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "drivers"


# ==============================================================================
# СЕМАНТИЧЕСКАЯ СОРТИРОВКА И ВЫБОР ВЕРСИЙ
# ==============================================================================

def version_sort_key(tag: str) -> Tuple[int, List[Tuple[int, Any]]]:
    """
    Естественная (семантическая) сортировка тегов версий:
    - Релизные теги (`v0.15.4`, `1.2.3`) идут выше тестовых веток (`deprecated-...`).
    - Стабильные теги идут выше `rc` / `beta` / `alpha`.
    - Числа внутри версии сравниваются как числа (`15 > 9`, поэтому `v0.15.4 > v0.9.1`).
    """
    clean = tag.strip()
    looks_like_release = 1 if re.match(r"^[vV]?\d+(?:[._-]\d+)*", clean) else 0
    is_stable = 0 if re.search(r"(rc|alpha|beta|pre|dev|deprecated)", clean, re.IGNORECASE) else 1

    parts: List[Tuple[int, Any]] = []
    for token in re.split(r"(\d+)", clean.lstrip("vV")):
        if not token:
            continue
        if token.isdigit():
            parts.append((1, int(token)))
        else:
            parts.append((0, token.lower()))
    return (looks_like_release * 2 + is_stable, parts)


def sort_version_rows(rows: Sequence[Tuple[str, str, str, str]]) -> List[Tuple[str, str, str, str]]:
    """
    Сортирует строки `(version_tag, commit_hash, download_url_tar, download_url_zip)`
    от самых старых к самым новым.
    """
    return sorted(rows, key=lambda r: version_sort_key(r[0]))


def select_versions_by_strategy(
    sorted_asc_rows: Sequence[Tuple[str, str, str, str]],
    count: int = 1,
    strategy: str = "latest",
) -> List[Tuple[str, str, str, str]]:
    """
    Выбирает `count` версий из отсортированного по возрастанию списка версий:
    - `latest` : самые новые версии (с конца списка).
    - `older`  : версии из середины истории (~50% назад от самой свежей), чтобы
                 повысить шанс реальных поломок API на новых ядрах Linux.
    - `spread` : равномерно распределённые версии от более старых к самой новой.
    """
    total = len(sorted_asc_rows)
    if total == 0:
        return []
    count = max(1, min(count, total))

    if strategy == "latest" or total == 1:
        return list(reversed(sorted_asc_rows[-count:]))

    if strategy == "older":
        # Смещаемся примерно в середину истории релизов (но избегаем совсем древних v0.0)
        pivot = max(0, (total // 2) - (count // 2))
        end_idx = min(total, pivot + count)
        start_idx = max(0, end_idx - count)
        return list(reversed(sorted_asc_rows[start_idx:end_idx]))

    if strategy == "spread":
        if count == 1:
            return [sorted_asc_rows[-1]]
        # Берём срез от ~25% истории до последней версии (100%)
        low = total // 4 if total >= 4 else 0
        span = (total - 1) - low
        indices = sorted({low + round(i * span / (count - 1)) for i in range(count)}, reverse=True)
        return [sorted_asc_rows[idx] for idx in indices]

    raise ValueError(f"Неизвестная стратегия выбора версий: {strategy}")


# ==============================================================================
# РАБОТА С БАЗОЙ SQLITE (dataset/drivers.db)
# ==============================================================================

def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(
            f"База драйверов не найдена: {db_path}. Сначала запустите dataset/build_dataset.py."
        )
    return sqlite3.connect(str(db_path))


def recompute_database_latest_versions(db_path: Path = DEFAULT_DB_PATH) -> None:
    """
    Обновляет поле `latest_version` в `drivers.db`, `drivers_dataset.json` и
    `drivers_summary.csv` по семантической сортировке (исправляет алфавитный порядок git).
    """
    conn = get_connection(db_path)
    cur = conn.cursor()
    drivers = cur.execute(
        "SELECT id, name, aur_package, subsystem, description, upstream_url, popularity_votes FROM drivers ORDER BY id"
    ).fetchall()

    dataset_json: List[Dict[str, Any]] = []
    csv_rows: List[List[Any]] = []

    for idx, (drv_id, name, pkg, subsys, desc, url, votes) in enumerate(drivers, start=1):
        ver_rows = cur.execute(
            "SELECT version_tag, commit_hash, download_url_tar, download_url_zip FROM driver_versions WHERE driver_id = ?",
            (drv_id,),
        ).fetchall()
        sorted_vers = sort_version_rows(ver_rows)
        latest_tag = sorted_vers[-1][0] if sorted_vers else ""
        cur.execute(
            "UPDATE drivers SET latest_version = ?, total_versions = ? WHERE id = ?",
            (latest_tag, len(sorted_vers), drv_id),
        )

        dataset_json.append({
            "name": name,
            "aur_package": pkg,
            "subsystem": subsys,
            "description": desc,
            "upstream_url": url,
            "popularity_votes": votes,
            "total_versions": len(sorted_vers),
            "latest_version": latest_tag,
            "versions": [
                {
                    "version_tag": v[0],
                    "commit_hash": v[1],
                    "archive_tar": v[2],
                    "archive_zip": v[3],
                }
                for v in sorted_vers
            ],
        })

        recent_tags = [v[0] for v in sorted_vers[-5:]]
        sample_str = ", ".join(reversed(recent_tags))
        if len(sorted_vers) > 5:
            sample_str += f" ... (+{len(sorted_vers) - 5} more)"
        csv_rows.append([idx, name, subsys, pkg, votes, len(sorted_vers), latest_tag, sample_str, url])

    conn.commit()
    conn.close()

    db_path.with_name("drivers_dataset.json").write_text(
        json.dumps(dataset_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with db_path.with_name("drivers_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "ID", "Driver Name", "Subsystem", "AUR Package",
            "Popularity Votes", "Total Versions", "Latest Version", "Sample Versions", "Upstream URL",
        ])
        writer.writerows(csv_rows)

    print(f"[+] Семантические latest_version обновлены для {len(drivers)} драйверов в {db_path.parent}")


def list_drivers(db_path: Path = DEFAULT_DB_PATH, subsystem: Optional[str] = None) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()
    rows = cur.execute(
        "SELECT id, name, subsystem, total_versions, latest_version, upstream_url FROM drivers ORDER BY id"
    ).fetchall()
    conn.close()

    if subsystem:
        q = subsystem.lower()
        rows = [r for r in rows if q in (r[2] or "").lower()]

    print(f"\n{'ID':<4} {'Driver Name':<28} {'Subsystem':<28} {'Vers':<6} {'Latest':<18} {'Upstream URL'}")
    print("-" * 120)
    for r in rows:
        print(f"{r[0]:<4} {r[1]:<28} {(r[2] or ''):<28} {r[3]:<6} {(r[4] or '')[:17]:<18} {r[5]}")
    print(f"\nВсего найдено драйверов: {len(rows)}")


def list_versions(driver_name: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()
    drv = cur.execute("SELECT id, name, upstream_url FROM drivers WHERE name = ?", (driver_name,)).fetchone()
    if not drv:
        drv = cur.execute(
            "SELECT id, name, upstream_url FROM drivers WHERE name LIKE ?", (f"%{driver_name}%",)
        ).fetchone()
    if not drv:
        conn.close()
        print(f"[ОШИБКА] Драйвер '{driver_name}' не найден в базе.")
        return

    rows = cur.execute(
        "SELECT version_tag, commit_hash, download_url_tar, download_url_zip FROM driver_versions WHERE driver_id = ?",
        (drv[0],),
    ).fetchall()
    conn.close()

    sorted_rows = list(reversed(sort_version_rows(rows)))
    print(f"\nДрайвер: {drv[1]} ({drv[2]}) — зарегистрировано версий: {len(sorted_rows)} (от новых к старым):")
    for v_tag, commit, _tar, zip_url in sorted_rows:
        print(f"  - {v_tag:<24} | commit: {(commit or '')[:10]} | {zip_url}")


# ==============================================================================
# ЗАГРУЗКА И РАСПАКОВКА ИСХОДНИКОВ ДРАЙВЕРА
# ==============================================================================

def _unwrap_single_root_directory(extract_dir: Path, dest_path: Path) -> None:
    """
    Архивы GitHub/GitLab содержат одну вложенную папку `repo-tag/...`.
    Эта функция аккуратно переносит содержимое этой папки прямо в `dest_path`.
    """
    entries = [p for p in extract_dir.iterdir()]
    source_root = entries[0] if (len(entries) == 1 and entries[0].is_dir()) else extract_dir
    if dest_path.exists():
        shutil.rmtree(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source_root), str(dest_path))


def sanitize_version_dirname(version_tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", version_tag.strip()).strip("_") or "default"


def download_single_version(
    driver_name: str,
    repo_url: str,
    version_tag: str,
    tar_url: Optional[str],
    zip_url: Optional[str],
    output_root: Path,
) -> Optional[Path]:
    """
    Скачивает одну конкретную версию драйвера в `<output_root>/<driver_name>/<version>/`.
    Возвращает путь к папке скачанного драйвера (или None при ошибке).
    """
    ver_clean = sanitize_version_dirname(version_tag)
    dest_path = output_root / driver_name / ver_clean

    if dest_path.is_dir() and any(dest_path.iterdir()):
        print(f"  [Кэш] {driver_name}@{version_tag} уже скачан: {dest_path}")
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [Загрузка] {driver_name} @ {version_tag} ...")

    # Способ 1: быстрый поверхностный git clone --depth 1
    clone_url = repo_url.rstrip("/") + ".git"
    try:
        res = subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", version_tag, clone_url, str(dest_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=90,
        )
        if res.returncode == 0 and dest_path.is_dir() and any(dest_path.iterdir()):
            print(f"  [OK: git clone] {driver_name}@{version_tag} -> {dest_path}")
            return dest_path
    except (OSError, subprocess.TimeoutExpired):
        pass

    if dest_path.exists():
        shutil.rmtree(dest_path, ignore_errors=True)

    # Способ 2: скачивание .tar.gz или .zip архива релиза по HTTP
    for archive_url, kind in ((tar_url, "tar"), (zip_url, "zip")):
        if not archive_url:
            continue
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                archive_file = tmp_dir / f"archive.{kind}"
                req = urllib.request.Request(archive_url, headers={"User-Agent": "Linux-Kernel-Research/2.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, archive_file.open("wb") as out_f:
                    shutil.copyfileobj(resp, out_f)

                extract_dir = tmp_dir / "extracted"
                extract_dir.mkdir()
                if kind == "tar":
                    with tarfile.open(archive_file, "r:*") as tf:
                        tf.extractall(extract_dir)
                else:
                    with zipfile.ZipFile(archive_file, "r") as zf:
                        zf.extractall(extract_dir)

                _unwrap_single_root_directory(extract_dir, dest_path)
                print(f"  [OK: {kind} archive] {driver_name}@{version_tag} -> {dest_path}")
                return dest_path
        except Exception as exc:
            if dest_path.exists():
                shutil.rmtree(dest_path, ignore_errors=True)
            last_err = exc
            continue

    print(f"  [ОШИБКА] Не удалось скачать {driver_name}@{version_tag}: {locals().get('last_err', 'unknown')}")
    return None


def ensure_drivers_downloaded(
    db_path: Path = DEFAULT_DB_PATH,
    output_root: Path = DEFAULT_OUTPUT_DIR,
    driver_names: Optional[Sequence[str]] = None,
    specific_version: Optional[str] = None,
    subsystem: Optional[str] = None,
    top_n: Optional[int] = None,
    versions_per_driver: int = 1,
    strategy: str = "latest",
    exclude_drivers: Optional[Sequence[str]] = None,
) -> List[Path]:
    """
    Высокоуровневая функция для `download_manager.py` и `agent.py --from-db`:
    выбирает драйверы из `drivers.db` по фильтрам, скачивает нужные версии
    в `output_root` и возвращает список путей ко всем готовым папкам драйверов.
    """
    conn = get_connection(db_path)
    cur = conn.cursor()

    all_drivers = cur.execute(
        "SELECT id, name, subsystem, upstream_url, popularity_votes FROM drivers ORDER BY popularity_votes DESC, id ASC"
    ).fetchall()

    excluded = {name.lower() for name in (exclude_drivers or [])}
    selected_drivers = []

    if driver_names:
        wanted = [n.strip() for n in driver_names if n.strip()]
        for w in wanted:
            exact = [d for d in all_drivers if d[1].lower() == w.lower()]
            if exact:
                selected_drivers.extend(exact)
            else:
                partial = [d for d in all_drivers if w.lower() in d[1].lower()]
                if partial:
                    selected_drivers.append(partial[0])
                else:
                    print(f"[ПРЕДУПРЕЖДЕНИЕ] Драйвер '{w}' не найден в {db_path.name}")
    else:
        for d in all_drivers:
            if d[1].lower() in excluded:
                continue
            if subsystem and subsystem.lower() not in (d[2] or "").lower():
                continue
            selected_drivers.append(d)

    # Убираем дубликаты с сохранением порядка
    deduped = []
    seen_ids = set()
    for d in selected_drivers:
        if d[0] not in seen_ids and d[1].lower() not in excluded:
            seen_ids.add(d[0])
            deduped.append(d)

    if top_n is not None and top_n > 0:
        deduped = deduped[:top_n]

    downloaded_paths: List[Path] = []
    print(
        f"\n[*] Подготовка драйверов из базы ({len(deduped)} шт., "
        f"версий на драйвер: {versions_per_driver}, стратегия: {strategy}) -> {output_root}"
    )

    for drv_id, d_name, _subsys, upstream_url, _votes in deduped:
        rows = cur.execute(
            "SELECT version_tag, commit_hash, download_url_tar, download_url_zip FROM driver_versions WHERE driver_id = ?",
            (drv_id,),
        ).fetchall()
        sorted_asc = sort_version_rows(rows)

        if specific_version:
            chosen = [r for r in sorted_asc if r[0] == specific_version]
            if not chosen:
                print(f"  [ПРОПУСК] У драйвера {d_name} нет версии '{specific_version}'")
                continue
        else:
            chosen = select_versions_by_strategy(sorted_asc, count=versions_per_driver, strategy=strategy)

        for v_tag, _commit, tar_url, zip_url in chosen:
            path = download_single_version(
                driver_name=d_name,
                repo_url=upstream_url,
                version_tag=v_tag,
                tar_url=tar_url,
                zip_url=zip_url,
                output_root=output_root,
            )
            if path is not None:
                downloaded_paths.append(path)

    conn.close()
    print(f"[+] Готово папок с исходниками драйверов: {len(downloaded_paths)}")
    return downloaded_paths


# ==============================================================================
# CLI ИНТЕРФЕЙС
# ==============================================================================

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Менеджер загрузки out-of-tree драйверов Linux из базы AUR DKMS")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Путь к базе drivers.db")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help=f"Куда скачивать (по умолчанию: {DEFAULT_OUTPUT_DIR})")

    parser.add_argument("--list", action="store_true", help="Показать список всех драйверов в базе")
    parser.add_argument("--list-versions", type=str, help="Показать все версии конкретного драйвера")
    parser.add_argument("--recompute-latest", action="store_true", help="Пересчитать семантический latest_version в базе/JSON/CSV")

    parser.add_argument("--driver", type=str, nargs="+", help="Имя одного или нескольких драйверов для скачивания")
    parser.add_argument("--version", type=str, help="Конкретный тег версии (например, v0.12.7)")
    parser.add_argument("--versions", type=int, default=1, help="Сколько версий скачивать на каждый драйвер (по умолчанию: 1)")
    parser.add_argument("--strategy", choices=["latest", "older", "spread"], default="latest", help="Стратегия выбора версий (latest, older, spread)")
    parser.add_argument("--subsystem", type=str, help="Фильтр по подсистеме (например, 'Wireless', 'Media', 'HWMON')")
    parser.add_argument("--top", type=int, help="Скачать топ-N самых популярных драйверов")
    parser.add_argument("--download-all", action="store_true", help="Скачать выбранные версии для ВСЕХ драйверов из базы")
    parser.add_argument("--exclude", type=str, nargs="*", default=[], help="Исключить драйверы по имени (например: nvidia-open-beta)")

    args = parser.parse_args(argv)

    if args.recompute_latest:
        recompute_database_latest_versions(args.db)
        return 0
    if args.list:
        list_drivers(args.db, subsystem=args.subsystem)
        return 0
    if args.list_versions:
        list_versions(args.list_versions, args.db)
        return 0
    if args.download_all or args.top or args.driver or args.subsystem:
        ensure_drivers_downloaded(
            db_path=args.db,
            output_root=args.output_dir.expanduser().resolve(),
            driver_names=args.driver,
            specific_version=args.version,
            subsystem=args.subsystem,
            top_n=args.top,
            versions_per_driver=args.versions,
            strategy=args.strategy,
            exclude_drivers=args.exclude,
        )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
