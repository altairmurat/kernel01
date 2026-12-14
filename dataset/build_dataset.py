#!/usr/bin/env python3
"""
================================================================================
СБОРЩИК БАЗЫ ДАННЫХ OUT-OF-TREE ДРАЙВЕРОВ LINUX (dataset/build_dataset.py)
================================================================================

ЧТО ДЕЛАЕТ ЭТОТ СКРИПТ:
1. Обращается к официальному публичному API реестра Arch Linux AUR DKMS
   (`https://aur.archlinux.org/rpc/v5/search/-dkms?by=name`), где собраны
   пакеты out-of-tree модулей ядра Linux (`*-dkms`).
2. Извлекает оригинальные Git-репозитории (GitHub / GitLab), убирает дубликаты,
   классифицирует драйверы по подсистемам ядра и сортирует по популярности.
3. Без полного клонирования опрашивает теги каждого репозитория (`git ls-remote --tags`),
   сортирует версии по правилам семантического версионирования (чтобы `v0.15.4`
   шла после `v0.9.1`, а не наоборот) и сохраняет до N драйверов (по умолчанию 100) в:
   - `dataset/drivers.db` (SQLite 3)
   - `dataset/drivers_dataset.json`
   - `dataset/drivers_summary.csv`

ПРИМЕЧАНИЕ:
Готовая база на 100 драйверов (5113 версий) УЖЕ лежит в папке `dataset/`,
поэтому пересобирать её заново на сервере не обязательно — можно сразу
пользоваться `dataset/download_manager.py` или `agent.py --from-db`.
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "drivers.db"
DEFAULT_JSON_PATH = BASE_DIR / "drivers_dataset.json"
DEFAULT_CSV_PATH = BASE_DIR / "drivers_summary.csv"

AUR_API_URL = "https://aur.archlinux.org/rpc/v5/search/-dkms?by=name"

# Карта известных канонических out-of-tree драйверов по подсистемам ядра Linux
SUBSYSTEM_MAP = {
    # Беспроводные и сетевые адаптеры
    "8812au": "Wireless / Network",
    "8821au": "Wireless / Network",
    "88x2bu": "Wireless / Network",
    "8822bu": "Wireless / Network",
    "8852b": "Wireless / Network",
    "8821cu": "Wireless / Network",
    "8814au": "Wireless / Network",
    "8188eu": "Wireless / Network",
    "8188fu": "Wireless / Network",
    "8192eu": "Wireless / Network",
    "rtw88": "Wireless / Network",
    "mt7927": "Wireless / Network",
    "mt7610u": "Wireless / Network",
    "aic8800": "Wireless / Network",
    "broadcom-wl": "Wireless / Network",
    "r8168": "Wireless / Network",
    "r8125": "Wireless / Network",
    "r8152": "Wireless / Network",
    "yt6801": "Wireless / Network",
    "ovpn-dco": "Wireless / Network",
    "amneziawg": "Wireless / Network",
    "can-isotp": "Industrial / CAN Bus",
    # Мультимедиа, камеры и дисплеи
    "v4l2loopback": "Media / Virtual Video",
    "evdi": "Display / DRM (DisplayLink)",
    "akvcam": "Media / Virtual Camera",
    "bbswitch": "Display / Power Management",
    "acpi_call": "System / ACPI Management",
    "ddcci": "Display / DDC-CI I2C",
    "facetimehd": "Media / Camera Driver",
    "ipu6": "Media & Display",
    "nvidia-open": "Display / DRM / GPU",
    "i915-sriov": "Display / DRM / GPU",
    # Файловые системы, хранилища и виртуализация
    "zfs": "Filesystem / Storage",
    "bcachefs": "Filesystem & Virtualization",
    "apfs": "Filesystem & Virtualization",
    "nullfsvfs": "Filesystem & Virtualization",
    "ksmbd": "Filesystem & Virtualization",
    "vhba": "Virtualization / SCSI",
    "vmware-host-modules": "Filesystem & Virtualization",
    "openafs": "Filesystem / Distributed",
    "binder": "Virtualization / Android Binder",
    "tp_smapi": "Platform / Hardware Controller",
    # Мониторинг железа и питание
    "it87": "Hardware Monitoring (HWMON)",
    "nct6687": "Hardware Monitoring (HWMON)",
    "nct67": "Hardware Monitoring (HWMON)",
    "zenpower": "CPU / Thermal & Voltage",
    "ryzen_smu": "CPU / Power Management",
    "asus-fan": "Hardware Monitoring (HWMON)",
    "gpd-fan": "Thermal / Fan Control",
    "liquidtux": "Hardware Monitoring / Liquid Cooling",
    # Устройства ввода, геймпады, HID
    "openrazer": "Input / Peripherals & RGB",
    "xpadneo": "Input / Bluetooth Gamepad",
    "xone": "Input / Wireless Controller",
    "xpad": "Input / Gamepad",
    "input-wacom": "Input & Peripherals",
    "hid-": "Input & Peripherals",
    "pidff": "Input & Peripherals",
}


def version_sort_key(tag: str) -> Tuple[int, List[Tuple[int, Any]]]:
    """
    Ключ естественной (семантической) сортировки тегов версий.
    Гарантирует, что:
    - нормальные релизные теги (начинающиеся с цифры или `v` + цифра) идут выше
      служебных веток вроде `deprecated-branch/...`;
    - числа сравниваются как числа (`v0.15.4` > `v0.9.1`).
    """
    clean = tag.strip()
    looks_like_release = 1 if re.match(r"^[vV]?\d+(?:\.\d+)*", clean) else 0
    is_prerelease = 0 if re.search(r"(rc|alpha|beta|pre|dev|deprecated)", clean, re.IGNORECASE) else 1

    parts: List[Tuple[int, Any]] = []
    for token in re.split(r"(\d+)", clean.lstrip("vV")):
        if not token:
            continue
        if token.isdigit():
            parts.append((1, int(token)))
        else:
            parts.append((0, token.lower()))
    return (looks_like_release * 2 + is_prerelease, parts)


def classify_subsystem(name: str, desc: Optional[str]) -> str:
    text = f"{name} {desc or ''}".lower()
    for key, sub in SUBSYSTEM_MAP.items():
        if key in text:
            return sub
    if any(k in text for k in ["wifi", "wlan", "wireless", "ethernet", "realtek", "nic", "network"]):
        return "Wireless / Network"
    if any(k in text for k in ["video", "camera", "webcam", "v4l2", "display", "drm", "gpu", "graphics"]):
        return "Media & Display"
    if any(k in text for k in ["sensor", "fan", "hwmon", "temp", "voltage", "thermal"]):
        return "Hardware Monitoring"
    if any(k in text for k in ["hid", "keyboard", "mouse", "gamepad", "joystick", "rgb", "input"]):
        return "Input & Peripherals"
    if any(k in text for k in ["fs", "filesystem", "storage", "scsi", "virtual"]):
        return "Filesystem & Virtualization"
    return "Kernel / Platform"


def normalize_git_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    url = url.split("#")[0].strip().rstrip("/")
    if url.startswith("http://github.com/"):
        url = "https://" + url[len("http://"):]
    if url.endswith(".git"):
        url = url[:-4]
    if "github.com/" in url or "gitlab.com/" in url:
        return url
    return None


def get_git_tags(git_url: str) -> List[Dict[str, str]]:
    remote_url = git_url + ".git"
    try:
        res = subprocess.run(
            ["git", "ls-remote", "--tags", "--refs", remote_url],
            capture_output=True,
            text=True,
            timeout=12,
        )
        if res.returncode != 0:
            return []

        tags = []
        for line in res.stdout.strip().splitlines():
            parts = line.split()
            if len(parts) == 2:
                commit, ref = parts[0], parts[1]
                tag_name = ref.replace("refs/tags/", "")
                tags.append({"tag": tag_name, "commit": commit, "ref": ref})
        tags.sort(key=lambda item: version_sort_key(item["tag"]))
        return tags
    except Exception:
        return []


def build_dataset(limit: int = 100, db_path: Path = DEFAULT_DB_PATH) -> None:
    print("[*] Запрос к официальному реестру Arch User Repository (AUR) DKMS...")
    req = urllib.request.Request(AUR_API_URL, headers={"User-Agent": "Linux-Kernel-Research/2.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    aur_results = data.get("results", [])
    print(f"[*] Получено {len(aur_results)} DKMS-пакетов из AUR API.")

    repo_candidates: Dict[str, Dict[str, Any]] = {}
    for pkg in aur_results:
        url = normalize_git_url(pkg.get("URL"))
        if not url:
            continue
        url_key = url.lower()
        name = pkg["Name"].replace("-dkms", "").replace("-git", "")
        votes = pkg.get("NumVotes", 0)
        popularity = pkg.get("Popularity", 0.0)

        if url_key not in repo_candidates or votes > repo_candidates[url_key]["votes"]:
            repo_candidates[url_key] = {
                "name": name,
                "pkg_name": pkg["Name"],
                "url": url,
                "desc": pkg.get("Description", ""),
                "votes": votes,
                "popularity": popularity,
                "subsystem": classify_subsystem(pkg["Name"], pkg.get("Description")),
            }

    sorted_candidates = sorted(
        repo_candidates.values(),
        key=lambda x: (x["votes"], x["popularity"]),
        reverse=True,
    )
    print(f"[*] Найдено {len(sorted_candidates)} уникальных Git-репозиториев.")

    final_drivers: List[Dict[str, Any]] = []
    print(f"[*] Опрос тегов версий через git ls-remote (цель: {limit} драйверов)...")
    for c in sorted_candidates:
        if len(final_drivers) >= limit:
            break
        tags = get_git_tags(c["url"])
        if tags:
            c["tags"] = tags
            c["total_versions"] = len(tags)
            c["latest_version"] = tags[-1]["tag"]
            final_drivers.append(c)
            print(
                f"  [{len(final_drivers):>3}/{limit}] {c['name']:<24} | "
                f"{c['subsystem']:<26} | Тегов: {len(tags):<4} | Latest: {c['latest_version']}"
            )

    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE drivers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            aur_package TEXT,
            subsystem TEXT,
            description TEXT,
            upstream_url TEXT NOT NULL UNIQUE,
            popularity_votes INTEGER,
            total_versions INTEGER,
            latest_version TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE driver_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            driver_id INTEGER NOT NULL,
            version_tag TEXT NOT NULL,
            commit_hash TEXT,
            tag_ref TEXT,
            download_url_tar TEXT,
            download_url_zip TEXT,
            FOREIGN KEY (driver_id) REFERENCES drivers (id)
        )
    """)

    for d in final_drivers:
        cur.execute(
            """
            INSERT INTO drivers (name, aur_package, subsystem, description, upstream_url,
                                 popularity_votes, total_versions, latest_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                d["name"], d["pkg_name"], d["subsystem"], d["desc"],
                d["url"], d["votes"], d["total_versions"], d["latest_version"],
            ),
        )
        driver_id = cur.lastrowid
        for t in d["tags"]:
            tag_name = t["tag"]
            tar_url = f"{d['url']}/archive/refs/tags/{tag_name}.tar.gz"
            zip_url = f"{d['url']}/archive/refs/tags/{tag_name}.zip"
            cur.execute(
                """
                INSERT INTO driver_versions (driver_id, version_tag, commit_hash, tag_ref,
                                             download_url_tar, download_url_zip)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (driver_id, tag_name, t["commit"], t["ref"], tar_url, zip_url),
            )

    conn.commit()
    conn.close()

    json_path = db_path.with_name("drivers_dataset.json")
    csv_path = db_path.with_name("drivers_summary.csv")

    dataset_json = [
        {
            "name": d["name"],
            "aur_package": d["pkg_name"],
            "subsystem": d["subsystem"],
            "description": d["desc"],
            "upstream_url": d["url"],
            "popularity_votes": d["votes"],
            "total_versions": d["total_versions"],
            "latest_version": d["latest_version"],
            "versions": [
                {
                    "version_tag": t["tag"],
                    "commit_hash": t["commit"],
                    "archive_tar": f"{d['url']}/archive/refs/tags/{t['tag']}.tar.gz",
                    "archive_zip": f"{d['url']}/archive/refs/tags/{t['tag']}.zip",
                }
                for t in d["tags"]
            ],
        }
        for d in final_drivers
    ]
    json_path.write_text(json.dumps(dataset_json, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "ID", "Driver Name", "Subsystem", "AUR Package",
            "Popularity Votes", "Total Versions", "Latest Version", "Sample Versions", "Upstream URL",
        ])
        for idx, d in enumerate(final_drivers, 1):
            recent_sample = ", ".join(t["tag"] for t in d["tags"][-5:])
            writer.writerow([
                idx, d["name"], d["subsystem"], d["pkg_name"],
                d["votes"], d["total_versions"], d["latest_version"], recent_sample, d["url"],
            ])

    print(f"\n[+] База успешно сохранена: {db_path} ({len(final_drivers)} драйверов)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка базы out-of-tree драйверов Linux из AUR DKMS")
    parser.add_argument("--limit", type=int, default=100, help="Максимальное число драйверов (по умолчанию: 100)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Путь к SQLite базе drivers.db")
    args = parser.parse_args()
    build_dataset(limit=args.limit, db_path=args.db)


if __name__ == "__main__":
    main()
