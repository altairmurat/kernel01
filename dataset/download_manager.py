import os
import re
import sys
import time
import signal
import shutil
import zipfile
import sqlite3
import tempfile
import argparse
import subprocess
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DB_PATH = os.path.join(BASE_DIR, "drivers.db")
DEFAULT_DRIVERS_DIR = os.path.join(PROJECT_ROOT, "drivers")

# Пропускаем гигантские монорепозитории (>500 МБ / не стандартные одиночные модули),
# на которых клонирование или сборка висят десятками минут.
HEAVY_SKIP_DEFAULT = {
    "nvidia-open-beta",
    "nvidia-open-tinygrad",
    "vmware-host-modules",
    "vmware-host-modules-fix",
    "eq3_char_loop",       # 1.5 GB occu firmware monorepo
    "i2c-nct6775",         # OpenRGB C++ GUI repo
    "intel-vision-drivers",
    "intel-ipu6",
    "pfring",
    "bcachefs",
    "chipsec",
}

MAX_ZIP_BYTES = 40 * 1024 * 1024  # Лимит 40 МБ на архив драйвера


def get_connection():
    if not os.path.exists(DB_PATH):
        print(f"Error: Database not found at {DB_PATH}. Run dataset/build_dataset.py first.", flush=True)
        sys.exit(1)
    return sqlite3.connect(DB_PATH)


def version_key(tag):
    """Сортировка версий по числам: v0.15.4 > v0.12.7 > v0.9.1."""
    is_release = 1 if re.match(r"^[vV]?\d+", tag.strip()) else 0
    is_stable = 0 if re.search(r"(rc|alpha|beta|pre|dev|deprecated)", tag, re.I) else 1
    parts = []
    for tok in re.split(r"(\d+)", tag.lstrip("vV")):
        if tok:
            parts.append((1, int(tok)) if tok.isdigit() else (0, tok.lower()))
    return (is_release * 2 + is_stable, parts)


def kill_proc_tree(proc):
    """Надёжно убивает процесс вместе со всеми дочерними процессами (git-remote-https и т.д.)."""
    if os.name != "nt":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def list_drivers():
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, name, subsystem, total_versions, latest_version, upstream_url FROM drivers ORDER BY id"
    ).fetchall()
    conn.close()

    print(f"\n{'ID':<4} {'Driver Name':<26} {'Subsystem':<28} {'Versions':<9} {'Latest':<16} {'Upstream URL'}")
    print("-" * 115)
    for r in rows:
        print(f"{r[0]:<4} {r[1]:<26} {r[2]:<28} {r[3]:<9} {str(r[4])[:15]:<16} {r[5]}")
    print(f"\nTotal: {len(rows)} out-of-tree drivers.")


def list_versions(driver_name):
    conn = get_connection()
    drv = conn.execute("SELECT id, name, upstream_url FROM drivers WHERE name = ?", (driver_name,)).fetchone()
    if not drv:
        drv = conn.execute("SELECT id, name, upstream_url FROM drivers WHERE name LIKE ?", (f"%{driver_name}%",)).fetchone()
    if not drv:
        print(f"Error: Driver '{driver_name}' not found.")
        conn.close()
        return

    rows = conn.execute(
        "SELECT version_tag, commit_hash, download_url_zip FROM driver_versions WHERE driver_id = ?",
        (drv[0],),
    ).fetchall()
    conn.close()

    rows.sort(key=lambda r: version_key(r[0]), reverse=True)
    print(f"\nDriver: {drv[1]} ({drv[2]}) - {len(rows)} versions:")
    for tag, commit, url in rows:
        print(f"  - {tag:<22} | commit: {commit[:10]} | {url}")


def download_version(driver_name, repo_url, version_tag, zip_url, output_dir):
    version_clean = re.sub(r"[^A-Za-z0-9._+-]+", "_", version_tag)
    dest_path = os.path.join(output_dir, driver_name, version_clean)

    if os.path.exists(dest_path) and os.listdir(dest_path):
        print(f"  [Exists] {driver_name} {version_tag} -> {dest_path}", flush=True)
        return True

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f"  [Downloading] {driver_name} {version_tag} ...", flush=True)

    # 1. Быстрый git clone --depth 1 БЕЗ интерактивного запроса логина/пароля (GIT_TERMINAL_PROMPT=0)
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"

    cmd = ["git", "clone", "--depth", "1", "--branch", version_tag, repo_url + ".git", dest_path]
    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=(os.name != "nt"),
        )
        proc.wait(timeout=45)
        if proc.returncode == 0 and os.path.exists(dest_path) and os.listdir(dest_path):
            print(f"  [OK] Cloned {driver_name} {version_tag}", flush=True)
            return True
    except subprocess.TimeoutExpired:
        if proc:
            kill_proc_tree(proc)
        print(f"  [Timeout] git clone > 45s for {driver_name}, trying zip...", flush=True)
    except Exception:
        if proc:
            kill_proc_tree(proc)

    if os.path.exists(dest_path):
        shutil.rmtree(dest_path, ignore_errors=True)

    # 2. Фоллбэк: скачиваем zip с жёстким лимитом времени (45с) и размера (40 МБ)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            temp_zip = os.path.join(tmp, "release.zip")
            req = urllib.request.Request(zip_url, headers={"User-Agent": "Mozilla/5.0"})
            t0 = time.time()
            total_bytes = 0
            with urllib.request.urlopen(req, timeout=20) as resp, open(temp_zip, "wb") as f_out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_ZIP_BYTES:
                        raise RuntimeError("Archive > 40MB, skipping heavy repo")
                    if time.time() - t0 > 45:
                        raise TimeoutError("Download took > 45s, skipping")
                    f_out.write(chunk)

            extract_dir = os.path.join(tmp, "extracted")
            with zipfile.ZipFile(temp_zip, "r") as z:
                z.extractall(extract_dir)

            items = os.listdir(extract_dir)
            inner = os.path.join(extract_dir, items[0]) if len(items) == 1 else extract_dir
            shutil.move(inner if os.path.isdir(inner) else extract_dir, dest_path)
            print(f"  [OK] Archive {driver_name} {version_tag}", flush=True)
            return True
    except Exception as e:
        if os.path.exists(dest_path):
            shutil.rmtree(dest_path, ignore_errors=True)
        print(f"  [Skip] Failed {driver_name} {version_tag}: {e}", flush=True)
        return False


def download_driver(driver_name, output_dir, max_versions=1, specific_version=None, pick_older=False):
    conn = get_connection()
    drv = conn.execute("SELECT id, name, upstream_url FROM drivers WHERE name = ?", (driver_name,)).fetchone()
    if not drv:
        drv = conn.execute("SELECT id, name, upstream_url FROM drivers WHERE name LIKE ?", (f"%{driver_name}%",)).fetchone()
    if not drv:
        print(f"Error: Driver '{driver_name}' not found.", flush=True)
        conn.close()
        return

    driver_id, d_name, upstream_url = drv
    rows = conn.execute(
        "SELECT version_tag, download_url_zip FROM driver_versions WHERE driver_id = ?",
        (driver_id,),
    ).fetchall()
    conn.close()

    if not rows:
        return

    rows.sort(key=lambda r: version_key(r[0]), reverse=True)

    if specific_version:
        chosen = [r for r in rows if r[0] == specific_version]
    elif pick_older and len(rows) > 2:
        mid = len(rows) // 2
        chosen = rows[mid : mid + max_versions]
    else:
        chosen = rows[:max_versions]

    for v_tag, zip_url in chosen:
        download_version(d_name, upstream_url, v_tag, zip_url, output_dir)


def main():
    parser = argparse.ArgumentParser(description="Out-of-Tree Driver Download Manager")
    parser.add_argument("--list", action="store_true", help="Показать все 100 драйверов в базе")
    parser.add_argument("--list-versions", type=str, help="Показать версии конкретного драйвера")
    parser.add_argument("--driver", type=str, help="Скачать один драйвер по имени")
    parser.add_argument("--version", type=str, help="Конкретный тег версии")
    parser.add_argument("--versions", type=int, default=1, help="Сколько версий скачивать на драйвер (по умолчанию 1)")
    parser.add_argument("--older", action="store_true", help="Брать более старые версии (чаще ломаются на новых ядрах)")
    parser.add_argument("--top", type=int, help="Скачать топ-N популярных драйверов")
    parser.add_argument("--download-all", action="store_true", help="Скачать все драйверы из базы")
    parser.add_argument("--include-heavy", action="store_true", help="Не пропускать гигантские монорепозитории (>500 МБ)")
    parser.add_argument("--output-dir", default=DEFAULT_DRIVERS_DIR, help="Папка загрузки (по умолчанию ./drivers)")
    args = parser.parse_args()

    if args.list:
        list_drivers()
    elif args.list_versions:
        list_versions(args.list_versions)
    elif args.download_all or args.top:
        conn = get_connection()
        drivers = [r[0] for r in conn.execute("SELECT name FROM drivers ORDER BY popularity_votes DESC, id ASC").fetchall()]
        conn.close()
        if not args.include_heavy:
            drivers = [d for d in drivers if d not in HEAVY_SKIP_DEFAULT]
        if args.top:
            drivers = drivers[: args.top]
        print(f"[*] Скачиваем {len(drivers)} драйверов в {args.output_dir} ...", flush=True)
        for idx, d in enumerate(drivers, 1):
            print(f"[{idx}/{len(drivers)}] {d}", flush=True)
            download_driver(d, args.output_dir, max_versions=args.versions, pick_older=args.older)
    elif args.driver:
        download_driver(args.driver, args.output_dir, max_versions=args.versions, specific_version=args.version, pick_older=args.older)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
