import os
import re
import csv
import json
import sqlite3
import subprocess
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "drivers.db")
JSON_PATH = os.path.join(BASE_DIR, "drivers_dataset.json")
CSV_PATH = os.path.join(BASE_DIR, "drivers_summary.csv")

AUR_API_URL = "https://aur.archlinux.org/rpc/v5/search/-dkms?by=name"

SUBSYSTEM_MAP = {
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
    "broadcom-wl": "Wireless / Network",
    "mt7610u": "Wireless / Network",
    "r8168": "Wireless / Network",
    "r8125": "Wireless / Network",
    "r8152": "Wireless / Network",
    "can-isotp": "Industrial / CAN Bus",
    "v4l2loopback": "Media / Virtual Video",
    "evdi": "Display / DRM (DisplayLink)",
    "akvcam": "Media / Virtual Camera",
    "bbswitch": "Display / Power Management",
    "acpi_call": "System / ACPI Management",
    "ddcci": "Display / DDC-CI I2C",
    "facetimehd": "Media / Camera Driver",
    "zfs": "Filesystem / Storage",
    "vhba": "Virtualization / SCSI",
    "openafs": "Filesystem / Distributed",
    "anbox": "Virtualization / Binder-Ashmem",
    "binder": "Virtualization / Android Binder",
    "tp_smapi": "Platform / Hardware Controller",
    "it87": "Hardware Monitoring (HWMON)",
    "nct6687d": "Hardware Monitoring (HWMON)",
    "zenpower": "CPU / Thermal & Voltage",
    "ryzen_smu": "CPU / Power Management",
    "gpd-fan": "Thermal / Fan Control",
    "corsair": "Hardware Monitoring / USB",
    "aquacomputer": "Hardware Monitoring / Liquid Cooling",
    "openrazer": "Input / Peripherals & RGB",
    "xpadneo": "Input / Bluetooth Gamepad",
    "xone": "Input / Wireless Controller",
    "hid-apple": "Input / Keyboard & Touchpad",
}


def version_key(tag):
    """Сортирует теги версий по числам (чтобы v0.15.4 шла после v0.9.1)."""
    is_release = 1 if re.match(r"^[vV]?\d+", tag.strip()) else 0
    is_stable = 0 if re.search(r"(rc|alpha|beta|pre|dev|deprecated)", tag, re.I) else 1
    parts = []
    for tok in re.split(r"(\d+)", tag.lstrip("vV")):
        if tok:
            parts.append((1, int(tok)) if tok.isdigit() else (0, tok.lower()))
    return (is_release * 2 + is_stable, parts)


def classify_subsystem(name, desc):
    text = (name + " " + (desc or "")).lower()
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


def normalize_git_url(url):
    if not url:
        return None
    url = url.split("#")[0].strip().rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]
    if "github.com" in url or "gitlab.com" in url:
        return url
    return None


def get_git_tags(git_url):
    try:
        res = subprocess.run(
            ["git", "ls-remote", "--tags", "--refs", git_url + ".git"],
            capture_output=True,
            text=True,
            timeout=10,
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
        tags.sort(key=lambda t: version_key(t["tag"]))
        return tags
    except Exception:
        return []


def main():
    print("[*] Querying Arch User Repository (AUR) DKMS Registry...")
    req = urllib.request.Request(AUR_API_URL, headers={"User-Agent": "Linux-Kernel-Research/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        aur_results = json.loads(resp.read().decode()).get("results", [])
    print(f"[*] Retrieved {len(aur_results)} DKMS packages from AUR.")

    repo_candidates = {}
    for pkg in aur_results:
        url = normalize_git_url(pkg.get("URL"))
        if not url:
            continue
        name = pkg["Name"].replace("-dkms", "").replace("-git", "")
        votes = pkg.get("NumVotes", 0)
        popularity = pkg.get("Popularity", 0.0)
        if url not in repo_candidates or votes > repo_candidates[url]["votes"]:
            repo_candidates[url] = {
                "name": name,
                "pkg_name": pkg["Name"],
                "url": url,
                "desc": pkg.get("Description", ""),
                "votes": votes,
                "popularity": popularity,
                "subsystem": classify_subsystem(pkg["Name"], pkg.get("Description")),
            }

    sorted_candidates = sorted(repo_candidates.values(), key=lambda x: (x["votes"], x["popularity"]), reverse=True)
    print(f"[*] Found {len(sorted_candidates)} unique Git repositories.")

    final_drivers = []
    for c in sorted_candidates:
        if len(final_drivers) >= 100:
            break
        tags = get_git_tags(c["url"])
        if tags:
            c["tags"] = tags
            c["total_versions"] = len(tags)
            c["latest_version"] = tags[-1]["tag"]
            final_drivers.append(c)
            print(f"  [{len(final_drivers)}/100] {c['name']:<22} | tags: {len(tags):<3} | latest: {c['latest_version']}")

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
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
            (d["name"], d["pkg_name"], d["subsystem"], d["desc"], d["url"], d["votes"], d["total_versions"], d["latest_version"]),
        )
        driver_id = cur.lastrowid
        for t in d["tags"]:
            tag_name = t["tag"]
            tar_url = f"{d['url']}/archive/refs/tags/{tag_name}.tar.gz"
            zip_url = f"{d['url']}/archive/refs/tags/{tag_name}.zip"
            cur.execute(
                """
                INSERT INTO driver_versions (driver_id, version_tag, commit_hash, tag_ref, download_url_tar, download_url_zip)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (driver_id, tag_name, t["commit"], t["ref"], tar_url, zip_url),
            )

    conn.commit()
    conn.close()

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
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2, ensure_ascii=False)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Driver Name", "Subsystem", "AUR Package", "Popularity Votes", "Total Versions", "Latest Version", "Sample Versions", "Upstream URL"])
        for idx, d in enumerate(final_drivers, 1):
            sample = ", ".join(t["tag"] for t in d["tags"][-5:])
            writer.writerow([idx, d["name"], d["subsystem"], d["pkg_name"], d["votes"], d["total_versions"], d["latest_version"], sample, d["url"]])

    print(f"\n[+] Saved {len(final_drivers)} drivers to {DB_PATH}")


if __name__ == "__main__":
    main()
