"""Fetch and cache all 30 ODDS datasets used in the appendix results.

For ADBench-based datasets, this downloads .npz files from the ADBench
GitHub repo (no `adbench` package required) into dataset/adbench_classical/.
"""
import os
import sys
import ssl
import subprocess
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate.data_utils import load_dataset, ODDS

DATA_DIR = "dataset"
ADBENCH_DIR = os.path.join(DATA_DIR, "adbench_classical")
ADBENCH_RAW = "https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical"

# All ADBench Classical .npz files (filename -> matched ODDS dataset name(s) via substring)
ADBENCH_FILES = [
    "1_ALOI.npz", "2_annthyroid.npz", "3_backdoor.npz", "4_breastw.npz",
    "5_campaign.npz", "6_cardio.npz", "7_Cardiotocography.npz", "8_celeba.npz",
    "9_census.npz", "10_cover.npz", "11_donors.npz", "12_fault.npz",
    "13_fraud.npz", "14_glass.npz", "15_Hepatitis.npz", "16_http.npz",
    "17_InternetAds.npz", "18_Ionosphere.npz", "19_landsat.npz",
    "20_letter.npz", "21_Lymphography.npz", "22_magic.gamma.npz",
    "23_mammography.npz", "24_mnist.npz", "25_musk.npz", "26_optdigits.npz",
    "27_PageBlocks.npz", "28_pendigits.npz", "29_Pima.npz", "30_satellite.npz",
    "31_satimage-2.npz", "32_shuttle.npz", "33_skin.npz", "34_smtp.npz",
    "35_SpamBase.npz", "36_speech.npz", "37_Stamps.npz", "38_thyroid.npz",
    "39_vertebral.npz", "40_vowels.npz", "41_Waveform.npz", "42_WBC.npz",
    "43_WDBC.npz", "44_Wilt.npz", "45_wine.npz", "46_WPBC.npz",
    "47_yeast.npz",
]

# Datasets with a specific direct download URL (not via ADBench)
WGET_DATASETS = {
    "arrhythmia": (
        "https://dl.dropboxusercontent.com/s/lmlwuspn1sey48r/arrhythmia.mat",
        "dataset/arrhythmia/arrhythmia.mat",
    ),
    "mulcross": (
        "https://www.openml.org/data/download/16787463/phpGGVhl9",
        "dataset/mulcross/mulcross.arff",
    ),
}

MANUAL_DATASETS = {}


def download_adbench_files():
    """Download all ADBench Classical .npz files if not already present."""
    os.makedirs(ADBENCH_DIR, exist_ok=True)
    print(f"\nChecking ADBench Classical cache at {ADBENCH_DIR} ...")
    missing = [f for f in ADBENCH_FILES if not os.path.exists(os.path.join(ADBENCH_DIR, f))]
    if not missing:
        print(f"  All {len(ADBENCH_FILES)} files already cached.")
        return True

    print(f"  Downloading {len(missing)} missing file(s) from {ADBENCH_RAW} ...")
    failed = []
    for fname in missing:
        url = f"{ADBENCH_RAW}/{fname}"
        dest = os.path.join(ADBENCH_DIR, fname)
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"    [ok] {fname}")
        except urllib.error.HTTPError as e:
            print(f"    [fail] {fname}: HTTP {e.code}")
            failed.append(fname)
        except Exception as e:
            print(f"    [fail] {fname}: {e}")
            failed.append(fname)
    if failed:
        print(f"  {len(failed)} file(s) failed; ADBench-based datasets that need them will fail.")
        return False
    return True


def fetch(name):
    pkl_path = os.path.join(DATA_DIR, name, "data.pkl")
    if os.path.exists(pkl_path):
        print(f"  [skip]  {name}: already cached")
        return True
    print(f"  [fetch] {name} ...")
    try:
        X, y = load_dataset(name, DATA_DIR)
        print(f"  [ok]    {name}: {len(X)} rows, {sum(y == 1)} anomalies → {pkl_path}")
        return True
    except Exception as e:
        print(f"  [fail]  {name}: {e}")
        return False


def fetch_url(name, url, dest_path):
    pkl_path = os.path.join(DATA_DIR, name, "data.pkl")
    if os.path.exists(pkl_path):
        print(f"  [skip]  {name}: already cached")
        return True
    if not os.path.exists(dest_path):
        print(f"  [download] {name} from {url} ...")
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        ok = False
        for cmd in [
            # wget: follow redirects, trust server cert, save to exact path
            ["wget", "-q", "--no-check-certificate", "-O", dest_path, url],
            # curl: follow redirects, skip cert check
            ["curl", "-sL", "--insecure", "-o", dest_path, url],
        ]:
            try:
                ret = subprocess.run(cmd, timeout=120)
                if ret.returncode == 0 and os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024:
                    ok = True
                    break
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
        if not ok:
            try:
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                ctx.set_ciphers("ALL:@SECLEVEL=0")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, context=ctx) as resp, open(dest_path, "wb") as f:
                    f.write(resp.read())
                ok = os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024
            except Exception as e:
                print(f"  [fail]  {name}: could not download — {e}")
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                return False
        if not ok:
            print(f"  [fail]  {name}: downloaded file is empty or too small")
            if os.path.exists(dest_path):
                os.remove(dest_path)
            return False
        print(f"  [saved] {dest_path}")
    print(f"  [cache] {name}: caching ...")
    try:
        X, y = load_dataset(name, DATA_DIR)
        print(f"  [ok]    {name}: {len(X)} rows, {sum(y == 1)} anomalies → {pkl_path}")
        return True
    except Exception as e:
        print(f"  [fail]  {name}: {e}")
        return False


def check_manual(name, raw_file, url):
    if not os.path.exists(raw_file):
        print(f"  [missing] {name}: manual download required")
        print(f"            URL  → {url}")
        print(f"            Save → {raw_file}")
        return False
    pkl_path = os.path.join(DATA_DIR, name, "data.pkl")
    if os.path.exists(pkl_path):
        print(f"  [skip]  {name}: already cached")
        return True
    print(f"  [cache] {name}: raw file found, caching ...")
    try:
        X, y = load_dataset(name, DATA_DIR)
        print(f"  [ok]    {name}: {len(X)} rows, {sum(y == 1)} anomalies → {pkl_path}")
        return True
    except Exception as e:
        print(f"  [fail]  {name}: {e}")
        return False


def main():
    print("=" * 60)
    print(f"ODDS datasets ({len(ODDS)} total)")
    print("=" * 60)

    download_adbench_files()

    results = {}
    skip = set(WGET_DATASETS.keys()) | set(MANUAL_DATASETS.keys())
    auto = [n for n in ODDS if n not in skip]
    print()
    for name in auto:
        results[name] = fetch(name)
    for name, (url, dest) in WGET_DATASETS.items():
        results[name] = fetch_url(name, url, dest)
    for name, (raw_file, url) in MANUAL_DATASETS.items():
        results[name] = check_manual(name, raw_file, url)

    print("\n--- Summary ---")
    for name, ok in results.items():
        print(f"  {name:<20} {'ready' if ok else 'MISSING'}")

    missing = [n for n, ok in results.items() if not ok]
    if missing:
        print(f"\n{len(missing)} dataset(s) failed — see errors above.")
        sys.exit(1)
    print(f"\nAll {len(ODDS)} ODDS datasets are ready.")


if __name__ == "__main__":
    main()
