"""Fetch and cache the 8 datasets used in the main results (Table 1).

Datasets requiring manual download before running this script:
  - vifd     : dataset/vifd/carclaims.csv
  - fakejob  : dataset/fakejob/fake_job_postings.csv
  - seismic  : dataset/seismic/seismic-bumps.arff
The remaining datasets (ecoli, lymphography, 20news-0..5) are fetched automatically.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate.data_utils import load_dataset

DATA_DIR = "dataset"

AUTO_DATASETS = [
    "ecoli", "lymphography",
    "20news-0", "20news-1", "20news-2", "20news-3", "20news-4", "20news-5",
]

MANUAL_DATASETS = {
    "vifd":    ("dataset/vifd/carclaims.csv",
                "https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection"),
    "fakejob": ("dataset/fakejob/fake_job_postings.csv",
                "https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction"),
    "seismic": ("dataset/seismic/seismic-bumps.arff",
                "https://archive.ics.uci.edu/ml/machine-learning-databases/00266/seismic-bumps.arff"),
}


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


def check_manual(name, raw_file, url):
    if not os.path.exists(raw_file):
        print(f"  [missing] {name}: download from {url} → {raw_file}")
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
    print("Main-results datasets")
    print("=" * 60)

    results = {}
    for name in AUTO_DATASETS:
        results[name] = fetch(name)
    for name, (raw_file, url) in MANUAL_DATASETS.items():
        results[name] = check_manual(name, raw_file, url)

    print("\n--- Summary ---")
    for name, ok in results.items():
        print(f"  {name:<20} {'ready' if ok else 'MISSING'}")

    missing = [n for n, ok in results.items() if not ok]
    if missing:
        print(f"\n{len(missing)} dataset(s) missing — place the files as shown above and re-run.")
        sys.exit(1)
    print("\nAll main-results datasets are ready.")


if __name__ == "__main__":
    main()
