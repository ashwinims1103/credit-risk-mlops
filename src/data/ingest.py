# src/data/ingest.py
import hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
RAW_DIR.mkdir(parents=True, exist_ok=True)
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def snapshot_dataset(csv_path: str):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found.")
    h = hash_file(csv_path)
    (RAW_DIR / "dataset_snapshot.txt").write_text(f"{csv_path.name}\t{h}\n")
    print(f"Saved snapshot for {csv_path.name} -> {h}")

def load_csv(csv_path: str, nrows: int = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path, nrows=nrows)
    print(f"Loaded {len(df)} rows, {len(df.columns)} cols")
    return df

if __name__ == "__main__":
    # tiny demo: instruct user what to run
    print("Usage example:")
    print("  python src/data/ingest.py path/to/your/raw.csv")
