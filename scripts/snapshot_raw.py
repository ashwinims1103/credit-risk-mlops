# scripts/snapshot_raw.py
from pathlib import Path
import sys

# Ensure project root is on sys.path (so `src` package is importable)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Now we can import from src
from src.data.ingest import snapshot_dataset

def main():
    raw = PROJECT_ROOT / "data" / "raw"
    if not raw.exists():
        print("ERROR: data/raw does not exist at", raw)
        return
    for f in sorted(raw.glob("*.csv")):
        try:
            snapshot_dataset(str(f))
        except Exception as e:
            print("Error snapshotting", f, e)

if __name__ == "__main__":
    main()
