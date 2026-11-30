import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def has_data(split="smoke"):
    return (ROOT / "data" / "cache" / "cpsam" / split).exists() and (ROOT / "data" / "vols" / split).exists()
