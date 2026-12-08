"""Regenerate data/media_sales_sample.csv (synthetic). Run from the repository root:

    python scripts/generate_sample_data.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adsales.simulate import simulate_media_data  # noqa: E402

if __name__ == "__main__":
    df = simulate_media_data()
    out = ROOT / "data" / "media_sales_sample.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")
