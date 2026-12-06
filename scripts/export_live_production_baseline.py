"""Launch streaming baseline export of all 117 tables directly to Google Cloud Storage."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["HYBRID_STORAGE_PROVIDER"] = "gcs"
os.environ["HYBRID_BUCKET"] = "ccu-hybrid-20261112"
os.environ["GOOGLE_CLOUD_PROJECT"] = "adamedsalldotcom-1759096489951"

from serverless.hybrid.migrate_full_sqlite_archive import main

if __name__ == "__main__":
    sys.argv = [
        "migrate_full_sqlite_archive.py",
        "--sqlite", str(ROOT / "storage" / "trading_cache.db"),
        "--snapshot-id", "20261114-production-baseline",
        "--batch-size", "10000",
        "--batch-bytes", "16777216",
    ]
    sys.exit(main())
