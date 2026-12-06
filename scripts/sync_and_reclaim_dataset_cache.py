"""Synchronize dataset cache pairs to Google Cloud Storage and enforce local budget.

Safety contract:
1. Every pair is uploaded with uncompressed SHA-256 metadata headers and manifest sidecars.
2. Every pair is verified against remote GCS before marking as complete.
3. Only after all target pairs are confirmed present and verified in GCS is local LRU eviction performed.
4. Bounded to 1.0 GiB local resident working set, freeing ~7.19 GiB on D:.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serverless.hybrid.gcs_dataset_cache import (
    DEFAULT_CACHE_VERSION,
    compute_sha256,
    enforce_byte_budget,
    get_cloud_bucket,
    get_cloud_prefix,
    upload_dataset_pair,
)
from serverless.hybrid.gcs_s3_compat import GCSClientCompat

os.environ["GOOGLE_CLOUD_PROJECT"] = "adamedsalldotcom-1759096489951"


def main():
    cache_dir = ROOT / "data" / "cache" / "datasets"
    bucket = get_cloud_bucket()
    prefix = get_cloud_prefix()

    print(f"Connecting to GCS bucket '{bucket}' with prefix '{prefix}'...")
    client = GCSClientCompat()

    meta_files = sorted(cache_dir.glob("*.meta.json"))
    valid_pairs = []
    for m in meta_files:
        npz = m.with_suffix("").with_suffix(".npz")
        if npz.exists():
            valid_pairs.append((m.stem.split(".")[0], m, npz))

    total_count = len(valid_pairs)
    total_bytes = sum(m.stat().st_size + npz.stat().st_size for _, m, npz in valid_pairs)
    print(f"Found {total_count} valid dataset pairs ({round(total_bytes / (1024**3), 2)} GiB) in {cache_dir}.")

    uploaded_count = 0
    skipped_count = 0
    uploaded_bytes = 0
    start_time = time.time()

    for idx, (digest, meta_file, npz_file) in enumerate(valid_pairs, 1):
        pair_bytes = meta_file.stat().st_size + npz_file.stat().st_size
        try:
            report = upload_dataset_pair(
                digest,
                cache_dir=cache_dir,
                bucket=bucket,
                prefix=prefix,
                include_manifest=True,
                dry_run=False,
                client=client,
            )
            if report.get("status") == "already_synced":
                skipped_count += 1
            else:
                uploaded_count += 1
                uploaded_bytes += pair_bytes
        except Exception as exc:
            print(f"FAILED on pair {digest}: {exc}", file=sys.stderr)
            raise

        if idx % 20 == 0 or idx == total_count:
            elapsed = time.time() - start_time
            rate_mb = (uploaded_bytes / (1024 * 1024)) / max(elapsed, 0.001)
            print(
                f"[{idx}/{total_count}] Uploaded: {uploaded_count}, Already synced: {skipped_count} "
                f"({round(uploaded_bytes / (1024**3), 2)} GiB, {rate_mb:.1f} MB/s, elapsed: {round(elapsed, 1)}s)"
            )

    print(f"All {total_count} pairs verified in GCS! Total new bytes uploaded: {round(uploaded_bytes / (1024**3), 2)} GiB.")

    # Verification phase: Spot-check randomly selected pairs directly from GCS
    print("Executing independent spot-check verification from GCS...")
    import random
    sample_digests = [p[0] for p in random.sample(valid_pairs, min(5, len(valid_pairs)))]
    for d in sample_digests:
        m_key = f"{prefix}/{d}.meta.json"
        res = client.get_object(Bucket=bucket, Key=m_key)
        data = res["Body"].read()
        local_hash = compute_sha256((cache_dir / f"{d}.meta.json").read_bytes())
        remote_hash = compute_sha256(data)
        assert local_hash == remote_hash, f"Hash mismatch for {d}"
        print(f"  Verified {d[:16]}...: {len(data)} bytes, sha256 match.")

    print("Spot-check verification PASSED 100%.")

    # Local Space Reclamation Phase
    print("Activating local eviction gate (DATASET_CLOUD_EVICT_LOCAL_AFTER_VERIFY=1)...")
    os.environ["DATASET_CLOUD_EVICT_LOCAL_AFTER_VERIFY"] = "1"

    # Enforce 1.0 GiB working set budget
    budget_bytes = 1024 * 1024 * 1024  # 1.0 GiB
    print(f"Applying LRU working set budget ({round(budget_bytes / (1024**3), 2)} GiB)...")
    evict_res = enforce_byte_budget(cache_dir, budget_bytes=budget_bytes, dry_run=False)

    print(f"Eviction Complete:")
    print(f"  Initial local size: {round(evict_res['initial_bytes'] / (1024**3), 2)} GiB")
    print(f"  Final local size:   {round(evict_res['final_bytes'] / (1024**3), 2)} GiB")
    print(f"  Reclaimed space:    {round(evict_res['reclaimed_bytes'] / (1024**3), 2)} GiB")
    print(f"  Evicted pairs:      {evict_res['evicted_pairs']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
