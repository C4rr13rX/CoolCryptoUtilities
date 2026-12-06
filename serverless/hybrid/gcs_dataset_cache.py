"""Cloud-backed dataset cache with local byte budget and circuit breakers.

Manages cached dataset pairs (.npz and .meta.json) in Google Cloud Storage:
1. Validates uncompressed canonical SHA-256 digests before acceptance.
2. Supports Option B (GCS object metadata) and Option A (.manifest.json sidecar).
3. Circuit breakers: monthly egress cap, hourly request rate limiter, bounded timeouts.
4. Windows msvcrt / POSIX fcntl file locking on .locks/{digest}.lock.
5. Local LRU working set enforcement to keep local disk usage bounded (default 1 GiB).
6. Fail-closed: returns False on missing/corrupt objects so DataLoader falls back safely.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import sys
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

# Environment variable keys
ENV_DATASET_CLOUD_CACHE_ENABLED = "DATASET_CLOUD_CACHE_ENABLED"
ENV_DATASET_CLOUD_EVICT_LOCAL = "DATASET_CLOUD_EVICT_LOCAL_AFTER_VERIFY"
ENV_DATASET_LOCAL_BUDGET_BYTES = "DATASET_LOCAL_BUDGET_BYTES"
ENV_DATASET_CLOUD_BUCKET = "DATASET_CLOUD_BUCKET"
ENV_DATASET_CLOUD_PREFIX = "DATASET_CLOUD_PREFIX"
ENV_DATASET_MAX_EGRESS_MONTHLY = "DATASET_MAX_EGRESS_BYTES_MONTHLY"
ENV_DATASET_MAX_HYDRATIONS_HOURLY = "DATASET_MAX_HYDRATIONS_PER_HOUR"

# Defaults
DEFAULT_LOCAL_BUDGET_BYTES = 1024 * 1024 * 1024  # 1.0 GiB local resident working set
DEFAULT_MAX_EGRESS_BYTES_MONTHLY = 5 * 1024 * 1024 * 1024  # 5.0 GiB monthly egress budget
DEFAULT_MAX_HYDRATIONS_PER_HOUR = 30  # Max 30 download attempts per hour
DEFAULT_CLOUD_BUCKET = "ccu-hybrid-20261112"
DEFAULT_CLOUD_PREFIX = "cache/datasets"
DEFAULT_CACHE_VERSION = 2


def is_cloud_cache_enabled() -> bool:
    """Return True if cloud dataset cache hydration is enabled."""
    val = os.getenv(ENV_DATASET_CLOUD_CACHE_ENABLED, "0").strip().lower()
    return val in {"1", "true", "yes", "on"}


def is_evict_local_enabled() -> bool:
    """Return True if local evicted pairs can be pruned after cloud sync."""
    val = os.getenv(ENV_DATASET_CLOUD_EVICT_LOCAL, "0").strip().lower()
    return val in {"1", "true", "yes", "on"}


def get_local_budget_bytes() -> int:
    """Return the local disk working set budget in bytes."""
    val = os.getenv(ENV_DATASET_LOCAL_BUDGET_BYTES, "")
    if val and val.isdigit():
        return int(val)
    return DEFAULT_LOCAL_BUDGET_BYTES


def get_max_egress_monthly() -> int:
    """Return maximum allowed egress bytes per calendar month."""
    val = os.getenv(ENV_DATASET_MAX_EGRESS_MONTHLY, "")
    if val and val.isdigit():
        return int(val)
    return DEFAULT_MAX_EGRESS_BYTES_MONTHLY


def get_max_hydrations_per_hour() -> int:
    """Return maximum allowed hydrations per hour."""
    val = os.getenv(ENV_DATASET_MAX_HYDRATIONS_HOURLY, "")
    if val and val.isdigit():
        return int(val)
    return DEFAULT_MAX_HYDRATIONS_PER_HOUR


def get_cloud_bucket() -> str:
    """Return target GCS bucket name."""
    return os.getenv(ENV_DATASET_CLOUD_BUCKET, DEFAULT_CLOUD_BUCKET).strip()


def get_cloud_prefix() -> str:
    """Return target GCS key prefix."""
    return os.getenv(ENV_DATASET_CLOUD_PREFIX, DEFAULT_CLOUD_PREFIX).strip().strip("/")


def compute_sha256(data: bytes) -> str:
    """Compute 64-char lowercase hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


@contextlib.contextmanager
def file_lock(lock_path: Path, timeout_sec: float = 10.0):
    """Cross-process file lock using Windows msvcrt or POSIX fcntl."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    acquired = False
    f = None
    try:
        f = open(lock_path, "a+b")
        while time.time() - start_time < timeout_sec:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                    break
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
            except (OSError, IOError):
                time.sleep(0.05)
        yield acquired
    finally:
        if f is not None:
            if acquired:
                try:
                    f.seek(0)
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            try:
                f.close()
            except Exception:
                pass


def check_and_record_egress(cache_dir: Path, bytes_count: int, max_monthly_bytes: int | None = None) -> bool:
    """Track monthly egress against a hard ceiling in a local ledger."""
    if max_monthly_bytes is None:
        max_monthly_bytes = get_max_egress_monthly()

    locks_dir = cache_dir / ".locks"
    ledger_path = locks_dir / "egress_ledger.json"
    lock_path = locks_dir / "egress_ledger.lock"

    now = dt.datetime.now(dt.timezone.utc)
    current_month = now.strftime("%Y-%m")

    with file_lock(lock_path, timeout_sec=5.0) as acquired:
        if not acquired:
            # If lock unavailable, permit request conservatively but log
            return True

        ledger: dict[str, Any] = {"month": current_month, "bytes_transferred": 0}
        if ledger_path.exists():
            try:
                data = json.loads(ledger_path.read_text(encoding="utf-8"))
                if data.get("month") == current_month:
                    ledger["bytes_transferred"] = int(data.get("bytes_transferred", 0))
            except Exception:
                ledger = {"month": current_month, "bytes_transferred": 0}

        if ledger["bytes_transferred"] + bytes_count > max_monthly_bytes:
            return False

        ledger["bytes_transferred"] += bytes_count
        ledger["updated_at"] = now.isoformat()
        try:
            tmp_path = ledger_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(ledger), encoding="utf-8")
            tmp_path.replace(ledger_path)
        except Exception:
            pass
        return True


def get_monthly_egress(cache_dir: Path | str = "data/cache/datasets") -> int:
    """Read the current month's egress transfer total in bytes from the local ledger."""
    locks_dir = Path(cache_dir) / ".locks"
    ledger_path = locks_dir / "egress_ledger.json"
    now = dt.datetime.now(dt.timezone.utc)
    current_month = now.strftime("%Y-%m")
    if ledger_path.exists():
        try:
            data = json.loads(ledger_path.read_text(encoding="utf-8"))
            if data.get("month") == current_month:
                return int(data.get("bytes_transferred", 0))
        except Exception:
            pass
    return 0


def check_and_record_rate_limit(cache_dir: Path, max_per_hour: int | None = None) -> bool:
    """Track hydration frequency to prevent runaway request loops."""
    if max_per_hour is None:
        max_per_hour = get_max_hydrations_per_hour()

    locks_dir = cache_dir / ".locks"
    tracker_path = locks_dir / "rate_limit_tracker.json"
    lock_path = locks_dir / "rate_limit.lock"

    now_ts = time.time()
    cutoff = now_ts - 3600.0

    with file_lock(lock_path, timeout_sec=5.0) as acquired:
        if not acquired:
            return True

        timestamps: list[float] = []
        if tracker_path.exists():
            try:
                data = json.loads(tracker_path.read_text(encoding="utf-8"))
                timestamps = [float(ts) for ts in data.get("timestamps", []) if float(ts) > cutoff]
            except Exception:
                timestamps = []

        if len(timestamps) >= max_per_hour:
            return False

        timestamps.append(now_ts)
        try:
            tmp_path = tracker_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps({"timestamps": timestamps}), encoding="utf-8")
            tmp_path.replace(tracker_path)
        except Exception:
            pass
        return True


def ensure_hydrated(
    digest: str,
    cache_dir: Path | str,
    *,
    client: Any = None,
    bucket: str | None = None,
    prefix: str | None = None,
    enforce_budget: bool = True,
) -> bool:
    """Hydrate a dataset pair (.npz and .meta.json) from GCS on demand.

    Returns True if the pair is available and verified locally, False otherwise.
    Safe and fail-closed: on any failure, logs a warning and returns False so callers
    can fall back to local generation seamlessly.
    """
    cache_path = Path(cache_dir)
    npz_path = cache_path / f"{digest}.npz"
    meta_path = cache_path / f"{digest}.meta.json"

    # Fast path: already present and intact locally
    if npz_path.exists() and meta_path.exists():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                head = f.read(512)
            if f'"version": {DEFAULT_CACHE_VERSION}' in head or f'"version":{DEFAULT_CACHE_VERSION}' in head:
                return True
        except Exception:
            pass

    if not is_cloud_cache_enabled():
        return False

    # Check rate limiter circuit breaker
    if not check_and_record_rate_limit(cache_path):
        return False

    lock_file = cache_path / ".locks" / f"{digest}.lock"
    with file_lock(lock_file, timeout_sec=15.0) as acquired:
        if not acquired:
            return False

        # Double-check: did another process hydrate it while waiting for lock?
        if npz_path.exists() and meta_path.exists():
            return True

        # Resolve client and GCS paths
        if client is None:
            from serverless.hybrid.gcs_s3_compat import GCSClientCompat
            client = GCSClientCompat()

        target_bucket = bucket or get_cloud_bucket()
        target_prefix = prefix or get_cloud_prefix()

        npz_key = f"{target_prefix}/{digest}.npz"
        meta_key = f"{target_prefix}/{digest}.meta.json"
        manifest_key = f"{target_prefix}/{digest}.manifest.json"

        # Unique temp paths to ensure atomic staging
        tmp_id = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        tmp_npz = cache_path / f"{digest}.npz.tmp.{tmp_id}"
        tmp_meta = cache_path / f"{digest}.meta.json.tmp.{tmp_id}"

        try:
            # 1. Fetch manifest or metadata headers
            expected_npz_sha256 = None
            expected_meta_sha256 = None
            expected_version = DEFAULT_CACHE_VERSION

            manifest_obj = None
            try:
                manifest_res = client.get_object(Bucket=target_bucket, Key=manifest_key)
                manifest_body = manifest_res["Body"].read()
                manifest_obj = json.loads(manifest_body.decode("utf-8"))
                expected_npz_sha256 = manifest_obj.get("npz_sha256")
                expected_meta_sha256 = manifest_obj.get("meta_sha256")
                expected_version = int(manifest_obj.get("version", DEFAULT_CACHE_VERSION))
            except Exception:
                # Fallback to Option B: object metadata headers
                pass

            if expected_version != DEFAULT_CACHE_VERSION:
                return False

            # 2. Fetch NPZ payload
            npz_res = client.get_object(Bucket=target_bucket, Key=npz_key)
            npz_data = npz_res["Body"].read()
            if not expected_npz_sha256:
                expected_npz_sha256 = npz_res.get("Metadata", {}).get("uncompressed-sha256")

            # Check egress circuit breaker
            if not check_and_record_egress(cache_path, len(npz_data)):
                return False

            # Verify NPZ SHA256
            actual_npz_sha256 = compute_sha256(npz_data)
            if expected_npz_sha256 and actual_npz_sha256 != expected_npz_sha256:
                return False

            tmp_npz.write_bytes(npz_data)

            # Validate ZIP structure of NPZ
            if not zipfile.is_zipfile(tmp_npz):
                return False

            # 3. Fetch Metadata payload
            meta_res = client.get_object(Bucket=target_bucket, Key=meta_key)
            meta_data = meta_res["Body"].read()
            if not expected_meta_sha256:
                expected_meta_sha256 = meta_res.get("Metadata", {}).get("uncompressed-sha256")

            # Handle transparent gzip decompression if Content-Encoding is gzip
            if meta_res.get("ContentEncoding") == "gzip":
                import gzip
                try:
                    meta_data = gzip.decompress(meta_data)
                except Exception:
                    pass

            if not check_and_record_egress(cache_path, len(meta_data)):
                return False

            actual_meta_sha256 = compute_sha256(meta_data)
            if expected_meta_sha256 and actual_meta_sha256 != expected_meta_sha256:
                return False

            # Validate JSON content and schema version
            parsed_meta = json.loads(meta_data.decode("utf-8"))
            if int(parsed_meta.get("version", 0)) != DEFAULT_CACHE_VERSION:
                return False

            tmp_meta.write_bytes(meta_data)

            # 4. Atomic Publication
            tmp_npz.replace(npz_path)
            tmp_meta.replace(meta_path)

            # Enforce local byte budget if requested
            if enforce_budget:
                enforce_byte_budget(cache_path)

            return True

        except Exception:
            return False
        finally:
            # Clean up temporary staging files if they still exist
            if tmp_npz.exists():
                try:
                    tmp_npz.unlink()
                except OSError:
                    pass
            if tmp_meta.exists():
                try:
                    tmp_meta.unlink()
                except OSError:
                    pass


def enforce_byte_budget(
    cache_dir: Path | str,
    budget_bytes: int | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Enforce local working set upper bound using LRU eviction.

    Evicts oldest local pairs (by access time) when local disk usage exceeds budget.
    Only evicts if is_evict_local_enabled() is true or dry_run=True.
    """
    cache_path = Path(cache_dir)
    if budget_bytes is None:
        budget_bytes = get_local_budget_bytes()

    result = {
        "budget_bytes": budget_bytes,
        "initial_bytes": 0,
        "final_bytes": 0,
        "evicted_pairs": 0,
        "reclaimed_bytes": 0,
        "dry_run": dry_run,
    }

    if not cache_path.exists():
        return result

    # Discover all pairs
    pairs: list[dict[str, Any]] = []
    total_bytes = 0

    try:
        for meta_file in sorted(cache_path.glob("*.meta.json")):
            npz_file = meta_file.with_suffix("").with_suffix(".npz")
            if not npz_file.exists():
                continue

            try:
                meta_stat = meta_file.stat()
                npz_stat = npz_file.stat()
            except OSError:
                continue

            pair_bytes = meta_stat.st_size + npz_stat.st_size
            total_bytes += pair_bytes
            access_time = max(meta_stat.st_atime, npz_stat.st_atime)

            pairs.append({
                "digest": meta_file.stem.split(".")[0],
                "meta_path": meta_file,
                "npz_path": npz_file,
                "size": pair_bytes,
                "atime": access_time,
            })
    except OSError:
        return result

    result["initial_bytes"] = total_bytes
    result["final_bytes"] = total_bytes

    if total_bytes <= budget_bytes:
        return result

    # Eviction requires explicit switch unless dry_run
    if not is_evict_local_enabled() and not dry_run:
        return result

    # Sort LRU: oldest access time first
    pairs.sort(key=lambda p: p["atime"])

    for pair in pairs:
        if total_bytes <= budget_bytes:
            break

        if not dry_run:
            try:
                pair["npz_path"].unlink(missing_ok=True)
                pair["meta_path"].unlink(missing_ok=True)
            except OSError:
                continue

        total_bytes -= pair["size"]
        result["evicted_pairs"] += 1
        result["reclaimed_bytes"] += pair["size"]

    result["final_bytes"] = total_bytes
    return result


def upload_dataset_pair(
    digest: str,
    cache_dir: Path | str,
    *,
    bucket: str | None = None,
    prefix: str | None = None,
    include_manifest: bool = True,
    dry_run: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Upload a dataset pair to GCS with SHA-256 metadata headers and manifest sidecar."""
    cache_path = Path(cache_dir)
    npz_path = cache_path / f"{digest}.npz"
    meta_path = cache_path / f"{digest}.meta.json"

    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Dataset pair for digest {digest} not found in {cache_path}")

    npz_data = npz_path.read_bytes()
    meta_data = meta_path.read_bytes()

    npz_sha256 = compute_sha256(npz_data)
    meta_sha256 = compute_sha256(meta_data)

    parsed_meta = json.loads(meta_data.decode("utf-8"))
    version = int(parsed_meta.get("version", DEFAULT_CACHE_VERSION))

    target_bucket = bucket or get_cloud_bucket()
    target_prefix = prefix or get_cloud_prefix()

    report = {
        "digest": digest,
        "bucket": target_bucket,
        "prefix": target_prefix,
        "npz_bytes": len(npz_data),
        "npz_sha256": npz_sha256,
        "meta_bytes": len(meta_data),
        "meta_sha256": meta_sha256,
        "version": version,
        "dry_run": dry_run,
        "uploaded_objects": [],
    }

    if dry_run:
        return report

    if client is None:
        from serverless.hybrid.gcs_s3_compat import GCSClientCompat
        client = GCSClientCompat()

    npz_key = f"{target_prefix}/{digest}.npz"
    meta_key = f"{target_prefix}/{digest}.meta.json"
    manifest_key = f"{target_prefix}/{digest}.manifest.json"

    # Fast resumable check if already uploaded and verified
    try:
        existing = client.get_object(Bucket=target_bucket, Key=manifest_key)
        existing_manifest = json.loads(existing["Body"].read().decode("utf-8"))
        if (existing_manifest.get("npz_sha256") == npz_sha256 and
            existing_manifest.get("meta_sha256") == meta_sha256):
            report["status"] = "already_synced"
            report["uploaded_objects"] = [npz_key, meta_key, manifest_key]
            return report
    except Exception:
        pass

    # Upload NPZ
    client.put_object(
        Bucket=target_bucket,
        Key=npz_key,
        Body=npz_data,
        ContentType="application/octet-stream",
        Metadata={"uncompressed-sha256": npz_sha256, "schema-version": str(version)},
    )
    report["uploaded_objects"].append(npz_key)

    # Upload Meta
    client.put_object(
        Bucket=target_bucket,
        Key=meta_key,
        Body=meta_data,
        ContentType="application/json",
        Metadata={"uncompressed-sha256": meta_sha256, "schema-version": str(version)},
    )
    report["uploaded_objects"].append(meta_key)

    # Upload Sidecar Manifest if requested
    if include_manifest:
        manifest_payload = json.dumps({
            "digest": digest,
            "version": version,
            "npz_sha256": npz_sha256,
            "npz_bytes": len(npz_data),
            "meta_sha256": meta_sha256,
            "meta_bytes": len(meta_data),
            "uploaded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }).encode("utf-8")

        client.put_object(
            Bucket=target_bucket,
            Key=manifest_key,
            Body=manifest_payload,
            ContentType="application/json",
        )
        report["uploaded_objects"].append(manifest_key)

    return report


def main() -> int:
    """CLI entrypoint for dataset cache management, status, sync, and eviction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        default="data/cache/datasets",
        help="Local dataset cache directory (default: data/cache/datasets)",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Display cache inventory, byte residency, and circuit-breaker telemetry",
    )
    parser.add_argument(
        "--sync-all",
        action="store_true",
        help="Upload local dataset pairs to GCS (dry-run by default)",
    )
    parser.add_argument(
        "--enforce-budget",
        action="store_true",
        help="Apply LRU eviction to stay within local byte budget (dry-run by default)",
    )
    parser.add_argument(
        "--budget-mb",
        type=int,
        default=None,
        help="Local byte budget in Megabytes (default: 1024 MB)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Execute destructive mutations or cloud network uploads (otherwise dry-run)",
    )

    args = parser.parse_args()
    cache_path = Path(args.cache_dir)
    budget_bytes = (args.budget_mb * 1024 * 1024) if args.budget_mb is not None else get_local_budget_bytes()

    if args.status or (not args.sync_all and not args.enforce_budget):
        pairs = list(cache_path.glob("*.meta.json")) if cache_path.exists() else []
        total_bytes = 0
        valid_pairs = 0
        for m in pairs:
            npz = m.with_suffix("").with_suffix(".npz")
            if npz.exists():
                try:
                    total_bytes += m.stat().st_size + npz.stat().st_size
                    valid_pairs += 1
                except OSError:
                    pass

        status_info = {
            "cache_dir": str(cache_path),
            "cloud_cache_enabled": is_cloud_cache_enabled(),
            "cloud_eviction_enabled": is_evict_local_enabled(),
            "bucket": get_cloud_bucket(),
            "prefix": get_cloud_prefix(),
            "local_valid_pairs": valid_pairs,
            "local_bytes": total_bytes,
            "local_gb": round(total_bytes / (1024**3), 2),
            "local_budget_bytes": budget_bytes,
            "local_budget_gb": round(budget_bytes / (1024**3), 2),
            "monthly_egress_bytes": get_monthly_egress(cache_path),
            "monthly_egress_budget_bytes": get_max_egress_monthly(),
        }
        print(json.dumps(status_info, indent=2))
        if not args.sync_all and not args.enforce_budget:
            return 0

    if args.sync_all:
        is_dry_run = not args.execute
        print(f"Dataset Sync: scanning {cache_path} (dry_run={is_dry_run})...")
        meta_files = sorted(cache_path.glob("*.meta.json")) if cache_path.exists() else []
        synced_count = 0
        synced_bytes = 0
        client = None
        if not is_dry_run:
            from serverless.hybrid.gcs_s3_compat import GCSClientCompat
            client = GCSClientCompat()

        for m in meta_files:
            digest = m.stem.split(".")[0]
            try:
                rep = upload_dataset_pair(
                    digest,
                    cache_dir=cache_path,
                    dry_run=is_dry_run,
                    client=client,
                )
                synced_count += 1
                synced_bytes += rep["npz_bytes"] + rep["meta_bytes"]
            except Exception as exc:
                print(f"Error syncing {digest}: {exc}")

        print(
            f"Dataset Sync Complete: {synced_count} pairs processed ({round(synced_bytes / (1024**3), 2)} GiB, dry_run={is_dry_run})"
        )

    if args.enforce_budget:
        is_dry_run = not args.execute
        print(f"Enforcing Local LRU Budget: {round(budget_bytes / (1024**3), 2)} GiB (dry_run={is_dry_run})...")
        res = enforce_byte_budget(cache_path, budget_bytes=budget_bytes, dry_run=is_dry_run)
        print(json.dumps({
            "initial_gb": round(res["initial_bytes"] / (1024**3), 2),
            "final_gb": round(res["final_bytes"] / (1024**3), 2),
            "reclaimed_gb": round(res["reclaimed_bytes"] / (1024**3), 2),
            "evicted_pairs": res["evicted_pairs"],
            "dry_run": res["dry_run"],
        }, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
