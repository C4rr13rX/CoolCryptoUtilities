"""Synthetic fixture tests for GCS-backed dataset cache helper.

All tests use isolated temporary directories and in-memory mock storage.
Zero live database or cloud state is mutated.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import pytest

from serverless.hybrid.gcs_dataset_cache import (
    DEFAULT_CACHE_VERSION,
    compute_sha256,
    enforce_byte_budget,
    ensure_hydrated,
    upload_dataset_pair,
)


class MockGCSClient:
    """In-memory mock GCS client for fixture testing."""

    def __init__(self):
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.put_calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes | Any,
        ContentType: str | None = None,
        ContentEncoding: str | None = None,
        Metadata: dict[str, str] | None = None,
        **_ignored,
    ) -> dict[str, Any]:
        data = Body.read() if hasattr(Body, "read") else Body
        self.objects[(Bucket, Key)] = {
            "Body": data,
            "ContentType": ContentType,
            "ContentEncoding": ContentEncoding,
            "Metadata": Metadata or {},
        }
        self.put_calls.append({"Bucket": Bucket, "Key": Key, "Size": len(data)})
        return {"ETag": "mock-etag", "Generation": 1}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.get_calls.append({"Bucket": Bucket, "Key": Key})
        if (Bucket, Key) not in self.objects:
            raise KeyError(f"NoSuchKey: {Key} in bucket {Bucket}")
        entry = self.objects[(Bucket, Key)]
        return {
            "Body": io.BytesIO(entry["Body"]),
            "ContentType": entry["ContentType"],
            "ContentEncoding": entry["ContentEncoding"],
            "Metadata": entry["Metadata"],
        }


import numpy as np


def _create_synthetic_npz_bytes() -> bytes:
    """Create a minimal valid npz byte string containing synthetic arrays."""
    buf = io.BytesIO()
    arr = np.zeros((2, 2), dtype=np.float64)
    np.savez(buf, **{"in::features": arr, "t::target": arr})
    return buf.getvalue()


def test_disabled_mode_returns_false_without_network_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATASET_CLOUD_CACHE_ENABLED", "0")
    client = MockGCSClient()

    result = ensure_hydrated("abc123digest", tmp_path, client=client)
    assert result is False
    assert len(client.get_calls) == 0


def test_on_demand_hydration_with_manifest_and_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATASET_CLOUD_CACHE_ENABLED", "1")
    client = MockGCSClient()

    digest = "feedbeef12345678"
    npz_data = _create_synthetic_npz_bytes()
    meta_data = json.dumps({"version": DEFAULT_CACHE_VERSION, "profile": {"asset": 1.0}}).encode("utf-8")

    npz_sha256 = compute_sha256(npz_data)
    meta_sha256 = compute_sha256(meta_data)

    bucket = "test-bucket"
    prefix = "dataset_cache/v2"

    manifest_payload = json.dumps({
        "digest": digest,
        "version": DEFAULT_CACHE_VERSION,
        "npz_sha256": npz_sha256,
        "meta_sha256": meta_sha256,
    }).encode("utf-8")

    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.manifest.json", Body=manifest_payload)
    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.npz", Body=npz_data)
    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.meta.json", Body=meta_data)

    client.get_calls.clear()

    result = ensure_hydrated(digest, tmp_path, client=client, bucket=bucket, prefix=prefix)
    assert result is True

    # Verify hydrated local files
    local_npz = tmp_path / f"{digest}.npz"
    local_meta = tmp_path / f"{digest}.meta.json"

    assert local_npz.exists()
    assert local_meta.exists()
    assert compute_sha256(local_npz.read_bytes()) == npz_sha256
    assert compute_sha256(local_meta.read_bytes()) == meta_sha256

    # Fast path: second call hits local disk and skips network
    client.get_calls.clear()
    assert ensure_hydrated(digest, tmp_path, client=client, bucket=bucket, prefix=prefix) is True
    assert len(client.get_calls) == 0


def test_on_demand_hydration_with_option_b_metadata_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATASET_CLOUD_CACHE_ENABLED", "1")
    client = MockGCSClient()

    digest = "option_b_digest_888"
    npz_data = _create_synthetic_npz_bytes()
    meta_data = json.dumps({"version": DEFAULT_CACHE_VERSION, "sample_meta": {"score": 0.9}}).encode("utf-8")

    npz_sha256 = compute_sha256(npz_data)
    meta_sha256 = compute_sha256(meta_data)

    bucket = "test-bucket"
    prefix = "dataset_cache/v2"

    client.put_object(
        Bucket=bucket,
        Key=f"{prefix}/{digest}.npz",
        Body=npz_data,
        Metadata={"uncompressed-sha256": npz_sha256, "schema-version": str(DEFAULT_CACHE_VERSION)},
    )
    client.put_object(
        Bucket=bucket,
        Key=f"{prefix}/{digest}.meta.json",
        Body=meta_data,
        Metadata={"uncompressed-sha256": meta_sha256, "schema-version": str(DEFAULT_CACHE_VERSION)},
    )

    result = ensure_hydrated(digest, tmp_path, client=client, bucket=bucket, prefix=prefix)
    assert result is True
    assert (tmp_path / f"{digest}.npz").exists()
    assert (tmp_path / f"{digest}.meta.json").exists()


def test_checksum_mismatch_fails_closed_and_cleans_up_temps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATASET_CLOUD_CACHE_ENABLED", "1")
    client = MockGCSClient()

    digest = "corrupted_digest_999"
    npz_data = _create_synthetic_npz_bytes()
    meta_data = json.dumps({"version": DEFAULT_CACHE_VERSION}).encode("utf-8")

    bucket = "test-bucket"
    prefix = "dataset_cache/v2"

    # Register wrong sha256
    manifest_payload = json.dumps({
        "digest": digest,
        "version": DEFAULT_CACHE_VERSION,
        "npz_sha256": "wrong_hash_deadbeef0000000000000000000000000000000000000000000000000000",
        "meta_sha256": compute_sha256(meta_data),
    }).encode("utf-8")

    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.manifest.json", Body=manifest_payload)
    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.npz", Body=npz_data)
    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.meta.json", Body=meta_data)

    result = ensure_hydrated(digest, tmp_path, client=client, bucket=bucket, prefix=prefix)
    assert result is False
    assert not (tmp_path / f"{digest}.npz").exists()
    assert not (tmp_path / f"{digest}.meta.json").exists()

    # Verify no dangling temporary files
    assert len(list(tmp_path.glob("*.tmp*"))) == 0


def test_invalid_version_or_corrupt_zip_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATASET_CLOUD_CACHE_ENABLED", "1")
    client = MockGCSClient()

    digest = "bad_zip_digest_111"
    bucket = "test-bucket"
    prefix = "dataset_cache/v2"

    # Corrupt zip (plain text bytes instead of valid ZIP)
    corrupt_npz = b"NOT_A_VALID_ZIP_FILE"
    meta_data = json.dumps({"version": DEFAULT_CACHE_VERSION}).encode("utf-8")

    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.npz", Body=corrupt_npz)
    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.meta.json", Body=meta_data)

    result = ensure_hydrated(digest, tmp_path, client=client, bucket=bucket, prefix=prefix)
    assert result is False
    assert not (tmp_path / f"{digest}.npz").exists()


def test_rate_limiter_circuit_breaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATASET_CLOUD_CACHE_ENABLED", "1")
    monkeypatch.setenv("DATASET_MAX_HYDRATIONS_PER_HOUR", "2")
    client = MockGCSClient()

    bucket = "test-bucket"
    prefix = "dataset_cache/v2"

    for i in range(2):
        digest = f"rate_limit_digest_{i}"
        npz_data = _create_synthetic_npz_bytes()
        meta_data = json.dumps({"version": DEFAULT_CACHE_VERSION}).encode("utf-8")
        client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.npz", Body=npz_data)
        client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.meta.json", Body=meta_data)

        assert ensure_hydrated(digest, tmp_path, client=client, bucket=bucket, prefix=prefix) is True

    # Third hydration within the hour exceeds limit of 2 and is blocked
    digest3 = "rate_limit_digest_blocked"
    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest3}.npz", Body=_create_synthetic_npz_bytes())
    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest3}.meta.json", Body=json.dumps({"version": DEFAULT_CACHE_VERSION}).encode("utf-8"))

    assert ensure_hydrated(digest3, tmp_path, client=client, bucket=bucket, prefix=prefix) is False
    assert not (tmp_path / f"{digest3}.npz").exists()


def test_egress_budget_circuit_breaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATASET_CLOUD_CACHE_ENABLED", "1")
    # Set cap to 100 bytes (less than our synthetic NPZ payload of 201 bytes)
    monkeypatch.setenv("DATASET_MAX_EGRESS_BYTES_MONTHLY", "100")
    client = MockGCSClient()

    bucket = "test-bucket"
    prefix = "dataset_cache/v2"
    digest = "egress_breaker_digest"

    npz_data = _create_synthetic_npz_bytes()
    meta_data = json.dumps({"version": DEFAULT_CACHE_VERSION}).encode("utf-8")
    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.npz", Body=npz_data)
    client.put_object(Bucket=bucket, Key=f"{prefix}/{digest}.meta.json", Body=meta_data)

    assert ensure_hydrated(digest, tmp_path, client=client, bucket=bucket, prefix=prefix) is False


def test_byte_budget_lru_eviction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Create 4 synthetic pairs
    pair_size = 1000
    for i in range(4):
        p_npz = tmp_path / f"pair_{i}.npz"
        p_meta = tmp_path / f"pair_{i}.meta.json"
        p_npz.write_bytes(b"x" * 500)
        p_meta.write_bytes(json.dumps({"version": DEFAULT_CACHE_VERSION, "pad": "y" * 450}).encode("utf-8"))
        # Set access times: pair_0 is oldest, pair_3 is newest
        os.utime(p_npz, (1000 + i * 100, 1000 + i * 100))
        os.utime(p_meta, (1000 + i * 100, 1000 + i * 100))

    # Without eviction switch enabled, no files are unlinked
    monkeypatch.setenv("DATASET_CLOUD_EVICT_LOCAL_AFTER_VERIFY", "0")
    report1 = enforce_byte_budget(tmp_path, budget_bytes=1500)
    assert report1["evicted_pairs"] == 0
    assert (tmp_path / "pair_0.npz").exists()

    # Enable eviction switch: budget of 2500 bytes should evict oldest pairs (pair_0, pair_1)
    monkeypatch.setenv("DATASET_CLOUD_EVICT_LOCAL_AFTER_VERIFY", "1")
    report2 = enforce_byte_budget(tmp_path, budget_bytes=2200)
    assert report2["evicted_pairs"] >= 2
    assert not (tmp_path / "pair_0.npz").exists()
    assert not (tmp_path / "pair_1.npz").exists()
    assert (tmp_path / "pair_3.npz").exists()


def test_upload_dataset_pair_dry_run_and_execution(tmp_path: Path):
    digest = "upload_test_digest_777"
    npz_data = _create_synthetic_npz_bytes()
    meta_data = json.dumps({"version": DEFAULT_CACHE_VERSION, "profile": {}}).encode("utf-8")

    (tmp_path / f"{digest}.npz").write_bytes(npz_data)
    (tmp_path / f"{digest}.meta.json").write_bytes(meta_data)

    client = MockGCSClient()

    # Dry run makes 0 calls
    dry_report = upload_dataset_pair(digest, tmp_path, client=client, dry_run=True)
    assert dry_report["dry_run"] is True
    assert len(client.put_calls) == 0

    # Actual upload writes 3 objects
    live_report = upload_dataset_pair(digest, tmp_path, client=client, dry_run=False, include_manifest=True)
    assert live_report["dry_run"] is False
    assert len(client.put_calls) == 3
    assert len(client.objects) == 3


def test_data_loader_hydrates_on_demand_when_cloud_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify HistoricalDataLoader._load_disk_dataset integrates with cloud hydration."""
    from trading.data_loader import HistoricalDataLoader

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("DATASET_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("DATASET_DISK_CACHE", "1")
    monkeypatch.setenv("DATASET_CLOUD_CACHE_ENABLED", "1")
    monkeypatch.setenv("DATASET_CLOUD_PREFIX", "dataset_cache/v2")

    # Mock client
    mock_client = MockGCSClient()
    monkeypatch.setattr("serverless.hybrid.gcs_s3_compat.GCSClientCompat", lambda: mock_client)

    loader = HistoricalDataLoader(data_dir=tmp_path)
    cache_key = (16, 12, 8, "*", "*", (("file1.json", 123456789),))
    import hashlib
    digest = hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()

    # Place pair in mock cloud
    bucket = "ccu-hybrid-20261112"
    prefix = "dataset_cache/v2"

    npz_data = _create_synthetic_npz_bytes()
    meta_data = json.dumps({"version": DEFAULT_CACHE_VERSION, "profile": {"test": 1.23}}).encode("utf-8")

    mock_client.put_object(
        Bucket=bucket,
        Key=f"{prefix}/{digest}.npz",
        Body=npz_data,
        Metadata={"uncompressed-sha256": compute_sha256(npz_data), "schema-version": str(DEFAULT_CACHE_VERSION)},
    )
    mock_client.put_object(
        Bucket=bucket,
        Key=f"{prefix}/{digest}.meta.json",
        Body=meta_data,
        Metadata={"uncompressed-sha256": compute_sha256(meta_data), "schema-version": str(DEFAULT_CACHE_VERSION)},
    )

    # Initial state: local disk cache is empty
    local_npz = cache_dir / f"{digest}.npz"
    assert not local_npz.exists()

    # Load dataset -> triggers on-demand hydration
    result = loader._load_disk_dataset(cache_key)
    assert result is not None

    inputs, targets, profile, sample_meta = result
    assert "features" in inputs
    assert profile.get("test") == 1.23

    # Local file now exists and is verified
    assert local_npz.exists()

