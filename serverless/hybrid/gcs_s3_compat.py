"""Small S3-shaped adapter over Google Cloud Storage.

This lets the existing stateless hybrid API use private GCS objects without
rewriting its record layout. GCS generation preconditions provide atomic
create/compare-and-swap writes; no local database mirror is authoritative.
The adapter is intentionally limited to operations used by this package.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import datetime as dt
from datetime import timedelta
from typing import Any, Iterable


class _ListPage:
    def __init__(self, blobs: Iterable[Any]):
        self._blobs = blobs

    def paginate(self, *, Bucket: str, Prefix: str = ""):
        for blob in self._blobs(Bucket, Prefix):
            yield {"Contents": [{"Key": blob.name, "Size": blob.size,
                                 "ETag": blob.etag,
                                 "LastModified": blob.updated}]}


def _gcloud_cli_credentials(token: str):
    """Build refreshable, in-memory credentials from the active gcloud login."""
    from google.oauth2.credentials import Credentials

    class GcloudCliCredentials(Credentials):
        def __init__(self, initial_token: str):
            super().__init__(
                token=initial_token,
                expiry=dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
                + dt.timedelta(minutes=50),
            )

        def refresh(self, request):
            gcloud = shutil.which("gcloud") or shutil.which("gcloud.cmd")
            if not gcloud:
                raise RuntimeError("gcloud CLI is unavailable for token refresh")
            result = subprocess.run(
                [gcloud, "auth", "print-access-token"],
                check=True, capture_output=True, text=True, timeout=30,
            )
            refreshed = result.stdout.strip()
            if not refreshed:
                raise RuntimeError("gcloud returned an empty access token")
            self.token = refreshed
            self.expiry = (
                dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
                + dt.timedelta(minutes=50)
            )

    return GcloudCliCredentials(token)


class GCSClientCompat:
    """Expose the subset of the boto3 S3 client used by the hybrid package."""

    is_gcs = True

    def __init__(self, client=None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from google.cloud import storage
            # For a short local migration run, the caller may supply a
            # short-lived token obtained from the already-authenticated gcloud
            # CLI. It stays in process memory and is never written to disk.
            # Deployed Cloud Run uses its attached service-account ADC instead.
            access_token = os.getenv("GOOGLE_ACCESS_TOKEN")
            if access_token:
                self._client = storage.Client(
                    project=(os.getenv("GOOGLE_CLOUD_PROJECT")
                             or os.getenv("GCLOUD_PROJECT")),
                    credentials=_gcloud_cli_credentials(access_token),
                )
            else:
                try:
                    self._client = storage.Client()
                except Exception as exc:  # noqa: BLE001
                    from google.auth.exceptions import DefaultCredentialsError

                    if not isinstance(exc, DefaultCredentialsError):
                        raise
                    # Local Windows workflows often have an authenticated
                    # gcloud account but no persisted ADC file. Reuse that
                    # user login in memory; never create a service-account key.
                    gcloud = shutil.which("gcloud") or shutil.which("gcloud.cmd")
                    if not gcloud:
                        raise RuntimeError(
                            "Application Default Credentials are unavailable and gcloud CLI was not found"
                        ) from exc
                    result = subprocess.run(
                        [gcloud, "auth", "print-access-token"],
                        check=True, capture_output=True, text=True, timeout=30,
                    )
                    token = result.stdout.strip()
                    if not token:
                        raise RuntimeError("gcloud returned an empty access token") from exc
                    self._client = storage.Client(
                        project=(os.getenv("GOOGLE_CLOUD_PROJECT")
                                 or os.getenv("GCLOUD_PROJECT")),
                        credentials=_gcloud_cli_credentials(token),
                    )
        return self._client

    def get_object(self, *, Bucket: str, Key: str):
        blob = self.client.bucket(Bucket).blob(Key)
        blob.reload()
        # S3 get_object returns the stored representation even when
        # ContentEncoding is gzip. GCS otherwise transparently decompresses
        # this payload, breaking checksum validation and callers that
        # explicitly decompress their archived segments.
        data = blob.download_as_bytes(raw_download=True)
        return {"Body": io.BytesIO(data), "Generation": int(blob.generation),
                "ETag": blob.etag, "ContentLength": len(data),
                "ContentType": blob.content_type,
                "ContentEncoding": blob.content_encoding}

    def put_object(self, *, Bucket: str, Key: str, Body,
                   ContentType: str | None = None,
                   ContentEncoding: str | None = None,
                   IfNoneMatch: str | None = None,
                   IfGenerationMatch: int | None = None,
                   **_ignored):
        blob = self.client.bucket(Bucket).blob(Key)
        if hasattr(Body, "read"):
            Body = Body.read()
        generation = IfGenerationMatch
        if IfNoneMatch == "*":
            generation = 0
        if ContentEncoding is not None:
            blob.content_encoding = ContentEncoding
        blob.upload_from_string(
            Body,
            content_type=ContentType,
            if_generation_match=generation,
            checksum="auto",
        )
        return {"Generation": int(blob.generation), "ETag": blob.etag}

    def delete_object(self, *, Bucket: str, Key: str,
                      IfGenerationMatch: int | None = None):
        self.client.bucket(Bucket).blob(Key).delete(
            if_generation_match=IfGenerationMatch)
        return {"ResponseMetadata": {"HTTPStatusCode": 204}}

    def get_paginator(self, operation_name: str):
        if operation_name != "list_objects_v2":
            raise ValueError(f"unsupported GCS compatibility operation: {operation_name}")
        return _ListPage(lambda bucket, prefix: self.client.list_blobs(
            bucket, prefix=prefix))

    def generate_presigned_url(self, operation_name: str, *, Params: dict,
                               ExpiresIn: int = 900):
        if operation_name != "get_object":
            raise ValueError(f"unsupported signed operation: {operation_name}")
        blob = self.client.bucket(Params["Bucket"]).blob(Params["Key"])
        # Cloud Run's attached service-account credentials cannot sign bytes
        # locally. The IAM signer path uses the service identity and needs
        # signBlob permission scoped to that same identity.
        try:
            return blob.generate_signed_url(
                version="v4", expiration=timedelta(seconds=ExpiresIn), method="GET")
        except (AttributeError, TypeError, ValueError):
            import google.auth
            from google.auth.transport.requests import Request

            credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"])
            credentials.refresh(Request())
            service_account_email = getattr(credentials, "service_account_email", None)
            if not service_account_email:
                raise RuntimeError(
                    "GCS signed URLs require service-account signing credentials")
            return blob.generate_signed_url(
                version="v4", expiration=timedelta(seconds=ExpiresIn), method="GET",
                service_account_email=service_account_email,
                access_token=credentials.token,
            )
