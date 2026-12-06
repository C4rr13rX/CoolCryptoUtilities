"""HTTP entry point for the stateless Google Cloud Run function.

Cloud Run functions scale to zero. The function dispatches to the existing
small auth, hybrid-record, and read-only market handlers; persistent bytes live
in a private GCS bucket. It does not mount or pretend that GCS is a live SQLite
filesystem.
"""
from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger("serverless.gcp_entrypoint")


def hybrid_http(request):
    """Translate a Flask request into the API Gateway v2 event shape."""
    path = request.path or "/"
    if path == "/healthz":
        return ({"ok": True, "provider": os.getenv("HYBRID_STORAGE_PROVIDER", "s3")}, 200,
                {"Cache-Control": "no-store"})

    if path.startswith("/auth/"):
        from serverless.handlers.auth import lambda_handler as handler
    elif path.startswith("/hybrid/"):
        from serverless.handlers.hybrid_api import lambda_handler as handler
    elif path.startswith("/market/"):
        from serverless.handlers.market_api import lambda_handler as handler
    else:
        return ({"error": "not found"}, 404, {"Cache-Control": "no-store"})

    raw_body = request.get_data(cache=False, as_text=True) if request.data else ""
    event = {
        "version": "2.0",
        "rawPath": path,
        "headers": {str(k).lower(): str(v) for k, v in request.headers.items()},
        "queryStringParameters": request.args.to_dict(flat=True),
        "requestContext": {"http": {"method": request.method.upper(), "path": path}},
        "body": raw_body,
        "isBase64Encoded": False,
    }
    try:
        response = handler(event, None)
    except Exception:  # noqa: BLE001
        logger.exception("serverless route failed: %s %s", request.method, path)
        return ({"error": "internal error"}, 500,
                {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    status = int(response.get("statusCode", 500))
    headers = response.get("headers") or {}
    body = response.get("body", "")
    if not isinstance(body, (str, bytes)):
        body = json.dumps(body, default=str)
    return body, status, headers
