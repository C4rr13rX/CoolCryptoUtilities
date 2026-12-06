from __future__ import annotations

from serverless.handlers import market_api


class _Storage:
    def __init__(self):
        self.client = object()
        self.bucket = "unit-test"
        self.stats = type("Stats", (), {"s3_gets": 0})()

    def reset_memo(self):
        pass


class _Auth:
    def __init__(self, storage):
        self.storage = storage

    def check_session(self, _token):
        return True


class _Store:
    def __init__(self, _storage):
        self.calls = []

    def read_blob(self, table, ident, *, sha256=None):
        self.calls.append((table, ident, sha256))
        return {"ok": True}


def _event(path):
    return {
        "rawPath": path,
        "httpMethod": "GET",
        "headers": {"Authorization": "Bearer test"},
    }


def test_market_api_keeps_legacy_route_and_accepts_digest_route(monkeypatch):
    storage = _Storage()
    store = _Store(storage)
    monkeypatch.setattr(market_api, "get_storage", lambda: storage)
    monkeypatch.setattr(market_api, "AuthService", _Auth)
    monkeypatch.setattr(market_api, "MarketStore", lambda _storage: store)

    legacy = market_api.lambda_handler(
        _event("/market/organism_snapshots/blob/11"), None
    )
    digest = "a" * 64
    current = market_api.lambda_handler(
        _event(f"/market/organism_snapshots/blob/11/{digest}"), None
    )

    assert legacy["statusCode"] == 200
    assert current["statusCode"] == 200
    assert store.calls == [
        ("organism_snapshots", "11", None),
        ("organism_snapshots", "11", digest),
    ]


def test_market_api_rejects_bad_digest_before_store_read(monkeypatch):
    storage = _Storage()
    store = _Store(storage)
    monkeypatch.setattr(market_api, "get_storage", lambda: storage)
    monkeypatch.setattr(market_api, "AuthService", _Auth)
    monkeypatch.setattr(market_api, "MarketStore", lambda _storage: store)

    result = market_api.lambda_handler(
        _event("/market/organism_snapshots/blob/11/not-a-digest"), None
    )

    assert result["statusCode"] == 400
    assert store.calls == []
