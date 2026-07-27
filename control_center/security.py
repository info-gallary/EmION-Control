"""Swarm security: shared-key HMAC signing for packets, configs and models.

Algorithm XIV requires every knowledge packet, cluster summary and model
update to be digitally signed and verified. For portability (laptop +
Raspberry Pi 5, no extra wheels) this uses HMAC-SHA256 with a swarm-wide
secret key. For production, swap `sign`/`verify` for Ed25519
(`cryptography` package) — the call sites do not change.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

from .paths import DATA_DIR

KEY_FILE = DATA_DIR / "swarm_key.txt"


def get_swarm_key() -> str:
    """Load the swarm key, generating one on first run."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if KEY_FILE.exists():
        return KEY_FILE.read_text().strip()
    key = secrets.token_hex(32)
    KEY_FILE.write_text(key)
    return key


def canonical(payload: dict) -> bytes:
    """Stable JSON serialization so signatures are reproducible."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def sign(payload: dict, key: str | None = None) -> str:
    key = key or get_swarm_key()
    return hmac.new(key.encode(), canonical(payload), hashlib.sha256).hexdigest()


def verify(payload: dict, signature: str, key: str | None = None) -> bool:
    if not signature:
        return False
    expected = sign(payload, key)
    return hmac.compare_digest(expected, signature)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def signed_envelope(kind: str, body: dict, key: str | None = None) -> dict:
    """Wrap a message body in a signed envelope with timestamp."""
    payload = {"kind": kind, "ts": time.time(), "body": body}
    payload["sig"] = sign({k: v for k, v in payload.items() if k != "sig"}, key)
    return payload


def check_envelope(env: dict, max_age_s: float = 900.0, key: str | None = None) -> bool:
    """Verify signature and freshness (stale packets are rejected, step 8)."""
    sig = env.get("sig", "")
    payload = {k: v for k, v in env.items() if k != "sig"}
    if not verify(payload, sig, key):
        return False
    return abs(time.time() - float(env.get("ts", 0))) <= max_age_s
