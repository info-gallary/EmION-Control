"""ONNX model registry on the Ground Authority (Algorithm XIV steps 9-11).

Stores uploaded .onnx models under models/, versioned, hashed (SHA-256) and
HMAC-signed. Pushing a model sends only a signed manifest to each agent;
the agent downloads the file itself, verifies hash + signature + version,
keeps the previous model for rollback, runs a test inference, and only then
activates (step 12).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import security
from .paths import MODELS_DIR

MANIFEST_FILE = MODELS_DIR / "manifest.json"


def _load() -> dict:
    if MANIFEST_FILE.exists():
        try:
            return json.loads(MANIFEST_FILE.read_text())
        except Exception:
            pass
    return {"models": [], "active": None}


def _save(data: dict):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_FILE.write_text(json.dumps(data, indent=2))


def list_models() -> dict:
    return _load()


def register(file_bytes: bytes, filename: str, version: str | None = None,
             thresholds: dict | None = None) -> dict:
    """Store an uploaded ONNX model and create its signed manifest entry."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load()
    version = version or f"v{len(data['models']) + 1}.0"
    safe = f"{version}_{Path(filename).name}".replace(" ", "_")
    path = MODELS_DIR / safe
    path.write_bytes(file_bytes)

    sha = security.sha256_file(path)
    # thresholds ride along with the update (step 10: global update contains
    # thresholds/trust/routing/security policies)
    thresholds = thresholds or {"suspicious": 0.6, "critical": 0.85}
    entry = {
        "version": version,
        "file": safe,
        "sha256": sha,
        "size": len(file_bytes),
        "thresholds": thresholds,
        "created": time.time(),
    }
    entry["sig"] = security.sign({k: entry[k] for k in
                                  ("version", "file", "sha256", "thresholds")})
    data["models"] = [m for m in data["models"] if m["version"] != version]
    data["models"].append(entry)
    data["active"] = version
    _save(data)
    return entry


def get(version: str) -> dict | None:
    for m in _load()["models"]:
        if m["version"] == version:
            return m
    return None


def file_path(version: str) -> Path | None:
    m = get(version)
    if not m:
        return None
    p = MODELS_DIR / m["file"]
    return p if p.exists() else None


def update_manifest_for(version: str, download_base: str) -> dict | None:
    """Build the signed update message an agent receives (step 11)."""
    m = get(version)
    if not m:
        return None
    return {
        "version": m["version"],
        "sha256": m["sha256"],
        "thresholds": m["thresholds"],
        "sig": m["sig"],
        "file": m["file"],
        "url": f"{download_base}/api/models/download/{m['version']}",
    }
