"""First-start setup of a freshly cloned Ground Station.

Copies the bundled EmRL policy and ESA replay into models/ and registers the
bundled EmAD model as the active satellite model, so `EmION_GS.bat` on a fresh
clone is all the GS needs. Never overwrites what is already there.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from .paths import MODELS_DIR

BUNDLED = Path(__file__).parent / "bundled_models"
EMAD_FILE = "emad_cnn1d_m1.onnx"
EMAD_VERSION = "emad-m1-v1"


def ensure_models() -> list[str]:
    done = []
    if not BUNDLED.exists():
        return done
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("emrl_actor_k16.onnx", "emrl_tle_ft_k16.onnx", "emad_replay.npz"):
        src, dst = BUNDLED / name, MODELS_DIR / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            done.append(name)
    from . import models_registry
    if not models_registry.list_models().get("active") and (BUNDLED / EMAD_FILE).exists():
        models_registry.register((BUNDLED / EMAD_FILE).read_bytes(), EMAD_FILE,
                                 version=EMAD_VERSION,
                                 thresholds={"suspicious": 0.6, "critical": 0.85})
        done.append(f"EmAD {EMAD_VERSION} registered")
    return done
