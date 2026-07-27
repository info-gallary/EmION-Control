"""Runtime directory resolution — deployment-aware.

Works identically from a source checkout, an installed package
(uv/pip/pipx), or Docker. Runtime state (swarm key, fleet registry,
uploaded models) never lands inside site-packages.

Resolution order for the state directory:
  1. $EMION_RPI_HOME              — explicit override (Docker mounts this)
  2. the repo root                — when running from a source checkout
  3. ~/.emion-rpi                 — installed-package default
"""

from __future__ import annotations

import os
from pathlib import Path

_PKG_PARENT = Path(__file__).resolve().parent.parent


def _resolve_home() -> Path:
    env = os.environ.get("EMION_RPI_HOME")
    if env:
        base = Path(env).expanduser()
    elif (_PKG_PARENT / "pyproject.toml").exists() and \
         (_PKG_PARENT / "node_agent" / "agent.py").exists():
        base = _PKG_PARENT  # source checkout
    else:
        base = Path.home() / ".emion-rpi"
    base.mkdir(parents=True, exist_ok=True)
    return base


HOME = _resolve_home()
DATA_DIR = HOME / "data"
MODELS_DIR = HOME / "models"


def agent_source() -> Path:
    """Path to node_agent/agent.py — from the installed package or the repo."""
    try:
        import node_agent
        return Path(node_agent.__file__).resolve().parent / "agent.py"
    except ImportError:
        return _PKG_PARENT / "node_agent" / "agent.py"
