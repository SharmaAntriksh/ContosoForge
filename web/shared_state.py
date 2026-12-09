"""
web/shared_state.py -- Shared mutable state and helpers for the web API.

All route modules import from here so that every router sees the same
config dicts, job state, and helper functions.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, ValidationError

from src.utils.promotion_rates import campaign_rate_total, set_campaign_rate_total


class ConfigUpdate(BaseModel):
    """Partial config update payload used by config and models form endpoints."""
    values: Dict[str, Any]


# ---------------------------------------------------------------------------
# Resolve repo root
# ---------------------------------------------------------------------------

def _find_repo_root() -> Path:
    d = Path(__file__).resolve().parent
    for _ in range(10):
        if (d / "main.py").exists():
            return d
        d = d.parent
    return Path.cwd()


REPO_ROOT = _find_repo_root()

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# Config normalization (reuse pipeline's normalizers)
# ---------------------------------------------------------------------------

from src.engine.config.config import drop_duplicate_pricing, load_config as _load_pipeline_config
from src.exceptions import ConfigError

# ---------------------------------------------------------------------------
# ANSI regex
# ---------------------------------------------------------------------------

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------

_config_path = REPO_ROOT / "config.yaml"
_models_path = REPO_ROOT / "models.yaml"


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------

def _load_yaml(p: Path) -> dict:
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# What loading a bad config or models file can raise. Pydantic's
# ValidationError is a ValueError; ConfigError is not.
CONFIG_LOAD_ERRORS = (
    ConfigError, yaml.YAMLError, ValueError, TypeError, KeyError, AttributeError, OSError,
)


def config_error_messages(exc: Exception) -> list[str]:
    """One readable line per problem in a config loading error."""
    if isinstance(exc, ValidationError):
        messages = []
        for err in exc.errors():
            field = ".".join(str(part) for part in err["loc"])
            text = err["msg"].removeprefix("Value error, ")
            messages.append(f"{field}: {text}" if field else text)
        return messages
    return [str(exc)]


def _base_config():
    """Load config.yaml with the same checks as a run.

    Raises ConfigError if it is invalid. There is no fallback: replacing the
    user's settings with defaults would generate a different dataset.
    """
    try:
        return _load_pipeline_config(str(_config_path))
    except CONFIG_LOAD_ERRORS as exc:
        raise ConfigError(
            f"{_config_path.name} could not be loaded. " + "; ".join(config_error_messages(exc))
        ) from exc


# ---------------------------------------------------------------------------
# Config state  (mutable module-level singletons, guarded by _cfg_lock)
# ---------------------------------------------------------------------------

_cfg_lock = threading.Lock()

# None while config.yaml is invalid; read it through require_config().
_cfg: Any = None
_cfg_disk_yaml: str = ""


def reload_config() -> None:
    """Replace the in-memory config with config.yaml. Call under ``_cfg_lock``.

    Raises ConfigError, and keeps the current config, if the file is invalid.
    """
    global _cfg, _cfg_disk_yaml
    cfg = _base_config()
    _cfg_disk_yaml = _config_path.read_text(encoding="utf-8")
    _cfg = cfg


def require_config():
    """Return the live in-memory config. Call under ``_cfg_lock``.

    If config.yaml was invalid at startup it is read again, so fixing the file
    and retrying is enough; until then this raises ConfigError (HTTP 400).
    """
    if _cfg is None:
        reload_config()
    return _cfg


try:
    reload_config()
except ConfigError as _exc:
    # Keep the server up so the browser can show what is wrong.
    logging.getLogger(__name__).error("%s", _exc)

_models_cfg: Dict[str, Any] = _load_yaml(_models_path)
_models_yaml_text: str = _models_path.read_text(encoding="utf-8") if _models_path.exists() else ""

# ---------------------------------------------------------------------------
# Preset logic
# ---------------------------------------------------------------------------

try:
    from .presets import PRESETS, apply_preset, build_presets_by_sales
except ImportError:
    PRESETS = {}
    apply_preset = None
    build_presets_by_sales = None

# ---------------------------------------------------------------------------
# Job state
# ---------------------------------------------------------------------------

_job_lock = threading.Lock()
_current_job: Optional[Dict[str, Any]] = None

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _g(d, *keys, default=None):
    """Nested dict/Mapping get (supports both plain dicts and Pydantic models)."""
    from collections.abc import Mapping
    cur = d
    for k in keys:
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(k, default)
        elif isinstance(cur, Mapping) or hasattr(cur, k):
            cur = getattr(cur, k, default)
        else:
            return default
    return cur if cur is not None else default


def _promo_total(promos) -> float:
    """Campaign promotions per year (excluding holidays and programmes)."""
    return campaign_rate_total(promos)


def _set_promotions_total(promos, total: float) -> None:
    """Scale the campaign annual rates to ``total`` per year, keeping the mix."""
    set_campaign_rate_total(promos, total)


def write_yaml_secure(path: Path, data: dict) -> None:
    """Write *data* as YAML to *path* with owner-only permissions (0o600)."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def cfg_to_dict(obj) -> dict:
    """Convert an AppConfig (or plain dict) to a plain dict for YAML serialization."""
    if hasattr(obj, "model_dump"):
        data = obj.model_dump()
        if isinstance(data.get("products"), dict):
            drop_duplicate_pricing(data["products"])
        return data
    return obj if isinstance(obj, dict) else dict(obj)


def normalize_config_yaml(parsed: dict) -> dict:
    """Run the pipeline normalizer on a parsed YAML dict, return normalized config."""
    tmp_path = None
    try:
        # mkstemp creates the file with 0o600 by default; use its fd
        # directly to avoid a close-reopen race window.
        raw_fd, tmp_path = tempfile.mkstemp(suffix=".yaml")
        with os.fdopen(raw_fd, "w", encoding="utf-8") as tmp:
            yaml.safe_dump(parsed, tmp, sort_keys=False)
        return _load_pipeline_config(tmp_path)
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def run_config_errors(cfg, models_cfg: dict, only: Optional[str] = None) -> list[str]:
    """Problems that would stop a run with these settings, or [].

    Goes through the same files and the same loader as the generation process.
    """
    from src.engine.runners.pipeline_runner import load_run_config

    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "config.yaml"
        models_path = Path(tmp) / "models.yaml"
        try:
            write_yaml_secure(cfg_path, cfg_to_dict(cfg))
            write_yaml_secure(models_path, models_cfg)
            load_run_config(str(cfg_path), str(models_path), only=only)
        except CONFIG_LOAD_ERRORS as exc:
            return config_error_messages(exc)
    return []
