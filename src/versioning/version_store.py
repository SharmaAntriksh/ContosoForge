import json
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

# -----------------------------------------------------------
# Absolute versioning folder under project root
# -----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERSION_DIR = PROJECT_ROOT / "data" / "versioning"
VERSION_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------
# Helpers
# -----------------------------------------------------------
def _canonical_default(o):
    """Deterministic coercion for objects ``json`` can't serialize natively.

    Critically, sets are sorted: ``str(set)`` iteration order depends on
    PYTHONHASHSEED, so the old ``str(obj)`` fallback could hash the same
    config to different values across runs and spuriously regenerate.
    """
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=repr)
    if hasattr(o, "model_dump"):          # Pydantic models (config sub-sections)
        return o.model_dump()
    if isinstance(o, Mapping):
        return dict(o)
    return str(o)


def _compute_hash(obj) -> str:
    """Compute deterministic hash for config sections."""
    try:
        data = json.dumps(obj, sort_keys=True, default=_canonical_default).encode("utf-8")
    except TypeError:
        # Last resort: should be unreachable given the default handler above.
        data = str(obj).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def frame_content_hash(df: "pd.DataFrame", columns) -> str:
    """Order-independent digest of the given columns' actual content.

    Folds the data a downstream dimension consumes into its version key, so a
    change to any consumed *value* (not just row count / min / max, which weak
    ``_emp_key_min/max/sum``-style fingerprints missed) triggers a regeneration.

    Cheap and order-independent: pandas' vectorized row hasher produces a per-row
    ``uint64``, then a commutative (count, xor, sum) combine makes the result
    invariant to the incidental row order a parquet round-trip may introduce.
    Missing columns are skipped so a legacy frame degrades rather than raising.
    """
    present = [c for c in columns if c in df.columns]
    if not present or len(df) == 0:
        return f"empty:{len(df)}:{','.join(present)}"
    row_hashes = pd.util.hash_pandas_object(df[present], index=False).to_numpy(dtype=np.uint64)
    xor = int(np.bitwise_xor.reduce(row_hashes))
    total = int(row_hashes.sum(dtype=np.uint64))
    return f"{','.join(present)}:{len(df)}:{xor:016x}:{total:016x}"


def _version_file(name: str, folder: Path) -> Path:
    """Return the version file path for the dimension saved in *folder*.

    Each dimension folder has its own records: configs with separate folders
    would otherwise judge their files by whichever config ran last.
    """
    folder = Path(folder).resolve()
    digest = hashlib.sha256(os.path.normcase(folder).encode("utf-8")).hexdigest()[:12]
    return VERSION_DIR / f"{folder.name}-{digest}" / f"{name}.version.json"


def delete_version(name: str, folder: Path) -> bool:
    """Delete a dimension's version file. Returns True if it existed."""
    vf = _version_file(name, folder)
    if vf.exists():
        vf.unlink()
        return True
    return False


def load_version(name: str, folder: Path):
    """Load the version metadata for the dimension saved in *folder*."""
    vf = _version_file(name, folder)
    if not vf.exists():
        return None
    try:
        return json.loads(vf.read_text())
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def save_version(name: str, cfg_section, output_path: Path):
    """
    Write version metadata for the given dimension.

    Parameters:
    - name: dimension name (e.g., "geography")
    - cfg_section: resolved config section for that dimension
    - output_path: parquet file path

    We store:
    - config hash (same as before)
    - parquet mtime (useful for debugging)
    """
    vf = _version_file(name, output_path.parent)
    vf.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "config_hash": _compute_hash(cfg_section),
        "parquet_mtime": output_path.stat().st_mtime if output_path.exists() else None
    }

    vf.write_text(json.dumps(data, indent=2))


def should_regenerate(name: str, cfg_section, parquet_path: Path) -> bool:
    """
    Return True if a dimension must be regenerated.

    Conditions:
    1. Parquet missing
    2. Version file missing
    3. Config hash changed

    Callers rebuild right after a True result, so a changed hash also drops the
    old version file. Otherwise a build that stops after replacing the parquet
    would look current again once the config is changed back.
    """
    # Condition A: Parquet file missing
    if not parquet_path.exists():
        return True

    # Load old version
    old = load_version(name, parquet_path.parent)
    if old is None:
        return True

    # Compute new config hash
    new_hash = _compute_hash(cfg_section)

    # Condition C: Config changed
    if old.get("config_hash") != new_hash:
        delete_version(name, parquet_path.parent)
        return True

    return False
