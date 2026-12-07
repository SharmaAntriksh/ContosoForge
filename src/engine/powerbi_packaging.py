# Assumes PBIP templates define a Power Query expression named:
#   expression ContosoFolder
# used as the root path for generated datasets.

from __future__ import annotations

import json
import re
import shutil
import ntpath
import posixpath
import time
from pathlib import Path
from typing import Optional

from src.exceptions import PackagingError
from src.utils.write_metrics import log_write_metric


PBIP_TEMPLATES_ROOT = Path("samples/powerbi/templates")

# sales.sales_output -> folder name under templates/{csv|parquet}/
_MODE_DIR = {
    "sales": "Sales PBIP",
    "sales_order": "Orders PBIP",
    "both": "Both PBIP",
}


def resolve_pbip_template_root(
    *,
    file_format: str,
    sales_output: str,
    templates_root: Path = PBIP_TEMPLATES_ROOT,
) -> Optional[Path]:
    """
    Strict resolver (no legacy fallback).

    Layout expected:
      samples/powerbi/templates/
        csv/{Sales|Orders|Sales and Orders}/...
        parquet/{Sales|Orders|Sales and Orders}/...

    Returns:
      Path to template root directory (to be copied), or None when PBIP should be skipped
      (deltaparquet).
    """
    fmt = (file_format or "").strip().lower()
    mode = (sales_output or "").strip().lower()

    # deltaparquet intentionally skips PBIP
    if fmt == "deltaparquet":
        return None

    if fmt not in {"csv", "parquet"}:
        raise ValueError(f"Unsupported file_format={file_format!r}; expected csv|parquet|deltaparquet")

    if mode not in _MODE_DIR:
        raise ValueError(f"Unsupported sales_output={sales_output!r}; expected one of {sorted(_MODE_DIR)}")

    candidate = templates_root / fmt / _MODE_DIR[mode]
    if not candidate.exists():
        raise FileNotFoundError(f"PBIP template not found: {candidate}")

    return candidate


def maybe_attach_pbip_project(
    *,
    final_folder: Path,
    file_format: str,
    sales_output: str,
    expression_name: str = "ContosoFolder",
    pbip_dst_name: Optional[str] = None,
) -> bool:
    """
    Convenience wrapper:
      - resolves PBIP template folder for (file_format, sales_output)
      - attaches it if applicable
      - returns True if PBIP attached, False if skipped (deltaparquet)
    """
    template_root = resolve_pbip_template_root(
        file_format=file_format,
        sales_output=sales_output,
    )
    if template_root is None:
        return False

    metric_started = time.perf_counter()
    attach_pbip_project(
        final_folder=final_folder,
        pbip_template_root=template_root,
        expression_name=expression_name,
        pbip_dst_name=pbip_dst_name,
    )
    pbip_dst = final_folder / (pbip_dst_name or template_root.name)
    log_write_metric(
        "pbip_packaging",
        elapsed_seconds=time.perf_counter() - metric_started,
        input_paths=[template_root],
        output_paths=[pbip_dst],
        detail=f"format={str(file_format).lower()}",
    )
    return True


def attach_pbip_project(
    final_folder: Path,
    pbip_template_root: Path,
    expression_name: str = "ContosoFolder",
    pbip_dst_name: Optional[str] = None,
):
    """
    Copies a PBIP template into the final output folder and
    rewrites the specified TMDL expression to point at final_folder.

    pbip_template_root should be the PBIP root folder (contains exactly one *.SemanticModel),
    e.g. samples/powerbi/templates/csv/Orders
    """
    # ------------------------------------------------------------
    # Copy PBIP folder into final output
    # ------------------------------------------------------------
    dst_folder_name = pbip_dst_name or pbip_template_root.name
    pbip_dst = final_folder / dst_folder_name

    if pbip_dst.exists():
        shutil.rmtree(pbip_dst)

    shutil.copytree(pbip_template_root, pbip_dst)

    # ------------------------------------------------------------
    # Locate SemanticModel folder (auto-detect)
    # ------------------------------------------------------------
    semantic_models = list(pbip_dst.glob("*.SemanticModel"))
    if len(semantic_models) != 1:
        raise PackagingError(
            f"Expected exactly one *.SemanticModel folder in PBIP, found {len(semantic_models)}"
        )

    semantic_model = semantic_models[0]
    expressions_file = semantic_model / "definition" / "expressions.tmdl"

    if not expressions_file.exists():
        raise PackagingError(
            "expressions.tmdl not found. Ensure the PBIP template defines "
            f"an expression named '{expression_name}'.\n"
            f"Expected path: {expressions_file}"
        )

    # ------------------------------------------------------------
    # Rewrite the expression
    # ------------------------------------------------------------
    _rewrite_expression(
        expressions_file=expressions_file,
        expression_name=expression_name,
        final_folder=final_folder,
    )

    # TMDLScripts is a legacy editor-export surface, not part of the active
    # semantic-model definition. Some templates contain historical machine-local
    # paths there, so never ship it in generated projects.
    for legacy_dir in semantic_model.rglob("TMDLScripts"):
        if legacy_dir.is_dir():
            shutil.rmtree(legacy_dir)

    _add_inventory_policy_columns(semantic_model, final_folder)
    _drop_absent_monthly_rates(semantic_model, final_folder)
    _assert_no_external_absolute_paths(pbip_dst, final_folder)


# Policy columns InventorySnapshot publishes beyond the base 11 unless
# inventory.publish_policy_columns is false. Templates declare only the base
# columns; these are added when the packaged data has them. Flows sum; policy
# levels do not.
_INVENTORY_POLICY_TMDL = (
    ("QuantityOrdered", "sum"),
    ("ShortageQuantity", "sum"),
    ("ReorderPointQuantity", "none"),
    ("OrderUpToQuantity", "none"),
)
_INVENTORY_LAST_TYPE = '{"DaysOutOfStock", Int64.Type}}'


def _inventory_data_columns(final_folder: Path) -> list[str]:
    """Column names of the packaged InventorySnapshot data, or [] if absent."""
    facts = final_folder / "facts"
    if not facts.is_dir():
        return []
    for entry in sorted(facts.glob("inventory_snapshot*")):
        files = [entry] if entry.is_file() else sorted(entry.rglob("*"))
        for f in files:
            if f.suffix.lower() == ".parquet":
                import pyarrow.parquet as pq
                return list(pq.read_schema(str(f)).names)
            if f.suffix.lower() == ".csv":
                with f.open(encoding="utf-8-sig") as fh:
                    return [c.strip().strip('"') for c in fh.readline().strip().split(",")]
    return []


def _add_inventory_policy_columns(semantic_model: Path, final_folder: Path) -> None:
    """Declare the inventory policy columns in Inventory.tmdl when the data has them."""
    import uuid

    present = set(_inventory_data_columns(final_folder))
    wanted = [(c, agg) for c, agg in _INVENTORY_POLICY_TMDL if c in present]
    tmdl = semantic_model / "definition" / "tables" / "Inventory.tmdl"
    if not wanted or not tmdl.is_file():
        return
    text = tmdl.read_bytes().decode("utf-8")  # keep the template's CRLF line endings
    nl = "\r\n" if "\r\n" in text else "\n"
    anchor = f"\tpartition Inventory = m{nl}"
    if anchor not in text:
        raise PackagingError(f"Cannot add inventory policy columns: no Inventory partition in {tmdl}")
    blocks = []
    for col, agg in wanted:
        if f"\tcolumn {col}{nl}" in text:
            continue
        tag = uuid.uuid5(uuid.NAMESPACE_URL, f"contosoforge/Inventory/{col}")
        blocks.append(nl.join([
            f"\tcolumn {col}", "\t\tdataType: int64", "\t\tformatString: 0",
            f"\t\tlineageTag: {tag}", f"\t\tsummarizeBy: {agg}", f"\t\tsourceColumn: {col}", "",
            "\t\tannotation SummarizationSetBy = Automatic", "", "",
        ]))
    text = text.replace(anchor, "".join(blocks) + anchor, 1)
    # CSV templates type every column explicitly; parquet carries its own types.
    if "Table.TransformColumnTypes" in text:
        if _INVENTORY_LAST_TYPE not in text:
            raise PackagingError(f"Cannot add inventory policy column types: unexpected type list in {tmdl}")
        extra = "".join(f', {{"{c}", Int64.Type}}' for c, _ in wanted if f'{{"{c}", Int64.Type}}' not in text)
        text = text.replace(_INVENTORY_LAST_TYPE, _INVENTORY_LAST_TYPE[:-1] + extra + "}", 1)
    tmdl.write_bytes(text.encode("utf-8"))


_MONTHLY_RATES_TABLE = "ExchangeRateMonthly"


def _drop_absent_monthly_rates(semantic_model: Path, final_folder: Path) -> None:
    """Remove ExchangeRateMonthly from the model when the data has no such file.

    exchange_rates.include_monthly: false publishes no monthly file, and a table
    without its source makes every refresh of the project fail.
    """
    definition = semantic_model / "definition"
    table_file = definition / "tables" / f"{_MONTHLY_RATES_TABLE}.tmdl"
    dims = final_folder / "dimensions"
    if (
        not table_file.is_file()
        or not dims.is_dir()
        or any(dims.glob("exchange_rates_monthly*"))
    ):
        return

    name = _MONTHLY_RATES_TABLE
    table_file.unlink()
    _edit_text(definition / "model.tmdl", [
        (rf"^ref table {name}\n", ""),
        (rf'"{name}",|,"{name}"(?=\])', ""),
    ])
    # A relationship is a header line and its indented properties.
    _edit_text(definition / "relationships.tmdl", [
        (rf"^relationship [^\n]*\n(?:\t[^\n]*\n)*?\t(?:from|to)Column: {name}\.[^\n]*\n(?:\t[^\n]*\n)*\n?", ""),
    ])
    # Q&A synonyms: Entities is a JSON object inside the culture file.
    for culture in (definition / "cultures").glob("*.tmdl"):
        _edit_text(culture, [(r"(?<=linguisticMetadata =\n)\t\t\t\{\n.*?^\t\t\t\}\n", _drop_linguistic_entities)])

    layout_file = semantic_model / "diagramLayout.json"
    if layout_file.is_file():
        layout = json.loads(layout_file.read_text(encoding="utf-8"))
        for diagram in layout.get("diagrams", []):
            diagram["nodes"] = [n for n in diagram.get("nodes", []) if n.get("nodeIndex") != name]
        layout_file.write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")


def _edit_text(path: Path, edits: list) -> None:
    """Apply regex edits to a text file, keeping its line endings."""
    if not path.is_file():
        return
    raw = path.read_bytes().decode("utf-8")
    text = raw.replace("\r\n", "\n")
    for pattern, repl in edits:
        text = re.sub(pattern, repl, text, flags=re.MULTILINE | re.DOTALL)
    if "\r\n" in raw:
        text = text.replace("\n", "\r\n")
    path.write_bytes(text.encode("utf-8"))


def _drop_linguistic_entities(match: re.Match) -> str:
    """Remove the monthly table from a culture's linguisticMetadata JSON."""
    metadata = json.loads(match.group(0))
    marker = f'"{_MONTHLY_RATES_TABLE}"'
    entities = metadata.get("Entities", {})
    gone = {
        key for key, entity in entities.items()
        if f'"ConceptualEntity": {marker}' in json.dumps(entity.get("Definition", {}))
    }
    metadata["Entities"] = {k: v for k, v in entities.items() if k not in gone}

    def mentions(value) -> bool:
        if isinstance(value, dict):
            return any(mentions(v) for v in value.values())
        if isinstance(value, list):
            return any(mentions(v) for v in value)
        return isinstance(value, str) and (value in gone or value == _MONTHLY_RATES_TABLE)

    if "Relationships" in metadata:
        metadata["Relationships"] = {
            k: v for k, v in metadata["Relationships"].items() if not mentions(v)
        }
    body = json.dumps(metadata, indent=2, ensure_ascii=False)
    return "".join(f"\t\t\t{line}\n" for line in body.split("\n"))


_QUOTED_ABSOLUTE_PATH = re.compile(
    r'''(?P<quote>["'])(?P<path>(?:[A-Za-z]:[\\/]|/)[^"'\r\n]*)(?P=quote)'''
)
_PATH_TEXT_SUFFIXES = {".json", ".pbip", ".pbir", ".pbism", ".tmdl"}


def _assert_no_external_absolute_paths(pbip_root: Path, final_folder: Path) -> None:
    """Reject machine-local paths outside the dataset being packaged."""
    allowed_native = str(final_folder.resolve())
    allowed_windows = ntpath.normcase(ntpath.normpath(allowed_native))
    allowed_posix = posixpath.normpath(Path(final_folder).resolve().as_posix())
    violations: list[str] = []

    for path in pbip_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in _PATH_TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for match in _QUOTED_ABSOLUTE_PATH.finditer(text):
            embedded = match.group("path").replace("\\\\", "\\")
            if re.match(r"^[A-Za-z]:[\\/]", embedded):
                candidate = ntpath.normcase(ntpath.normpath(embedded))
                allowed = (
                    candidate == allowed_windows
                    or candidate.startswith(allowed_windows.rstrip("\\/") + "\\")
                )
            else:
                candidate = posixpath.normpath(embedded)
                allowed = (
                    candidate == allowed_posix
                    or candidate.startswith(allowed_posix.rstrip("/") + "/")
                )
            if not allowed:
                violations.append(f"{path.relative_to(pbip_root)}: {embedded}")

    if violations:
        sample = "; ".join(violations[:5])
        raise PackagingError(
            "Packaged Power BI project contains an external absolute path: " + sample
        )


def _rewrite_expression(
    *,
    expressions_file: Path,
    expression_name: str,
    final_folder: Path,
):
    """
    Rewrite exactly one expression of the form:

        expression <expression_name> = "<path>"

    Replacing <path> with final_folder.
    """
    text = expressions_file.read_text(encoding="utf-8")
    new_path = str(final_folder).replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r')

    # Restrict match to a single line string literal to avoid spanning across expressions.
    pattern = rf'''
        expression\s+{re.escape(expression_name)}\s*=\s*
        "[^"\n]*"
    '''

    updated, count = re.subn(
        pattern,
        lambda _: f'expression {expression_name} = "{new_path}"',
        text,
        flags=re.IGNORECASE | re.VERBOSE,
    )

    if count != 1:
        raise PackagingError(
            f"Expected exactly one expression named '{expression_name}', found {count}"
        )

    expressions_file.write_text(updated, encoding="utf-8")
