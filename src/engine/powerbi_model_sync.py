"""Make a packaged Power BI model describe exactly the data beside it.

The templates are written by hand, while the published columns depend on the
schema and on settings (date column groups, spaced names, inventory policy
columns, switched-off features). A column or file that the data does not have
makes every refresh fail, so packaging compares each table with its file:

* a table whose optional file was not published is removed;
* columns are added, dropped, renamed (``MonthName`` -> ``Month Name``) and
  retyped until they match the file;
* a parquet table published in parts (merging switched off) reads its folder.
"""
from __future__ import annotations

import csv
import json
import re
import uuid
from pathlib import Path
from typing import Optional

from src.exceptions import PackagingError
from src.utils.static_schemas import STATIC_SCHEMAS, get_sales_schema

# Model tables a run may legitimately lack, with the stem of their helper
# queries in the CSV templates (Sample_File_X, Transform_X_File, ...).
OPTIONAL_TABLES: dict[str, Optional[str]] = {
    "Returns": "Returns",
    "ReturnReason": None,
    "Budget": None,
    "BudgetMonthly": None,
    "Inventory": "Inventory",
    "Complaints": "Complaints",
    "Wishlist": "Wishlist",
    "Plan": None,
    "PlanSubscription": None,
    "ExchangeRateMonthly": None,
    "PromotionCategoryScope": None,
}

# Added numeric columns are not summed, except these period totals.
_SUMMED_COLUMNS = {"QuantityOrdered", "ShortageQuantity"}

# kind -> (TMDL dataTypes accepted for it, M type)
_KINDS = {
    "int": (("int64",), "Int64.Type"),
    "bool": (("boolean",), "type logical"),
    "number": (("double", "decimal"), "type number"),
    "text": (("string",), "type text"),
    "date": (("dateTime",), "type date"),
    "datetime": (("dateTime",), "type datetime"),
    "time": (("dateTime",), "type time"),
}
_M_KINDS = {m_type: kind for kind, (_, m_type) in _KINDS.items()}
_M_KINDS.update({"Currency.Type": "number", "Percentage.Type": "number"})

_FORMATS = {
    "int": ("0", []),
    "bool": ('"""TRUE"";""TRUE"";""FALSE"""', []),
    "number": (None, ['PBI_FormatHint = {"isGeneralNumber":true}']),
    "text": (None, []),
    "date": ("Short Date", ["UnderlyingDateTimeDataType = Date"]),
    "datetime": ("General Date", []),
    "time": ("Long Time", ["UnderlyingDateTimeDataType = Time"]),
}

_READ_CALL = re.compile(r'FxRead\w+\s*\(\s*"([^"]+)"(?:\s*,\s*"([^"]+)")?\s*\)')
_FOLDER_CALL = re.compile(r'Folder\.Files\s*\(\s*ContosoFolder\s*&\s*"([^"]+)"\s*\)')
# The parquet templates read one file per table. Added only when a table has parts.
_READ_PARQUET_FOLDER = """
expression FxReadParquetFolder = ```
		let
		    Source = (ParquetFolderName as text) as table =>
		    let
		        Files = Folder.Files ( ContosoFolder & "\\" & ParquetFolderName ),
		        Parts = Table.SelectRows ( Files, each [Extension] = ".parquet" ),
		        Tables = List.Transform (
		            Parts[Content],
		            each Parquet.Document ( _, [Compression = null, LegacyColumnNameEncoding = false, MaxDepth = null] )
		        )
		    in
		        Table.Combine ( Tables )
		in
		    Source
		```
	lineageTag: 5d0f6c1e-7a52-4c39-9d0b-2f6f1c7e8a43
	queryGroup: 'Parameters & Functions'

	annotation PBI_NavigationStepName = Navigation

	annotation PBI_ResultType = Function

"""

_TYPE_PAIR = re.compile(r'\{\s*"([^"]+)"\s*,\s*([^{}]+?)\s*\}')


def sync_model_with_data(semantic_model: Path, final_folder: Path) -> None:
    """Add, drop and retype tables and columns to match the packaged files."""
    definition = semantic_model / "definition"
    gone_tables: set[str] = set()
    gone_columns: set[tuple[str, str]] = set()
    has_parts = False

    for tmdl in sorted((definition / "tables").glob("*.tmdl")):
        raw = tmdl.read_bytes().decode("utf-8")
        text = raw.replace("\r\n", "\n")
        source = table_source(text)
        # Nothing of this kind was packaged at all: there is nothing to compare.
        if source is None or not (final_folder / source.parts[0]).is_dir():
            continue
        data_file = find_data_file(final_folder, source)
        if data_file is None:
            if tmdl.stem in OPTIONAL_TABLES:
                tmdl.unlink()
                gone_tables.add(tmdl.stem)
            continue
        kinds = _column_kinds(data_file, source.name)
        synced, dropped = _sync_table(text, tmdl.stem, kinds, is_csv=data_file.suffix.lower() == ".csv")
        gone_columns.update((tmdl.stem, c) for c in dropped)
        if data_file.suffix.lower() == ".parquet" and final_folder / source in data_file.parents:
            synced = re.sub(r"\bFxReadParquetFile\b", "FxReadParquetFolder", synced)
            has_parts = True
        if synced != text:
            _write(tmdl, synced, crlf="\r\n" in raw)

    if has_parts:
        _edit_text(definition / "expressions.tmdl", [(r"(?<!\n)\n*\Z", lambda _: "\n" + _READ_PARQUET_FOLDER)])
    if gone_tables:
        _drop_table_references(semantic_model, gone_tables)
    if gone_tables or gone_columns:
        _drop_synonyms(definition, gone_tables, gone_columns)


# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------

def table_source(text: str) -> Optional[Path]:
    """Dataset-relative file or folder (no extension) a table reads, if any."""
    partition = text[text.find("\n\tpartition "):]
    match = _READ_CALL.search(partition) or _FOLDER_CALL.search(partition)
    if match is None:
        return None
    parts = "\\".join(g for g in match.groups() if g).replace("\\", "/").split("/")
    return Path(*[p for p in parts if p])


def find_data_file(final_folder: Path, source: Path) -> Optional[Path]:
    """One file holding the table's columns, or None when it was not published."""
    for suffix in (".csv", ".parquet"):
        single = final_folder / source.parent / (source.name + suffix)
        if single.is_file():
            return single
    folder = final_folder / source
    if folder.is_dir():
        for suffix in (".csv", ".parquet"):
            files = sorted(folder.rglob(f"*{suffix}"))
            if files:
                return files[0]
    return None


def _column_kinds(data_file: Path, table_file: str) -> dict[str, str]:
    """Column name -> kind, in file order.

    Parquet carries its own types. CSV does not, so those come from the published
    schema, the same one the SQL scripts use.
    """
    if data_file.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        return {f.name: _arrow_kind(f.type) for f in pq.read_schema(str(data_file))}

    with data_file.open(encoding="utf-8-sig", newline="") as fh:
        header = next(csv.reader(fh), [])
    name = "".join(part.capitalize() for part in table_file.split("_"))
    schema = get_sales_schema() if name == "Sales" else STATIC_SCHEMAS.get(name, ())
    sql_kinds = {col: _sql_kind(spec.sql_type.name) for col, spec in schema}
    # Dates may be published with spaced names; the schema is PascalCase.
    return {c: sql_kinds.get(c) or sql_kinds.get(c.replace(" ", ""), "text") for c in header}


def _sql_kind(sql_type: str) -> str:
    if sql_type.endswith("INT") or sql_type == "BIT":  # CSV writes flags as 0/1
        return "int"
    if sql_type in ("DECIMAL", "FLOAT"):
        return "number"
    if sql_type in ("DATE", "TIME"):
        return sql_type.lower()
    return "datetime" if sql_type.startswith("DATETIME") else "text"


def _arrow_kind(arrow_type) -> str:
    import pyarrow.types as pt
    if pt.is_boolean(arrow_type):
        return "bool"
    if pt.is_integer(arrow_type):
        return "int"
    if pt.is_floating(arrow_type) or pt.is_decimal(arrow_type):
        return "number"
    if pt.is_date(arrow_type):
        return "date"
    if pt.is_timestamp(arrow_type):
        return "datetime"
    return "time" if pt.is_time(arrow_type) else "text"


# ---------------------------------------------------------------------------
# One table
# ---------------------------------------------------------------------------

def _sync_table(text: str, table: str, kinds: dict[str, str], *, is_csv: bool) -> tuple[str, list[str]]:
    """Return the table text matching ``kinds`` and the model columns that went."""
    objects = _split_objects(text)
    partition = next((i for i, o in enumerate(objects) if o.startswith("\tpartition ")), None)
    if partition is None:
        raise PackagingError(f"Power BI table {table} has no partition")

    squeezed = {c.replace(" ", ""): c for c in kinds}

    def published_name(name: str) -> Optional[str]:
        return name if name in kinds else squeezed.get(name.replace(" ", ""))

    objects[partition], typed = _sync_types(objects[partition], table, kinds, published_name, is_csv)

    out, seen, dropped = [], set(), []
    for i, obj in enumerate(objects):
        source = re.search(r"^\t\tsourceColumn: (.+?)\s*$", obj, re.MULTILINE)
        header = re.search(r"^\tcolumn (.+)$", obj, re.MULTILINE)
        if i == partition:
            out += [_column_block(table, c, typed.get(c, kinds[c])) for c in kinds if c not in seen]
        if source is None or header is None:
            out.append(obj)
            continue
        old, new = source.group(1), published_name(source.group(1))
        if new is None or new in seen:
            dropped.append(_unquote(header.group(1)))
            continue
        seen.add(new)
        if new != old:
            dropped.append(_unquote(header.group(1)))
            obj = obj.replace(header.group(0), f"\tcolumn {_quote(new)}", 1)
            obj = obj.replace(source.group(0), f"\t\tsourceColumn: {new}", 1)
        kind = typed.get(new, kinds[new])
        data_type = re.search(r"^\t\tdataType: (\w+)", obj, re.MULTILINE)
        if data_type is None or data_type.group(1) not in _KINDS[kind][0]:
            docs = "".join(f"{line}\n" for line in obj.split("\n") if line.startswith("\t///"))
            tag = re.search(r"^\t\tlineageTag: (\S+)", obj, re.MULTILINE)
            obj = docs + _column_block(table, new, kind, tag.group(1) if tag else None)
        out.append(obj)
    return "".join(out), dropped


def _split_objects(text: str) -> list[str]:
    """Split a table file at its first-level members; ``///`` lines stay attached."""
    objects, current = [], []
    for line in text.splitlines(keepends=True):
        starts = re.match(r"\t[^\t\s]", line) is not None
        if starts and current and not current[-1].startswith("\t///"):
            objects.append("".join(current))
            current = []
        current.append(line)
    return objects + ["".join(current)]


def _sync_types(partition, table, kinds, published_name, is_csv) -> tuple[str, dict[str, str]]:
    """Rewrite the query's type list; return it with the kinds the query sets."""
    call = partition.find("Table.TransformColumnTypes")
    if call < 0:
        if is_csv:
            raise PackagingError(f"Power BI table {table} reads CSV without setting column types")
        return partition, {}
    start = partition.index("{", call)
    depth = 0
    for end in range(start, len(partition)):
        depth += {"{": 1, "}": -1}.get(partition[end], 0)
        if depth == 0:
            break
    old = _TYPE_PAIR.findall(partition[start:end + 1])
    new: dict[str, str] = {}
    for name, m_type in old:
        column = published_name(name)
        if column is None:
            continue
        # A CSV value that does not fit its type fails the load: the schema decides.
        if is_csv and _M_KINDS.get(m_type) != kinds[column]:
            m_type = _KINDS[kinds[column]][1]
        new[column] = m_type
    if is_csv:
        for column, kind in kinds.items():
            new.setdefault(column, _KINDS[kind][1])
    if list(new.items()) != old:
        pairs = ", ".join(f'{{"{c}", {t}}}' for c, t in new.items())
        partition = partition[:start] + "{" + pairs + "}" + partition[end + 1:]
    return partition, {c: _M_KINDS[t] for c, t in new.items() if t in _M_KINDS}


def _column_block(table: str, column: str, kind: str, lineage_tag: Optional[str] = None) -> str:
    format_string, annotations = _FORMATS[kind]
    tag = lineage_tag or uuid.uuid5(uuid.NAMESPACE_URL, f"contosoforge/{table}/{column}")
    lines = [f"\tcolumn {_quote(column)}", f"\t\tdataType: {_KINDS[kind][0][0]}"]
    if format_string:
        lines.append(f"\t\tformatString: {format_string}")
    lines += [
        f"\t\tlineageTag: {tag}",
        f"\t\tsummarizeBy: {'sum' if column in _SUMMED_COLUMNS else 'none'}",
        f"\t\tsourceColumn: {column}", "",
    ]
    for annotation in ["SummarizationSetBy = Automatic", *annotations]:
        lines += [f"\t\tannotation {annotation}", ""]
    return "\n".join(lines) + "\n"


def _quote(name: str) -> str:
    return name if re.fullmatch(r"\w+", name) else "'" + name.replace("'", "''") + "'"


def _unquote(name: str) -> str:
    name = name.strip()
    return name[1:-1].replace("''", "'") if name.startswith("'") else name


# ---------------------------------------------------------------------------
# References to removed tables and columns
# ---------------------------------------------------------------------------

def _drop_table_references(semantic_model: Path, tables: set[str]) -> None:
    definition = semantic_model / "definition"
    helpers = {
        name for table in tables if (stem := OPTIONAL_TABLES[table])
        for name in (f"Parameter_{stem}", f"Sample_File_{stem}",
                     f"Transform_{stem}_File", f"Transform_Sample_{stem}")
    }
    either = "|".join(sorted(tables))

    def query_order(match: re.Match) -> str:
        names = [n for n in json.loads(match.group(2)) if n not in tables | helpers]
        return match.group(1) + json.dumps(names, separators=(",", ":"), ensure_ascii=False)

    _edit_text(definition / "model.tmdl", [
        (rf"^ref table (?:{either})\n", ""),
        (r"^(annotation PBI_QueryOrder = )(\[[^\n]*\])", query_order),
    ])
    # A relationship is a header line and its indented properties.
    _edit_text(definition / "relationships.tmdl", [
        (rf"^relationship [^\n]*\n(?:\t[^\n]*\n)*?\t(?:from|to)Column: (?:{either})\.[^\n]*\n(?:\t[^\n]*\n)*\n?", ""),
    ])
    if helpers:
        names = "|".join(sorted(helpers))
        _edit_text(definition / "expressions.tmdl", [
            (rf"^expression (?:{names}) =.*?(?=^expression |\Z)", ""),
        ])

    layout_file = semantic_model / "diagramLayout.json"
    if layout_file.is_file():
        layout = json.loads(layout_file.read_text(encoding="utf-8"))
        for diagram in layout.get("diagrams", []):
            diagram["nodes"] = [n for n in diagram.get("nodes", []) if n.get("nodeIndex") not in tables]
        layout_file.write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")


def _drop_synonyms(definition: Path, tables: set[str], columns: set[tuple[str, str]]) -> None:
    """Remove Q&A synonyms of things that went; they are JSON in the culture file."""

    def prune(match: re.Match) -> str:
        metadata = json.loads(match.group(0))
        entities = metadata.get("Entities", {})
        gone = set()
        for key, entity in entities.items():
            binding = entity.get("Definition", {}).get("Binding", {})
            table, column = binding.get("ConceptualEntity"), binding.get("ConceptualProperty")
            if table in tables or (table, column) in columns:
                gone.add(key)
        metadata["Entities"] = {k: v for k, v in entities.items() if k not in gone}

        def mentions(value) -> bool:
            if isinstance(value, dict):
                return any(mentions(v) for v in value.values())
            if isinstance(value, list):
                return any(mentions(v) for v in value)
            return isinstance(value, str) and (value in gone or value in tables)

        if "Relationships" in metadata:
            metadata["Relationships"] = {
                k: v for k, v in metadata["Relationships"].items() if not mentions(v)
            }
        body = json.dumps(metadata, indent=2, ensure_ascii=False)
        return "".join(f"\t\t\t{line}\n" for line in body.split("\n"))

    for culture in (definition / "cultures").glob("*.tmdl"):
        _edit_text(culture, [(r"(?<=linguisticMetadata =\n)\t\t\t\{\n.*?^\t\t\t\}\n", prune)])


def _edit_text(path: Path, edits: list) -> None:
    """Apply regex edits to a text file, keeping its line endings."""
    if not path.is_file():
        return
    raw = path.read_bytes().decode("utf-8")
    text = raw.replace("\r\n", "\n")
    for pattern, repl in edits:
        text = re.sub(pattern, repl, text, flags=re.MULTILINE | re.DOTALL)
    _write(path, text, crlf="\r\n" in raw)


def _write(path: Path, text: str, *, crlf: bool) -> None:
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
