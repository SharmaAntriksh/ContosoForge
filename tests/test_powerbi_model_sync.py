"""Every packaged Power BI project must match the data files beside it.

A model column or file the dataset does not have makes the whole refresh fail,
so these tests package all six templates against files with the published
columns and compare the two.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src.engine import powerbi_model_sync as sync
from src.engine.config.config_schema import AppConfig
from src.engine.powerbi_packaging import attach_pbip_project, resolve_pbip_template_root
from src.utils.static_schemas import STATIC_SCHEMAS, get_dates_schema, get_sales_schema

FACTS = {
    "BudgetMonthly", "BudgetYearly", "Complaints", "CustomerWishlists",
    "InventorySnapshot", "OrderDetail", "OrderHeader", "Returns", "Sales",
}
MODES = {"sales": {"Sales"}, "sales_order": {"OrderHeader", "OrderDetail"},
         "both": {"Sales", "OrderHeader", "OrderDetail"}}
OPTIONAL_FILES = {
    "Returns": "returns", "ReturnReason": "return_reason", "Budget": "budget_yearly",
    "BudgetMonthly": "budget_monthly", "Inventory": "inventory_snapshot",
    "Complaints": "complaints", "Wishlist": "customer_wishlists", "Plan": "plans",
    "PlanSubscription": "customer_subscriptions",
    "ExchangeRateMonthly": "exchange_rates_monthly",
    "PromotionCategoryScope": "promotion_category_scope",
}
_VALUES = {"int": 1, "number": 1.5, "text": "x", "date": pd.Timestamp("2024-01-01").date(), "time": "00:00:00"}

TEMPLATES = [(f, m) for f in ("csv", "parquet") for m in MODES]
all_templates = pytest.mark.parametrize("file_format, sales_output", TEMPLATES)


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()


def write_dataset(
    final: Path, file_format: str, sales_output: str, *, spaced=True, without=(), parts=(),
) -> None:
    """One-row files with the published columns of every table."""
    dates = AppConfig.model_validate({"dates": {"spaced_column_names": spaced}}).dates
    schemas = {**STATIC_SCHEMAS, "Sales": get_sales_schema(), "Dates": get_dates_schema(dates)}
    for name, schema in schemas.items():
        if name in {"Sales", "OrderHeader", "OrderDetail"} - MODES[sales_output] or snake(name) in without:
            continue
        row = {c: [_VALUES[sync._sql_kind(spec.sql_type.name)]] for c, spec in schema}
        folder = final / ("facts" if name in FACTS else "dimensions")
        if name in FACTS and (file_format == "csv" or name in parts):
            folder /= snake(name)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{snake(name)}.{file_format}"
        if file_format == "csv":
            pd.DataFrame(row).to_csv(path, index=False)
        else:
            pd.DataFrame(row).to_parquet(path, index=False)


def package(tmp_path, file_format, sales_output, **kwargs) -> tuple[Path, Path]:
    final = tmp_path / "run"
    write_dataset(final, file_format, sales_output, **kwargs)
    template = resolve_pbip_template_root(file_format=file_format, sales_output=sales_output)
    attach_pbip_project(final, template, pbip_dst_name="Project")
    return final, next((final / "Project").glob("*.SemanticModel"))


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def tables(model: Path) -> dict[str, str]:
    return {p.stem: read(p) for p in (model / "definition" / "tables").glob("*.tmdl")}


def model_columns(text: str) -> list[str]:
    return [sync._unquote(c) for c in re.findall(r"^\tcolumn (.+)$", text, re.MULTILINE)]


def source_columns(text: str) -> list[str]:
    return re.findall(r"^\t\tsourceColumn: (.+)$", text, re.MULTILINE)


def query_types(text: str) -> dict[str, str]:
    call = text.find("Table.TransformColumnTypes")
    return dict(sync._TYPE_PAIR.findall(text[call:])) if call >= 0 else {}


def assert_consistent(final: Path, model: Path, file_format: str) -> None:
    """Model, queries, relationships and report fields all resolve."""
    found = tables(model)
    for name, text in found.items():
        source = sync.table_source(text)
        if source is None:
            assert name.startswith("Measure"), f"{name}: unrecognised source"
            continue
        data = sync.find_data_file(final, source)
        assert data is not None, f"{name} reads a file that does not exist: {source}"
        published = list(
            pd.read_csv(data, nrows=0).columns if file_format == "csv" else pd.read_parquet(data).columns
        )
        assert sorted(source_columns(text)) == sorted(published), name
        assert sorted(model_columns(text)) == sorted(published), name
        assert text.count("\n\tpartition ") == 1
        typed = query_types(text)
        if file_format == "csv":
            assert sorted(typed) == sorted(published), name
        else:
            assert set(typed) <= set(published), name
        tags = re.findall(r"lineageTag: (\S+)", text)
        assert len(tags) == len(set(tags)), name

    definition = model / "definition"
    ends = re.findall(r"^\t(?:from|to)Column: (\w+)\.(.+)$", read(definition / "relationships.tmdl"), re.MULTILINE)
    assert ends
    for table, column in ends:
        assert sync._unquote(column) in model_columns(found[table]), (table, column)

    text = read(definition / "model.tmdl")
    assert set(re.findall(r"^ref table (\w+)", text, re.MULTILINE)) == set(found)
    expressions = read(definition / "expressions.tmdl")
    queries = set(re.findall(r"^expression (\w+)", expressions, re.MULTILINE)) | set(found)
    order = json.loads(re.search(r"PBI_QueryOrder = (.*)", text).group(1))
    assert set(order) <= queries
    used = set(re.findall(r"\b((?:Parameter|Sample_File|Transform)_\w+)", expressions + "".join(found.values())))
    assert used <= queries

    culture = read(next((definition / "cultures").glob("*.tmdl")))
    metadata = json.loads(culture[culture.index("{"):culture.rindex("}") + 1])
    for entity in metadata["Entities"].values():
        binding = entity.get("Definition", {}).get("Binding", {})
        assert binding.get("ConceptualEntity") in found.keys() | {None}

    def fields(value):
        if isinstance(value, dict):
            column = value.get("Column")
            if isinstance(column, dict) and "Property" in column:
                entity = column["Expression"]["SourceRef"].get("Entity")
                if entity:
                    yield entity, column["Property"]
            for child in value.values():
                yield from fields(child)
        elif isinstance(value, list):
            for child in value:
                yield from fields(child)

    for visual in (final / "Project").rglob("visual.json"):
        for table, column in fields(json.loads(read(visual))):
            assert column in model_columns(found[table]), (visual.parent.name, table, column)


@all_templates
@pytest.mark.parametrize("spaced", [True, False])
def test_project_matches_the_published_columns(tmp_path, file_format, sales_output, spaced):
    final, model = package(tmp_path, file_format, sales_output, spaced=spaced)
    assert_consistent(final, model, file_format)
    assert "PromotionCategoryScope" in tables(model)


@all_templates
def test_project_without_any_optional_table(tmp_path, file_format, sales_output):
    final, model = package(tmp_path, file_format, sales_output, without=set(OPTIONAL_FILES.values()))
    assert_consistent(final, model, file_format)
    assert not set(OPTIONAL_FILES) & set(tables(model))
    layout = json.loads(read(model / "diagramLayout.json"))
    assert not [n for d in layout["diagrams"] for n in d["nodes"] if n["nodeIndex"] in OPTIONAL_FILES]


@pytest.mark.parametrize("table", sorted(OPTIONAL_FILES))
def test_each_optional_table_can_be_absent_alone(tmp_path, table):
    """Queries must not share another optional table's helper query."""
    final, model = package(tmp_path, "csv", "both", without={OPTIONAL_FILES[table]})
    assert_consistent(final, model, "csv")
    assert set(OPTIONAL_FILES) - set(tables(model)) == {table}


def test_optional_tables_are_the_ones_tested():
    assert set(OPTIONAL_FILES) == set(sync.OPTIONAL_TABLES)


@pytest.mark.parametrize("sales_output", sorted(MODES))
def test_parquet_published_in_parts_is_read_from_its_folder(tmp_path, sales_output):
    """``sales.merge.enabled: false`` leaves a folder of files per fact table."""
    parts = MODES[sales_output] | {"Returns", "InventorySnapshot"}
    final, model = package(tmp_path, "parquet", sales_output, parts=parts)
    assert_consistent(final, model, "parquet")
    for name, text in tables(model).items():
        if sync.table_source(text) is None:
            continue
        in_parts = (final / sync.table_source(text)).is_dir()
        assert ("FxReadParquetFolder (" in text) == in_parts, name
        assert ("FxReadParquetFile (" in text) != in_parts, name
    expressions = read(model / "definition" / "expressions.tmdl")
    assert expressions.count("expression FxReadParquetFolder = ") == 1
    assert 'ContosoFolder & "\\" & ParquetFolderName' in expressions


def test_merged_parquet_keeps_the_template_queries(tmp_path):
    _, model = package(tmp_path, "parquet", "both")
    assert "FxReadParquetFolder" not in read(model / "definition" / "expressions.tmdl")


def test_renamed_column_keeps_its_identity(tmp_path):
    _, model = package(tmp_path, "csv", "sales")
    template = resolve_pbip_template_root(file_format="csv", sales_output="sales")
    before = read(next(template.rglob("definition/tables/Dates.tmdl")))
    tag = re.search(r"column MonthName\n.*?lineageTag: (\S+)", before, re.DOTALL).group(1)
    block = re.search(r"\tcolumn 'Month Name'\n.*?(?=\n\tcolumn)", tables(model)["Dates"], re.DOTALL).group(0)
    assert tag in block and "sourceColumn: Month Name" in block


def test_csv_types_follow_the_schema(tmp_path):
    """Text typed as a number in the query would fail the load."""
    _, model = package(tmp_path, "csv", "sales")
    found = tables(model)
    assert query_types(found["Employee"])["Phone"] == "type text"
    assert query_types(found["ProductProfile"])["IsGiftEligible"] == "type text"
    assert re.search(r"column Phone\n\t\tdataType: string", found["Employee"])
    assert query_types(found["Sales"])["NetPrice"] == "Currency.Type"


def test_csv_queries_read_utf8():
    root = Path(__file__).resolve().parents[1] / "samples/powerbi/templates/csv"
    files = [p for p in root.rglob("expressions.tmdl") if p.parent.name == "definition"]
    assert len(files) == 3
    for path in files:
        assert set(re.findall(r"Encoding ?= ?(\d+)", read(path))) == {"65001"}


def test_line_endings_are_kept(tmp_path):
    final, model = package(tmp_path, "csv", "sales", without={"returns"})
    template = resolve_pbip_template_root(file_format="csv", sales_output="sales")
    crlf = b"\r\n" in next(template.rglob("definition/tables/Dates.tmdl")).read_bytes()
    for name in ("tables/Dates.tmdl", "model.tmdl", "relationships.tmdl"):
        raw = (model / "definition" / name).read_bytes()
        assert raw.count(b"\r\n") == (raw.count(b"\n") if crlf else 0), name
