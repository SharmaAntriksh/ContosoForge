from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.utils import info, skip
from src.utils.logging_utils import stage
from src.utils.output_utils import write_parquet_with_date32
from src.versioning import delete_version, save_version, should_regenerate
from src.versioning.version_store import frame_content_hash

from .contoso_loader import clean_text
from .generator import load_product_dimension
from .static_loader import _file_sha256
from .taxonomy_policy import (
    CATEGORY_POLICY_COLUMNS,
    SUBCATEGORY_POLICY_COLUMNS,
    catalog_inputs,
    enrich_category,
    enrich_subcategory,
    policy_fingerprint,
)

# Source taxonomy files are read-only inputs; the dims folder receives
# enriched copies (original columns first, policy columns appended).
CATEGORY_SOURCE = Path("data/contoso_products/product_category.parquet")
SUBCATEGORY_SOURCE = Path("data/contoso_products/product_subcategory.parquet")


def _has_policy_columns(path: Path, columns) -> bool:
    """True when an existing output already ends with the policy columns.

    Guards against a version stamp that matches while the file on disk is an
    older copy without the appended columns (the category key does not depend
    on run config, so a stamp written elsewhere could otherwise match).
    """
    try:
        names = pq.read_schema(path).names
    except (OSError, ValueError):
        return False
    return names[-len(columns):] == list(columns)


def _write_versioned(name: str, df: pd.DataFrame, path: Path, version_key: dict) -> None:
    delete_version(name, path.parent)
    write_parquet_with_date32(df, path)
    save_version(name, version_key, path)


def build_taxonomy_dimensions(output_folder: Path, products_df, profile_df, *, force: bool = False):
    """Write ProductCategory / ProductSubcategory with policy attributes.

    Category depends only on its source file and the policy constants.
    Subcategory additionally depends on the generated catalog (SKU counts and
    lead times), so it is version-keyed on those derived inputs.
    """
    for src in (CATEGORY_SOURCE, SUBCATEGORY_SOURCE):
        if not src.exists():
            raise FileNotFoundError(f"Static dimension source not found: {src}")

    fingerprint = policy_fingerprint()
    cat_path = output_folder / "product_category.parquet"
    sub_path = output_folder / "product_subcategory.parquet"

    cat_key = {"source_sha256": _file_sha256(CATEGORY_SOURCE), "policy": fingerprint}
    regen_cat = (
        force
        or should_regenerate("product_category", cat_key, cat_path)
        or not _has_policy_columns(cat_path, CATEGORY_POLICY_COLUMNS)
    )
    if regen_cat:
        df_cat = enrich_category(clean_text(pd.read_parquet(CATEGORY_SOURCE)))
        _write_versioned("product_category", df_cat, cat_path, cat_key)
        info(f"Product Category: {len(df_cat):,} rows")
    else:
        df_cat = pd.read_parquet(cat_path)

    inputs = catalog_inputs(products_df, profile_df)
    sub_key = {
        "source_sha256": _file_sha256(SUBCATEGORY_SOURCE),
        "policy": fingerprint,
        "catalog_inputs": frame_content_hash(
            inputs, ["SubcategoryKey", "CatalogProducts", "MedianLeadTimeDays"]
        ),
    }
    regen_sub = (
        force
        or should_regenerate("product_subcategory", sub_key, sub_path)
        or not _has_policy_columns(sub_path, SUBCATEGORY_POLICY_COLUMNS)
    )
    if regen_sub:
        df_sub = enrich_subcategory(clean_text(pd.read_parquet(SUBCATEGORY_SOURCE)), inputs)
        _write_versioned("product_subcategory", df_sub, sub_path, sub_key)
        info(f"Product Subcategory: {len(df_sub):,} rows")
    else:
        df_sub = pd.read_parquet(sub_path)

    if not (regen_cat or regen_sub):
        skip("Product Category / Subcategory up-to-date")
    return df_cat, df_sub, bool(regen_cat or regen_sub)


def generate_product_dimension(config, output_folder: Path):
    """
    Orchestrates the full Product dimension:
    1. Product (scalable) + ProductProfile
    2. Product Category and Product Subcategory (static sources + policy
       attributes; subcategory targets derive from the generated catalog)
    """

    with stage("Generating Products", lazy=True):
        df_prod, df_prod_profile, regen_prod = load_product_dimension(
            config, output_folder, log_skip=False,
        )
        if regen_prod:
            info(f"Products: {len(df_prod):,} rows")
            info(f"Product Profile: {len(df_prod_profile):,} rows")

        df_cat, df_sub, regen_tax = build_taxonomy_dimensions(
            output_folder, df_prod, df_prod_profile, force=regen_prod,
        )

    regenerated = regen_tax or regen_prod

    return {
        "category": df_cat,
        "subcategory": df_sub,
        "product": df_prod,
        "product_profile": df_prod_profile,
        "_regenerated": regenerated,
    }
