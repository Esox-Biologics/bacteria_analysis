# bacteria/matrices.py
from __future__ import annotations

import pandas as pd


def build_long_table(sample_id: str, df: pd.DataFrame) -> pd.DataFrame:
    """
    Requires columns: genus, species, subsampled_bases
    Returns long table: sample_id, genus, species, subsampled_bases
    """
    needed = {"genus", "species", "subsampled_bases"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for long table: {sorted(missing)}")

    out = df[["genus", "species", "subsampled_bases"]].copy()
    out["sample_id"] = str(sample_id)
    out["subsampled_bases"] = pd.to_numeric(out["subsampled_bases"], errors="coerce").fillna(0).astype(int)
    return out


def build_matrix(long_df: pd.DataFrame, level: str) -> pd.DataFrame:
    """
    level in {'species','genus'}

    Sums duplicated taxa per sample, returns wide matrix:
      columns: sample_id, <taxon1>, <taxon2>, ...
    """
    if level not in {"species", "genus"}:
        raise ValueError("level must be 'species' or 'genus'")

    if "sample_id" not in long_df.columns:
        raise ValueError("long_df must contain sample_id")

    if "subsampled_bases" not in long_df.columns:
        raise ValueError("long_df must contain subsampled_bases")

    m = (
        long_df.groupby(["sample_id", level], dropna=False)["subsampled_bases"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    return m
