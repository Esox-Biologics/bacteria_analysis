# bacteria/beta_timeseries.py
from __future__ import annotations

import numpy as np
import pandas as pd
from skbio.diversity import beta_diversity


def distance_to_baseline(
    matrix: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    metric: str = "braycurtis",
    time_col: str = "collection_date",
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    For each group (e.g. site + pre_or_post_fish), choose earliest sample as baseline,
    compute distance of each sample to baseline (including baseline which is 0).

    matrix: wide table with sample_id + taxa columns
    metadata: must include sample_id + time_col + group_cols
    """
    if group_cols is None:
        group_cols = ["site", "pre_or_post_fish"]

    df = matrix.copy()
    if "sample" in df.columns and "sample_id" not in df.columns:
        df = df.rename(columns={"sample": "sample_id"})
    if "sample_id" not in df.columns:
        raise ValueError("matrix must contain sample_id column")

    df["sample_id"] = df["sample_id"].astype(str)

    md = metadata.copy()
    md["sample_id"] = md["sample_id"].astype(str)
    md[time_col] = pd.to_datetime(md[time_col], dayfirst=True, errors="coerce")

    merged = md.merge(df, on="sample_id", how="inner")
    if merged.empty:
        raise ValueError("No overlap between matrix sample IDs and metadata.")

    taxa_cols = [c for c in df.columns if c != "sample_id"]
    X = merged[taxa_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
    ids = merged["sample_id"].tolist()

    dm = beta_diversity(metric, X, ids=ids)

    rows: list[dict] = []
    for keys, g in merged.groupby(group_cols, dropna=False):
        g = g.dropna(subset=[time_col]).sort_values(time_col)
        if g.shape[0] < 2:
            continue

        baseline_id = str(g.iloc[0]["sample_id"])
        for _, r in g.iterrows():
            sid = str(r["sample_id"])
            dist = float(dm[baseline_id, sid])
            row = {
                "sample_id": sid,
                "baseline_sample_id": baseline_id,
                "distance_to_baseline": dist,
                time_col: r[time_col],
            }
            if isinstance(keys, tuple):
                for col, val in zip(group_cols, keys):
                    row[col] = val
            else:
                row[group_cols[0]] = keys
            rows.append(row)

    return pd.DataFrame(rows)
