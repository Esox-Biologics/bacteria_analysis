# bacteria/rarefaction.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
import pandas as pd
from scipy.stats import multivariate_hypergeom

from bacteria.templates import compute_bases, total_bases_from_table


def choose_threshold_auto(sample_tables: Iterable[pd.DataFrame]) -> int:
    """
    Auto threshold = minimum total bases across provided samples.

    Parameters
    ----------
    sample_tables : Iterable[pd.DataFrame]
        Each DataFrame must contain reference_length and average_depth_full_reference.

    Returns
    -------
    int
        Minimum total bases across samples.

    Raises
    ------
    ValueError if no valid samples or min <= 0.
    """
    totals: List[int] = []
    for df in sample_tables:
        t = total_bases_from_table(df)
        if t > 0:
            totals.append(int(t))

    if not totals:
        raise ValueError("No samples with total_bases > 0; cannot choose auto threshold.")

    thr = min(totals)
    if thr <= 0:
        raise ValueError("Auto threshold computed as <= 0; check inputs.")
    return int(thr)


def pseudo_rarefy_one(df: pd.DataFrame, threshold: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Pseudo-rarefy ONE sample with multivariate hypergeometric sampling without replacement.

    Returns a copy of df with:
      - bases (int)
      - subsampled_bases (int)
      - subsampled_relative_abundance (float, % of threshold)
    """
    if threshold <= 0:
        raise ValueError("threshold must be > 0")

    out = df.copy()
    out["tax_id"] = out["tax_id"].astype(str)

    out["bases"] = compute_bases(out, rounding="floor")
    bases = out["bases"].to_numpy(dtype=np.int64)

    total = int(bases.sum())
    if total <= 0:
        raise ValueError("Total bases is zero; check inputs.")

    if threshold > total:
        raise ValueError(f"threshold ({threshold}) > total bases in sample ({total}).")

    # Draw a single vector of counts summing to threshold
    draw = multivariate_hypergeom(bases, threshold).rvs(random_state=rng)
    draw = np.asarray(draw).reshape(-1)  # (1,k) -> (k,) if needed

    if draw.shape[0] != bases.shape[0]:
        raise ValueError(f"Unexpected draw shape {draw.shape}; expected {(bases.shape[0],)}")

    out["subsampled_bases"] = draw.astype(np.int64)
    out["subsampled_relative_abundance"] = (out["subsampled_bases"] / float(threshold)) * 100.0
    return out


def pseudo_rarefy_replicates(
    df: pd.DataFrame,
    threshold: int,
    *,
    n_reps: int,
    seed: int,
) -> List[pd.DataFrame]:
    """
    Generate multiple pseudo-rarefaction replicates for a single sample table.
    """
    if n_reps <= 0:
        raise ValueError("n_reps must be > 0")

    reps: List[pd.DataFrame] = []
    base_rng = np.random.default_rng(seed)

    # independent streams
    for _ in range(n_reps):
        rng = np.random.default_rng(base_rng.integers(0, 2**63 - 1))
        reps.append(pseudo_rarefy_one(df, threshold=threshold, rng=rng))
    return reps
