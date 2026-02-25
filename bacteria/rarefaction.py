# bacteria/rarefaction.py
# bacteria/rarefaction.py
from __future__ import annotations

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
        Minimum total bases across samples with total_bases > 0.

    Raises
    ------
    ValueError if no valid samples or threshold <= 0.
    """
    totals: List[int] = []
    for df in sample_tables:
        t = int(total_bases_from_table(df))
        if t > 0:
            totals.append(t)

    if not totals:
        raise ValueError("No samples with total_bases > 0; cannot choose auto threshold.")

    thr = min(totals)
    if thr <= 0:
        raise ValueError("Auto threshold computed as <= 0; check inputs.")
    return thr


def _as_int_bases(df: pd.DataFrame) -> np.ndarray:
    """
    Compute integer, nonnegative bases vector suitable for multivariate_hypergeom.
    Uses compute_bases(..., rounding='floor') to avoid fractional category sizes.
    """
    bases = compute_bases(df, rounding="floor")
    arr = bases.to_numpy(dtype=np.int64)
    # clip again for safety
    arr[arr < 0] = 0
    return arr


def pseudo_rarefy_one(df: pd.DataFrame, threshold: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Pseudo-rarefy ONE sample with multivariate hypergeometric sampling (without replacement).

    Returns a copy of df with:
      - bases (int)
      - subsampled_bases (int)
      - subsampled_relative_abundance (% of threshold; float)

    Notes
    -----
    Raises ValueError if threshold > total bases (no oversampling).
    """
    if threshold <= 0:
        raise ValueError("threshold must be > 0")

    out = df.copy()
    out["tax_id"] = out["tax_id"].astype(str)

    bases = _as_int_bases(out)
    total = int(bases.sum())

    if total <= 0:
        raise ValueError("Total bases is zero; check inputs.")

    if threshold > total:
        raise ValueError(f"threshold ({threshold}) > total bases in sample ({total}).")

    # Draw one vector of integer counts summing to threshold
    draw = multivariate_hypergeom(bases, threshold).rvs(random_state=rng)
    draw = np.asarray(draw).reshape(-1)  # handle (1,k) -> (k,)

    if draw.shape[0] != bases.shape[0]:
        raise ValueError(f"Unexpected draw shape {draw.shape}; expected {(bases.shape[0],)}")

    out["bases"] = bases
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

    This implementation is intentionally simple and robust:
    - Uses a single RNG stream seeded by `seed`
    - Produces different draws across replicates deterministically

    Parameters
    ----------
    df : pd.DataFrame
        One sample table.
    threshold : int
        Rarefaction depth (bases). Must be <= total bases for this sample.
    n_reps : int
        Number of replicate draws.
    seed : int
        Seed for reproducibility.

    Returns
    -------
    list[pd.DataFrame]
        List of rarefied DataFrames (length n_reps).
    """
    if n_reps <= 0:
        raise ValueError("n_reps must be > 0")

    rng = np.random.default_rng(int(seed))
    reps: List[pd.DataFrame] = []

    for _ in range(n_reps):
        # IMPORTANT: pass the same rng object; its state advances each draw,
        # producing independent replicates.
        reps.append(pseudo_rarefy_one(df, threshold=threshold, rng=rng))

    return reps
