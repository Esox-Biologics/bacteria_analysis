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
    Compute an integer, nonnegative bases vector suitable for multivariate_hypergeom.

    Important: returns a WRITEABLE numpy array (copy=True), because pandas may provide
    a read-only view in some environments.
    """
    bases = compute_bases(df)  # float series, already clipped nonnegative in templates.py
    # floor to ensure category sizes are integers
    bases_int = np.floor(bases.to_numpy(dtype=np.float64, copy=True)).astype(np.int64, copy=False)
    # ensure nonnegative and writeable
    arr = np.array(bases_int, dtype=np.int64, copy=True)
    # clip without in-place fancy assignment (safer)
    arr = np.maximum(arr, 0)
    return arr


def pseudo_rarefy_one(df: pd.DataFrame, threshold: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Pseudo-rarefy ONE sample with multivariate hypergeometric sampling (without replacement).

    Returns df with columns:
      - bases (int)
      - subsampled_bases (int)
      - subsampled_relative_abundance (% of threshold)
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

    draw = multivariate_hypergeom(bases, threshold).rvs(random_state=rng)
    draw = np.asarray(draw).reshape(-1)  # handle (1,k) -> (k,)

    if draw.shape[0] != bases.shape[0]:
        raise ValueError(f"Unexpected draw shape {draw.shape}; expected {(bases.shape[0],)}")

    out["bases"] = bases
    out["subsampled_bases"] = draw.astype(np.int64, copy=False)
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

    rng = np.random.default_rng(int(seed))
    reps: List[pd.DataFrame] = []

    for _ in range(n_reps):
        reps.append(pseudo_rarefy_one(df, threshold=threshold, rng=rng))

    return reps
