# bacteria/rarefaction.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from scipy.stats import multivariate_hypergeom

from bacteria.templates import compute_bases


MAX_HYPERGEOM_POP = 1_000_000_000  # SciPy/numpy internal constraint in practice


def _safe_int_bases(df: pd.DataFrame) -> np.ndarray:
    """
    Return sanitized nonnegative int64 bases vector.
    Uses compute_bases() which should prefer absolute 'bases' if present.
    """
    b = compute_bases(df)
    b = pd.to_numeric(b, errors="coerce").fillna(0)
    b = b.clip(lower=0)
    # floor to int to avoid decimals
    arr = np.floor(b.to_numpy(dtype=float)).astype(np.int64)
    arr[arr < 0] = 0
    return arr


@dataclass(frozen=True)
class RarefactionScaling:
    scale_factor: int
    threshold_scaled: int
    total_scaled: int


def _choose_scaling(total: int, threshold: int) -> RarefactionScaling:
    """
    Choose integer scale so total_scaled <= MAX_HYPERGEOM_POP.
    threshold is scaled by the same factor (floor).
    """
    if total <= 0:
        raise ValueError("Total bases <= 0; cannot rarefy.")
    if threshold <= 0:
        raise ValueError("threshold must be > 0")
    if threshold > total:
        raise ValueError(f"threshold ({threshold}) > total bases ({total})")

    if total <= MAX_HYPERGEOM_POP:
        return RarefactionScaling(scale_factor=1, threshold_scaled=threshold, total_scaled=total)

    scale = int(math.ceil(total / MAX_HYPERGEOM_POP))
    total_scaled = int(total // scale)
    thr_scaled = int(threshold // scale)

    # ensure threshold_scaled is at least 1
    if thr_scaled <= 0:
        thr_scaled = 1

    # safety: cannot sample more than total_scaled
    if thr_scaled > total_scaled:
        thr_scaled = total_scaled

    return RarefactionScaling(scale_factor=scale, threshold_scaled=thr_scaled, total_scaled=total_scaled)


def pseudo_rarefy_one(df: pd.DataFrame, threshold: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Pseudorarefy ONE sample using multivariate hypergeometric (sampling without replacement).

    Important: SciPy hypergeom is unstable/invalid when total population > ~1e9.
    We automatically downscale bases (and threshold) by an integer factor when needed.
    """
    out = df.copy()
    out["tax_id"] = out["tax_id"].astype(str)

    bases = _safe_int_bases(out)
    total = int(bases.sum())
    if total <= 0:
        raise ValueError("Total bases is zero; check inputs.")

    scaling = _choose_scaling(total=total, threshold=threshold)

    if scaling.scale_factor > 1:
        # downscale counts to satisfy SciPy limit
        bases_scaled = (bases // scaling.scale_factor).astype(np.int64)

        # guard against all-zero after scaling
        if int(bases_scaled.sum()) <= 0:
            raise ValueError(
                f"All bases became 0 after scaling by {scaling.scale_factor}. "
                "This indicates extremely small counts or an upstream issue."
            )

        # If some taxa become 0 after scaling, that's OK; sampling will just ignore them.
        draw_scaled = multivariate_hypergeom(bases_scaled, scaling.threshold_scaled).rvs(random_state=rng)
        draw_scaled = np.asarray(draw_scaled).reshape(-1).astype(np.int64)

        # compute RA on the scaled draw (composition-preserving)
        out["bases"] = bases
        out["subsampled_bases"] = draw_scaled  # note: scaled units
        out["subsampled_relative_abundance"] = (out["subsampled_bases"] / float(scaling.threshold_scaled)) * 100.0

        # helpful metadata columns for transparency/debugging
        out["rarefaction_scale_factor"] = scaling.scale_factor
        out["rarefaction_threshold_used"] = scaling.threshold_scaled
        return out

    # no scaling needed
    draw = multivariate_hypergeom(bases, threshold).rvs(random_state=rng)
    draw = np.asarray(draw).reshape(-1).astype(np.int64)

    out["bases"] = bases
    out["subsampled_bases"] = draw
    out["subsampled_relative_abundance"] = (out["subsampled_bases"] / float(threshold)) * 100.0
    out["rarefaction_scale_factor"] = 1
    out["rarefaction_threshold_used"] = threshold
    return out


def pseudo_rarefy_replicates(df: pd.DataFrame, threshold: int, n_reps: int, seed: int = 1) -> List[pd.DataFrame]:
    """
    Return list of rarefied replicate DataFrames (length n_reps).
    """
    if n_reps <= 0:
        raise ValueError("n_reps must be > 0")
    rng = np.random.default_rng(seed)
    reps: List[pd.DataFrame] = []
    for _ in range(n_reps):
        reps.append(pseudo_rarefy_one(df, threshold=threshold, rng=rng))
    return reps


def choose_threshold_auto(sample_dfs: List[pd.DataFrame]) -> int:
    """
    Auto threshold = min total bases across samples (using compute_bases()).
    """
    if not sample_dfs:
        raise ValueError("No sample dataframes provided.")

    totals: List[int] = []
    for df in sample_dfs:
        b = _safe_int_bases(df)
        totals.append(int(b.sum()))

    totals = [t for t in totals if t > 0]
    if not totals:
        raise ValueError("All samples have total bases <= 0")

    return int(min(totals))
