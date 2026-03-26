# bacteria/alpha.py
from __future__ import annotations

import numpy as np
import pandas as pd
from skbio.diversity.alpha import fisher_alpha, observed_otus, pielou_e, shannon, simpson

ALPHA_METRICS = {
    "shannon": shannon,
    "simpson": simpson,
    "observed_otus": observed_otus,
    "pielou_e": pielou_e,
    "fisher_alpha": fisher_alpha,  # may fail for some vectors; we guard below
}


def alpha_from_counts(counts: np.ndarray) -> dict[str, float]:
    """
    Compute alpha diversity metrics from a 1D nonnegative count vector.
    Returns metric -> float (NaN if metric fails).
    """
    counts = np.asarray(counts, dtype=float)
    counts[counts < 0] = 0.0

    if counts.sum() <= 0:
        return {k: 0.0 for k in ALPHA_METRICS.keys()}

    out: dict[str, float] = {}
    for name, func in ALPHA_METRICS.items():
        try:
            out[name] = float(func(counts))
        except Exception:
            out[name] = float("nan")
    return out


def summarize_replicates(alpha_rows: list[dict], sample_id: str) -> dict:
    """
    alpha_rows: list of dicts with metric->value for one sample across reps
    returns mean + 95% CI (empirical quantiles) per metric (NaN-aware).
    """
    df = pd.DataFrame(alpha_rows)
    out: dict[str, object] = {"sample_id": str(sample_id)}

    for col in df.columns:
        vals = pd.to_numeric(df[col], errors="coerce")
        mean = float(np.nanmean(vals.values))
        lo = float(np.nanquantile(vals.values, 0.025))
        hi = float(np.nanquantile(vals.values, 0.975))
        out[f"{col}_mean"] = mean
        out[f"{col}_ci_lower"] = lo
        out[f"{col}_ci_upper"] = hi

    return out
