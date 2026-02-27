# bacteria/templates.py
# bacteria/rarefaction.py
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import multivariate_hypergeom

from bacteria.templates import compute_bases


def pseudo_rarefy_one(df: pd.DataFrame, threshold: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Pseudorarefy ONE sample using multivariate hypergeometric (sampling without replacement).

    Returns df with columns:
      bases, subsampled_bases, subsampled_relative_abundance
    """
    if threshold <= 0:
        raise ValueError("threshold must be > 0")

    out = df.copy()
    out["tax_id"] = out["tax_id"].astype(str)

    # IMPORTANT: use absolute bases if present, else compute
    out["bases"] = compute_bases(out)

    bases = out["bases"].to_numpy(dtype=np.int64)
    total = int(bases.sum())

    if total <= 0:
        raise ValueError("Total bases is zero/negative; check inputs.")
    if threshold > total:
        raise ValueError(f"threshold ({threshold}) > total bases in sample ({total}).")

    try:
        draw = multivariate_hypergeom(bases, threshold).rvs(random_state=rng)
    except ValueError as e:
        # provide a clearer message for debugging
        raise ValueError(
            f"{e}. Diagnostics: max_bases={int(bases.max())}, total_bases={total}, threshold={threshold}"
        )

    draw = np.asarray(draw).reshape(-1)
    if draw.shape[0] != bases.shape[0]:
        raise ValueError(f"Unexpected draw shape {draw.shape}; expected {(bases.shape[0],)}")

    out["subsampled_bases"] = draw.astype(np.int64)
    out["subsampled_relative_abundance"] = (out["subsampled_bases"] / float(threshold)) * 100.0
    return out
