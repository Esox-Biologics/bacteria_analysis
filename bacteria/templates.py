# bacteria/templates.py
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

REQUIRED_SAMPLE_COLS = {
    "tax_id",
    "reference_length",
    "average_depth_full_reference",
}


@dataclass(frozen=True)
class SampleTable:
    sample_id: str
    df: pd.DataFrame


def list_sample_files(input_folder: str, pattern: str = "*.csv") -> List[str]:
    return sorted(glob.glob(os.path.join(input_folder, pattern)))


def load_sample_table(path: str) -> SampleTable:
    sample_id = os.path.splitext(os.path.basename(path))[0]
    df = pd.read_csv(path)

    missing = REQUIRED_SAMPLE_COLS - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    # stable join type
    df["tax_id"] = df["tax_id"].astype(str)

    # numeric safety
    df["reference_length"] = pd.to_numeric(df["reference_length"], errors="coerce").fillna(0.0)
    df["average_depth_full_reference"] = pd.to_numeric(
        df["average_depth_full_reference"], errors="coerce"
    ).fillna(0.0)

    return SampleTable(sample_id=sample_id, df=df)


def compute_bases(df: pd.DataFrame, *, rounding: str = "floor") -> pd.Series:
    """
    bases = reference_length * average_depth_full_reference

    Returns NONNEGATIVE INTEGER bases (pseudo-counts) suitable for multivariate_hypergeom.
    rounding: 'floor' (recommended) or 'round'
    """
    if "reference_length" not in df.columns or "average_depth_full_reference" not in df.columns:
        raise KeyError("compute_bases requires reference_length and average_depth_full_reference columns")

    bases = (df["reference_length"] * df["average_depth_full_reference"]).astype(float)
    bases = bases.clip(lower=0.0)

    if rounding == "floor":
        bases = np.floor(bases)
    elif rounding == "round":
        bases = np.round(bases)
    else:
        raise ValueError("rounding must be 'floor' or 'round'")

    return pd.Series(bases.astype(np.int64), index=df.index)


def total_bases_from_table(df: pd.DataFrame) -> int:
    bases = compute_bases(df, rounding="floor")
    return int(bases.sum())
