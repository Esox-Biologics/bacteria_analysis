# bacteria/templates.py
# bacteria/templates.py
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import pandas as pd


# ============================================================
# DATA STRUCTURE
# ============================================================

@dataclass
class SampleTable:
    sample_id: str
    df: pd.DataFrame


# ============================================================
# TEMPLATES
# ============================================================

def list_sample_files(folder: str, pattern: str = "*.csv") -> list[str]:
    """
    Return sorted list of sample CSV files in a folder.
    """
    files = glob.glob(os.path.join(folder, pattern))
    files = sorted(files)
    return files


def load_sample_table(filepath: str) -> SampleTable:
    """
    Load one per-sample CSV table.
    Sample ID is derived from filename (e.g. 11.csv -> '11').
    """
    filename = os.path.basename(filepath)
    sample_id = os.path.splitext(filename)[0]

    df = pd.read_csv(filepath)

    if "tax_id" not in df.columns:
        raise ValueError(f"{filename} does not contain 'tax_id' column.")

    df["tax_id"] = df["tax_id"].astype(str)

    return SampleTable(sample_id=sample_id, df=df)


# ============================================================
# LOGICAL BLOCK 1: BASE COMPUTATION
# ============================================================

def compute_bases(df: pd.DataFrame) -> pd.Series:
    """
    Return per-row absolute bases as nonnegative integers (int64).

    Priority:
      1) If a 'bases' column exists, use it (absolute bases).
      2) Else compute: reference_length * average_depth_full_reference.
    """
    if "bases" in df.columns:
        bases = pd.to_numeric(df["bases"], errors="coerce").fillna(0.0)
    else:
        if "reference_length" not in df.columns or "average_depth_full_reference" not in df.columns:
            raise ValueError(
                "Need either 'bases' column or ('reference_length' and 'average_depth_full_reference')."
            )
        bases = (
            pd.to_numeric(df["reference_length"], errors="coerce").fillna(0.0)
            * pd.to_numeric(df["average_depth_full_reference"], errors="coerce").fillna(0.0)
        )

    bases = bases.clip(lower=0.0)

    # convert to safe integer counts
    bases_int = bases.fillna(0.0).astype("float64").apply(lambda x: int(x) if x > 0 else 0)

    return bases_int.astype("int64")

