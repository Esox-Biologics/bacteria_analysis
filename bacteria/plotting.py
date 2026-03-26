# bacteria/plotting.py
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu


def mann_whitney_p(df: pd.DataFrame, y: str, group: str) -> float | None:
    if group not in df.columns or y not in df.columns:
        return None
    if df[group].nunique(dropna=True) != 2:
        return None

    gvals = list(df[group].dropna().unique())
    a = df[df[group] == gvals[0]][y].dropna()
    b = df[df[group] == gvals[1]][y].dropna()
    if len(a) == 0 or len(b) == 0:
        return None

    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def save_violin_with_points(df: pd.DataFrame, y: str, group: str, outpath: str, title: str):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    d = df.copy()
    d = d.dropna(subset=[group, y])

    plt.figure(figsize=(7, 6))
    sns.violinplot(data=d, x=group, y=y, inner=None)
    sns.stripplot(data=d, x=group, y=y, color="black", jitter=True, alpha=0.7)

    p = mann_whitney_p(d, y, group)
    if p is not None:
        plt.title(f"{title}\nMann–Whitney p={p:.3g}")
    else:
        plt.title(title)

    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def save_time_series_with_ci(
    df: pd.DataFrame,
    y_mean: str,
    y_lo: str,
    y_hi: str,
    time_col: str,
    group: str,
    outpath: str,
    title: str,
):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    d = df.copy()
    d[time_col] = pd.to_datetime(d[time_col], dayfirst=True, errors="coerce")
    d = d.dropna(subset=[time_col, y_mean, y_lo, y_hi, group])

    plt.figure(figsize=(10, 6))
    for g, sub in d.groupby(group):
        sub = sub.sort_values(time_col)
        x = sub[time_col].values
        y = sub[y_mean].values
        lo = sub[y_lo].values
        hi = sub[y_hi].values

        # must be positive distances
        yerr = [abs(y - lo), abs(hi - y)]
        plt.errorbar(x, y, yerr=yerr, fmt="o-", capsize=3, label=str(g))

    plt.title(title)
    plt.xticks(rotation=45)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()
