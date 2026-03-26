# bacteria/beta_diversity_pipeline.py
from __future__ import annotations

# ============================================================
# LOGICAL BLOCK 0: Imports
# ============================================================

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from scipy.spatial.distance import pdist, squareform

from sklearn.manifold import MDS

from skbio.stats.distance import DistanceMatrix, permanova
from skbio.stats.ordination import pcoa
from skbio.diversity import beta_diversity, get_beta_diversity_metrics


# ============================================================
# LOGICAL BLOCK 1: Configuration / Types
# ============================================================

@dataclass(frozen=True)
class BetaConfig:
    metric: str
    permutations: int = 999
    nmds_max_iter: int = 4000
    nmds_n_init: int = 8
    random_state: int = 1
    label_max_points: int = 250  # prevent unreadable plots


SUPPORTED_METRICS = [
    "braycurtis",
    "jaccard",
    "canberra",
    "euclidean_hellinger",  # custom (Hellinger transform + Euclidean)
]


# ============================================================
# LOGICAL BLOCK 2: Loading and Validation
# ============================================================

def load_matrix(matrix_csv: str) -> pd.DataFrame:
    df = pd.read_csv(matrix_csv, dtype={"sample_id": str})
    if "sample_id" not in df.columns:
        raise ValueError("Matrix CSV must contain 'sample_id' column.")
    return df


def load_metadata(metadata_csv: str) -> pd.DataFrame:
    required = {"sample_id", "collection_date", "site", "pre_or_post_fish"}
    md = pd.read_csv(metadata_csv, dtype={"sample_id": str})
    missing = required - set(md.columns)
    if missing:
        raise ValueError(f"Metadata missing required columns: {sorted(missing)}")

    md["sample_id"] = md["sample_id"].astype(str)
    md["site"] = pd.to_numeric(md["site"], errors="coerce")

    md["collection_date"] = pd.to_datetime(md["collection_date"], dayfirst=True, errors="coerce")
    if md["collection_date"].isna().any():
        bad = md.loc[md["collection_date"].isna(), "sample_id"].tolist()[:10]
        raise ValueError(f"Some collection_date values could not be parsed (example sample_ids: {bad})")

    md["pre_or_post_fish"] = md["pre_or_post_fish"].astype(str)
    return md


def merge_matrix_metadata(matrix: pd.DataFrame, md: pd.DataFrame) -> pd.DataFrame:
    merged = md.merge(matrix, on="sample_id", how="inner")
    if merged.empty:
        raise ValueError("No overlap between matrix sample_id and metadata sample_id.")
    return merged


def extract_feature_matrix(merged: pd.DataFrame) -> Tuple[np.ndarray, List[str], List[str]]:
    meta_cols = {"sample_id", "collection_date", "site", "pre_or_post_fish"}
    taxa_cols = [c for c in merged.columns if c not in meta_cols]
    if not taxa_cols:
        raise ValueError("No taxa columns found in merged matrix+metadata.")
    X = merged[taxa_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ids = merged["sample_id"].astype(str).tolist()
    return X, ids, taxa_cols


# ============================================================
# LOGICAL BLOCK 3: Metric resolution + transforms + distance matrices
# ============================================================

def hellinger_transform(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    rel = X / row_sums
    return np.sqrt(rel)


def to_presence_absence(X: np.ndarray) -> np.ndarray:
    return (np.asarray(X) > 0).astype(int)


def resolve_skbio_metric_name(user_metric: str) -> str:
    user_metric = user_metric.lower()
    available = set(get_beta_diversity_metrics())
    if user_metric in available:
        return user_metric
    raise ValueError(
        f'"{user_metric}" is not an available beta diversity metric name. '
        f"Available metrics include: {sorted(list(available))[:40]}"
    )


def compute_distance_matrix(X: np.ndarray, ids: List[str], metric: str) -> DistanceMatrix:
    metric = metric.lower()

    if metric == "euclidean_hellinger":
        Xh = hellinger_transform(X)
        D = squareform(pdist(Xh, metric="euclidean"))
        return DistanceMatrix(D, ids=ids)

    if metric == "jaccard":
        Xb = to_presence_absence(X)
        sk_metric = resolve_skbio_metric_name("jaccard")
        return beta_diversity(sk_metric, Xb, ids=ids)

    sk_metric = resolve_skbio_metric_name(metric)
    return beta_diversity(sk_metric, X, ids=ids)


# ============================================================
# LOGICAL BLOCK 4: PERMANOVA ("ADONIS") summary helper
# ============================================================

def permanova_summary(dm: DistanceMatrix, groups: pd.Series, permutations: int) -> Dict[str, float]:
    groups = groups.astype(str).values
    res = permanova(dm, grouping=groups, permutations=permutations)
    pseudo_f = float(res.get("test statistic", np.nan))
    p_value = float(res.get("p-value", np.nan))
    return {"pseudo_F": pseudo_f, "p_value": p_value, "permutations": int(permutations)}


# ============================================================
# LOGICAL BLOCK 5: Ordination (NMDS + PCoA) + Ellipses + Plotting
# ============================================================

def _cov_ellipse_params(points: np.ndarray, n_std: float = 2.0) -> Optional[Tuple[float, float, float, float, float]]:
    if points.shape[0] < 3:
        return None
    cov = np.cov(points[:, 0], points[:, 1])
    if not np.isfinite(cov).all():
        return None
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 0))
    x_mean, y_mean = points[:, 0].mean(), points[:, 1].mean()
    return x_mean, y_mean, float(width), float(height), float(angle)


def add_filled_ellipse(ax, points: np.ndarray, facecolor=None, alpha: float = 0.20):
    params = _cov_ellipse_params(points)
    if params is None:
        return
    x_mean, y_mean, width, height, angle = params
    e = Ellipse(
        (x_mean, y_mean),
        width=width,
        height=height,
        angle=angle,
        fill=True,
        facecolor=facecolor,
        edgecolor=facecolor,
        alpha=alpha,
        linewidth=1.0,
    )
    ax.add_patch(e)


def plot_with_date_labels(ax, coords: np.ndarray, dates: pd.Series, max_points: int):
    n = coords.shape[0]
    if n == 0:
        return
    if n > max_points:
        step = int(np.ceil(n / max_points))
        idx = np.arange(0, n, step)
    else:
        idx = np.arange(n)
    for i in idx:
        d = pd.to_datetime(dates.iloc[i]).strftime("%Y-%m-%d")
        ax.text(coords[i, 0], coords[i, 1], d, fontsize=7, alpha=0.85)


def run_nmds(dm: DistanceMatrix, cfg: BetaConfig) -> Tuple[np.ndarray, float]:
    D = dm.data.astype(float)
    mds = MDS(
        n_components=2,
        metric=False,
        dissimilarity="precomputed",
        random_state=cfg.random_state,
        max_iter=cfg.nmds_max_iter,
        n_init=cfg.nmds_n_init,
    )
    coords = mds.fit_transform(D)
    stress = float(getattr(mds, "stress_", np.nan))
    return coords, stress


def plot_nmds(outpath: str, dm: DistanceMatrix, meta: pd.DataFrame, cfg: BetaConfig):
    coords, stress = run_nmds(dm, cfg)
    groups = meta["pre_or_post_fish"].astype(str)
    pv = permanova_summary(dm, groups, permutations=cfg.permutations)

    plt.figure(figsize=(9, 7))
    ax = plt.gca()

    for g in sorted(groups.unique()):
        idx = (groups == g).to_numpy()
        pts = coords[idx]
        sc = ax.scatter(pts[:, 0], pts[:, 1], label=str(g), s=45)
        face = sc.get_facecolors()[0] if len(sc.get_facecolors()) else None
        add_filled_ellipse(ax, pts, facecolor=face, alpha=0.20)

    plot_with_date_labels(ax, coords, meta["collection_date"], max_points=cfg.label_max_points)

    ax.set_xlabel("NMDS1")
    ax.set_ylabel("NMDS2")
    ax.set_title(
        f"NMDS ({cfg.metric})\n"
        f"Stress={stress:.4g} | PERMANOVA pseudo-F={pv['pseudo_F']:.3g}, p={pv['p_value']:.3g} (n={pv['permutations']})"
    )
    ax.legend(frameon=False)
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_pcoa(outpath: str, dm: DistanceMatrix, meta: pd.DataFrame, cfg: BetaConfig):
    ord_res = pcoa(dm)
    coords = ord_res.samples.iloc[:, :2].to_numpy(dtype=float)
    var = (ord_res.proportion_explained.iloc[:2].to_numpy(dtype=float) * 100.0)

    groups = meta["pre_or_post_fish"].astype(str)
    pv = permanova_summary(dm, groups, permutations=cfg.permutations)

    plt.figure(figsize=(9, 7))
    ax = plt.gca()

    for g in sorted(groups.unique()):
        idx = (groups == g).to_numpy()
        pts = coords[idx]
        sc = ax.scatter(pts[:, 0], pts[:, 1], label=str(g), s=45)
        face = sc.get_facecolors()[0] if len(sc.get_facecolors()) else None
        add_filled_ellipse(ax, pts, facecolor=face, alpha=0.20)

    plot_with_date_labels(ax, coords, meta["collection_date"], max_points=cfg.label_max_points)

    ax.set_xlabel(f"PCoA1 ({var[0]:.1f}%)")
    ax.set_ylabel(f"PCoA2 ({var[1]:.1f}%)")
    ax.set_title(
        f"PCoA ({cfg.metric})\n"
        f"PERMANOVA pseudo-F={pv['pseudo_F']:.3g}, p={pv['p_value']:.3g} (n={pv['permutations']})"
    )
    ax.legend(frameon=False)
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=300)
    plt.close()


# ============================================================
# LOGICAL BLOCK 6: Time-aware beta analyses (kinetics + trajectories)
# ============================================================

def collapse_by_site_group_date(X: np.ndarray, meta: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame, List[str]]:
    df = meta[["sample_id", "site", "pre_or_post_fish", "collection_date"]].copy()
    df["row_idx"] = np.arange(df.shape[0])

    rows = []
    Xc_list: List[np.ndarray] = []
    ids_c: List[str] = []

    for (site, grp, date), sub in df.groupby(["site", "pre_or_post_fish", "collection_date"]):
        idxs = sub["row_idx"].to_numpy()
        X_mean = X[idxs].mean(axis=0)
        new_id = f"site{int(site)}_{grp}_{pd.to_datetime(date).strftime('%Y%m%d')}"
        ids_c.append(new_id)
        Xc_list.append(X_mean)
        rows.append({"sample_id": new_id, "site": site, "pre_or_post_fish": grp, "collection_date": pd.to_datetime(date)})

    Xc = np.vstack(Xc_list) if Xc_list else np.zeros((0, X.shape[1]), dtype=float)
    mc = pd.DataFrame(rows)
    return Xc, mc, ids_c


def distance_to_baseline_timeseries(dm: DistanceMatrix, meta: pd.DataFrame) -> pd.DataFrame:
    meta = meta.copy()
    meta["collection_date"] = pd.to_datetime(meta["collection_date"])
    rows = []
    for (site, grp), sub in meta.groupby(["site", "pre_or_post_fish"]):
        sub = sub.sort_values("collection_date")
        if sub.shape[0] < 2:
            continue
        baseline_id = sub.iloc[0]["sample_id"]
        for _, r in sub.iterrows():
            sid = r["sample_id"]
            rows.append({
                "site": site,
                "pre_or_post_fish": grp,
                "collection_date": r["collection_date"],
                "distance": float(dm[baseline_id, sid]),
                "baseline_sample_id": baseline_id,
            })
    return pd.DataFrame(rows)


def distance_to_previous_timeseries(dm: DistanceMatrix, meta: pd.DataFrame) -> pd.DataFrame:
    meta = meta.copy()
    meta["collection_date"] = pd.to_datetime(meta["collection_date"])
    rows = []
    for (site, grp), sub in meta.groupby(["site", "pre_or_post_fish"]):
        sub = sub.sort_values("collection_date")
        if sub.shape[0] < 2:
            continue
        prev_id = sub.iloc[0]["sample_id"]
        prev_date = sub.iloc[0]["collection_date"]
        for i in range(1, sub.shape[0]):
            sid = sub.iloc[i]["sample_id"]
            cur_date = sub.iloc[i]["collection_date"]
            rows.append({
                "site": site,
                "pre_or_post_fish": grp,
                "collection_date": cur_date,
                "distance": float(dm[prev_id, sid]),
                "previous_sample_id": prev_id,
                "previous_date": prev_date,
            })
            prev_id = sid
            prev_date = cur_date
    return pd.DataFrame(rows)


def plot_kinetics(outpath: str, df: pd.DataFrame, title: str):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    d = df.copy()
    d["collection_date"] = pd.to_datetime(d["collection_date"])

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    for grp, subg in d.groupby("pre_or_post_fish"):
        # site-specific dashed
        for site, subs in subg.groupby("site"):
            subs = subs.sort_values("collection_date")
            ax.plot(subs["collection_date"], subs["distance"], linestyle="--", marker="o",
                    label=f"{grp} site {int(site)}")
        # mean across sites solid
        mean = subg.groupby("collection_date", as_index=False)["distance"].mean().sort_values("collection_date")
        ax.plot(mean["collection_date"], mean["distance"], linestyle="-", marker="o", linewidth=2.2,
                label=f"{grp} mean")

    ax.set_title(title)
    ax.set_xlabel("collection_date")
    ax.set_ylabel("distance")
    ax.legend(frameon=False)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def trajectory_stats_and_plot(outdir: str, dm: DistanceMatrix, meta: pd.DataFrame, metric: str):
    os.makedirs(outdir, exist_ok=True)
    meta = meta.copy()
    meta["collection_date"] = pd.to_datetime(meta["collection_date"])

    ord_res = pcoa(dm)
    coords2 = ord_res.samples.iloc[:, :2].copy()
    coords2["sample_id"] = coords2.index.astype(str)

    m = meta.merge(coords2, on="sample_id", how="inner")
    coord_cols = [c for c in m.columns if c.startswith("PC")]
    if len(coord_cols) < 2:
        coord_cols = [c for c in m.columns if c not in {"sample_id", "site", "pre_or_post_fish", "collection_date"}][:2]
    m = m.rename(columns={coord_cols[0]: "x", coord_cols[1]: "y"})

    stats_rows = []

    plt.figure(figsize=(9, 7))
    ax = plt.gca()

    for (site, grp), sub in m.groupby(["site", "pre_or_post_fish"]):
        sub = sub.sort_values("collection_date")
        if sub.shape[0] < 2:
            continue
        xy = sub[["x", "y"]].to_numpy(dtype=float)

        steps = np.sqrt(((xy[1:] - xy[:-1]) ** 2).sum(axis=1))
        path_len = float(np.sum(steps))
        net_disp = float(np.sqrt(((xy[-1] - xy[0]) ** 2).sum()))
        mean_step = float(np.mean(steps)) if len(steps) else 0.0

        stats_rows.append({
            "metric": metric,
            "site": site,
            "pre_or_post_fish": grp,
            "n_timepoints": int(sub.shape[0]),
            "path_length": path_len,
            "net_displacement": net_disp,
            "mean_step": mean_step,
        })

        ax.plot(xy[:, 0], xy[:, 1], marker="o", linewidth=2, label=f"{grp} site {int(site)}")
        for i in range(len(xy) - 1):
            ax.annotate("", xy=xy[i + 1], xytext=xy[i], arrowprops=dict(arrowstyle="->", alpha=0.6))

    ax.set_title(f"Temporal trajectories in PCoA space ({metric})")
    ax.set_xlabel("PCoA1")
    ax.set_ylabel("PCoA2")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"trajectory_pcoa_{metric}.png"), dpi=300)
    plt.close()

    pd.DataFrame(stats_rows).to_csv(os.path.join(outdir, f"trajectory_stats_{metric}.csv"), index=False)


# ============================================================
# LOGICAL BLOCK 7: Main runner per metric
# ============================================================

def run_beta_for_metric(metric: str, merged: pd.DataFrame, outdir: str, cfg: BetaConfig):
    metric_dir = os.path.join(outdir, "beta", metric)
    os.makedirs(metric_dir, exist_ok=True)

    X, ids, _ = extract_feature_matrix(merged)
    meta = merged[["sample_id", "collection_date", "site", "pre_or_post_fish"]].copy()
    meta["sample_id"] = meta["sample_id"].astype(str)

    dm = compute_distance_matrix(X, ids, metric)

    # 1) NMDS
    plot_nmds(os.path.join(metric_dir, f"nmds_{metric}.png"), dm, meta.reset_index(drop=True), cfg)

    # 2) PCoA
    plot_pcoa(os.path.join(metric_dir, f"pcoa_{metric}.png"), dm, meta.reset_index(drop=True), cfg)

    # Collapse replicates (1-2) for time analyses
    Xc, mc, ids_c = collapse_by_site_group_date(X, meta.reset_index(drop=True))
    if Xc.shape[0] < 3:
        return

    dm_c = compute_distance_matrix(Xc, ids_c, metric)

    # 3) Kinetics: baseline + previous
    base_df = distance_to_baseline_timeseries(dm_c, mc)
    if not base_df.empty:
        base_df.to_csv(os.path.join(metric_dir, f"kinetics_baseline_{metric}.csv"), index=False)
        plot_kinetics(os.path.join(metric_dir, f"kinetics_baseline_{metric}.png"), base_df,
                      f"Kinetics (distance to baseline) — {metric}")

    prev_df = distance_to_previous_timeseries(dm_c, mc)
    if not prev_df.empty:
        prev_df.to_csv(os.path.join(metric_dir, f"kinetics_previous_{metric}.csv"), index=False)
        plot_kinetics(os.path.join(metric_dir, f"kinetics_previous_{metric}.png"), prev_df,
                      f"Kinetics (distance to previous) — {metric}")

    # 4) Trajectories + stats
    trajectory_stats_and_plot(metric_dir, dm_c, mc, metric=metric)

# ============================================================
# LOGICAL BLOCK 7.5: Integration (for run_pipeline.py)
# ============================================================

def run_beta_pipeline(
    matrix_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    outdir: str,
    metrics: List[str] | None = None,
    permutations: int = 999,
    seed: int = 1,
    label_max_points: int = 250,
) -> None:
    """
    Programmatic entry point (used by bacteria/run_pipeline.py).

    Parameters
    ----------
    matrix_df : pd.DataFrame
        Wide matrix with 'sample_id' + taxa columns.
    metadata_df : pd.DataFrame
        Metadata with sample_id, collection_date, site, pre_or_post_fish.
    outdir : str
        Output directory.
    metrics : list[str] | None
        Metrics to run. If None, uses default supported metrics.
    permutations : int
        PERMANOVA permutations.
    seed : int
        Random seed for NMDS.
    label_max_points : int
        Max number of points to label with dates.
    """
    os.makedirs(outdir, exist_ok=True)

    if metrics is None:
        metrics = SUPPORTED_METRICS.copy()

    metrics = [m.strip().lower() for m in metrics if str(m).strip()]
    bad = [m for m in metrics if m not in SUPPORTED_METRICS]
    if bad:
        raise ValueError(f"Unsupported metrics: {bad}. Supported: {SUPPORTED_METRICS}")

    # Validate/normalize metadata using existing loader logic (without file IO)
    md = metadata_df.copy()
    required = {"sample_id", "collection_date", "site", "pre_or_post_fish"}
    missing = required - set(md.columns)
    if missing:
        raise ValueError(f"Metadata missing required columns: {sorted(missing)}")

    md["sample_id"] = md["sample_id"].astype(str)
    md["site"] = pd.to_numeric(md["site"], errors="coerce")
    md["collection_date"] = pd.to_datetime(md["collection_date"], dayfirst=True, errors="coerce")
    if md["collection_date"].isna().any():
        bad_ids = md.loc[md["collection_date"].isna(), "sample_id"].tolist()[:10]
        raise ValueError(f"Some collection_date values could not be parsed (example sample_ids: {bad_ids})")
    md["pre_or_post_fish"] = md["pre_or_post_fish"].astype(str)

    # Validate matrix
    mat = matrix_df.copy()
    if "sample_id" not in mat.columns:
        raise ValueError("Matrix must contain 'sample_id' column.")
    mat["sample_id"] = mat["sample_id"].astype(str)

    merged = merge_matrix_metadata(mat, md)

    for metric in metrics:
        cfg = BetaConfig(
            metric=metric,
            permutations=permutations,
            random_state=seed,
            label_max_points=label_max_points,
        )
        print(f"[BETA] Running metric: {metric}")
        run_beta_for_metric(metric, merged, outdir, cfg)

# ============================================================
# LOGICAL BLOCK 8
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Beta diversity analysis (ordination + time-series kinetics + trajectories)."
    )
    p.add_argument("--matrix_csv", required=True, help="Wide taxa matrix (sample_id + taxa columns).")
    p.add_argument("--metadata_csv", required=True, help="Metadata with sample_id, site, collection_date, pre_or_post_fish.")
    p.add_argument("--outdir", required=True, help="Output directory.")
    p.add_argument(
        "--metrics",
        default="braycurtis,jaccard,canberra,euclidean_hellinger",
        help=f"Comma-separated metrics. Supported: {', '.join(SUPPORTED_METRICS)}",
    )
    p.add_argument("--permutations", type=int, default=999, help="PERMANOVA permutations.")
    p.add_argument("--seed", type=int, default=1, help="Random seed for NMDS.")
    p.add_argument("--label_max_points", type=int, default=250, help="Max points to label (dates) to avoid clutter.")
    return p.parse_args()


def main():
    args = parse_args()

    metrics = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]
    bad = [m for m in metrics if m not in SUPPORTED_METRICS]
    if bad:
        raise SystemExit(f"Unsupported metrics: {bad}. Supported: {SUPPORTED_METRICS}")

    os.makedirs(args.outdir, exist_ok=True)

    matrix = load_matrix(args.matrix_csv)
    md = load_metadata(args.metadata_csv)
    merged = merge_matrix_metadata(matrix, md)

    for metric in metrics:
        cfg = BetaConfig(
            metric=metric,
            permutations=args.permutations,
            random_state=args.seed,
            label_max_points=args.label_max_points,
        )
        print(f"[BETA] Running metric: {metric}")
        run_beta_for_metric(metric, merged, args.outdir, cfg)

    print("Done.")


if __name__ == "__main__":
    main()
