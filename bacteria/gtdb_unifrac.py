# bacteria/gtdb_unifrac.py
from __future__ import annotations

import argparse
import gzip
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skbio import TreeNode
from skbio.diversity.beta import weighted_unifrac, unweighted_unifrac
from skbio.stats.distance import DistanceMatrix
from skbio.stats.ordination import pcoa


# ============================================================
# LOGICAL BLOCK 1: functional templates
# ============================================================

def normalize_species_name(name: str) -> str:
    if name is None:
        return ""
    s = str(name).strip().lower().replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def extract_rank(tax: str, rank_prefix: str) -> Optional[str]:
    if not isinstance(tax, str) or not tax:
        return None
    parts = [p.strip() for p in tax.split(";") if p.strip()]
    for p in parts:
        if p.startswith(rank_prefix):
            return p[len(rank_prefix):].strip()
    return None


def safe_mkdir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def _detect_col(columns: Iterable[str], candidates: List[str]) -> Optional[str]:
    cols = list(columns)
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for cand in candidates:
        for c in cols:
            if cand.lower() in c.lower():
                return c
    return None


def resolve_tree_path(tree_path: str) -> str:
    if os.path.exists(tree_path):
        return tree_path
    alt = tree_path[:-3] if tree_path.endswith(".gz") else tree_path + ".gz"
    if os.path.exists(alt):
        return alt
    raise FileNotFoundError(
        f"GTDB tree not found: {tree_path}\nAlso checked: {alt}\n"
        f"Tip: you likely have '...tree.gz' and should pass that."
    )


# ---- NEW: canonicalise GTDB IDs ----

_GTDB_TIP_RE = re.compile(r"^(RS|GB)[ _](GCF|GCA)[ _]([0-9]+\.[0-9]+)$")

def canonical_gtdb_tip(name: str) -> str:
    """
    Convert:
      'RS GCF 016650635.1' -> 'RS_GCF_016650635.1'
      'GB GCA 900580865.1' -> 'GB_GCA_900580865.1'
    If already canonical, return as-is.
    """
    if not isinstance(name, str):
        return ""
    s = name.strip()
    s = re.sub(r"\s+", " ", s)  # collapse spaces
    s = s.replace(" ", "_")     # spaces -> underscores
    # also normalize accidental double underscores
    s = re.sub(r"_+", "_", s)

    m = _GTDB_TIP_RE.match(s.replace("__", "_"))
    if m:
        return f"{m.group(1)}_{m.group(2)}_{m.group(3)}"
    return s


def canonicalise_tree_tip_names(tree: TreeNode) -> TreeNode:
    """
    Mutate the tree tip names into canonical underscore form.
    """
    for tip in tree.tips():
        if tip.name is None:
            continue
        tip.name = canonical_gtdb_tip(tip.name)
    return tree


# ============================================================
# LOGICAL BLOCK 2: Load GTDB metadata and build mapping
# ============================================================

@dataclass(frozen=True)
class GtdbMappingResult:
    mapping: Dict[str, str]  # normalized NCBI species -> GTDB representative genome id (tip)
    n_rows_scanned: int
    n_species_mapped: int


def build_ncbi_species_to_gtdb_rep_mapping(
    gtdb_metadata_tsv_gz: str,
    chunk_size: int = 250_000,
) -> GtdbMappingResult:
    if not os.path.exists(gtdb_metadata_tsv_gz):
        raise FileNotFoundError(f"GTDB metadata not found: {gtdb_metadata_tsv_gz}")

    header = pd.read_csv(gtdb_metadata_tsv_gz, sep="\t", nrows=0, compression="gzip")
    cols = list(header.columns)

    ncbi_tax_col = _detect_col(cols, ["ncbi_taxonomy", "ncbi_lineage", "ncbi taxonomy", "ncbi lineage"])
    rep_col = _detect_col(cols, ["gtdb_genome_representative", "gtdb_genome_rep", "gtdb representative"])
    acc_col = _detect_col(cols, ["accession", "genome", "genome_id"])

    if ncbi_tax_col is None:
        raise KeyError(f"Could not find an NCBI taxonomy column. Columns start: {cols[:30]}")
    if rep_col is None and acc_col is None:
        raise KeyError(f"Could not find rep or accession column. Columns start: {cols[:30]}")

    usecols = [c for c in [ncbi_tax_col, rep_col, acc_col] if c is not None]
    mapping: Dict[str, str] = {}
    scanned = 0

    for chunk in pd.read_csv(
        gtdb_metadata_tsv_gz,
        sep="\t",
        compression="gzip",
        usecols=usecols,
        chunksize=chunk_size,
        low_memory=True,
        dtype=str,
    ):
        scanned += len(chunk)

        ncbi_tax = chunk[ncbi_tax_col].fillna("")
        reps = chunk[rep_col].fillna("") if rep_col is not None else pd.Series([""] * len(chunk))
        acc = chunk[acc_col].fillna("") if acc_col is not None else pd.Series([""] * len(chunk))

        for t, r, a in zip(ncbi_tax.tolist(), reps.tolist(), acc.tolist()):
            sp = extract_rank(t, "s__")
            if not sp:
                continue
            sp_norm = normalize_species_name(sp)

            tip_raw = (r or a).strip()
            if not tip_raw:
                continue

            tip = canonical_gtdb_tip(tip_raw)

            if sp_norm not in mapping:
                mapping[sp_norm] = tip

    return GtdbMappingResult(mapping=mapping, n_rows_scanned=scanned, n_species_mapped=len(mapping))


# ============================================================
# LOGICAL BLOCK 3: Map species matrix to GTDB rep IDs
# ============================================================

@dataclass(frozen=True)
class MatrixMappingReport:
    n_input_features: int
    n_mapped_features: int
    n_unmapped_features: int
    bases_total: float
    bases_mapped: float
    fraction_bases_mapped: float


def map_species_matrix_to_gtdb_tips(
    species_matrix: pd.DataFrame,
    ncbi_species_to_tip: Dict[str, str],
) -> Tuple[pd.DataFrame, MatrixMappingReport, pd.DataFrame]:
    if "sample_id" not in species_matrix.columns:
        raise ValueError("species_matrix must include sample_id column")

    taxa_cols = [c for c in species_matrix.columns if c != "sample_id"]
    n_input = len(taxa_cols)

    col_map: Dict[str, str] = {}
    unmapped: List[str] = []
    for c in taxa_cols:
        tip = ncbi_species_to_tip.get(normalize_species_name(c))
        if tip:
            col_map[c] = canonical_gtdb_tip(tip)
        else:
            unmapped.append(c)

    df = species_matrix.copy()
    for c in taxa_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    bases_total = float(df[taxa_cols].sum().sum())
    mapped_cols = list(col_map.keys())
    bases_mapped = float(df[mapped_cols].sum().sum()) if mapped_cols else 0.0

    out = pd.DataFrame({"sample_id": df["sample_id"].astype(str)})

    if mapped_cols:
        tip_to_cols: Dict[str, List[str]] = {}
        for src, tip in col_map.items():
            tip_to_cols.setdefault(tip, []).append(src)
        for tip, cols in tip_to_cols.items():
            out[tip] = df[cols].sum(axis=1)

    zero_cols = [c for c in out.columns if c != "sample_id" and float(out[c].sum()) == 0.0]
    if zero_cols:
        out = out.drop(columns=zero_cols)

    report = MatrixMappingReport(
        n_input_features=n_input,
        n_mapped_features=len(mapped_cols),
        n_unmapped_features=len(unmapped),
        bases_total=bases_total,
        bases_mapped=bases_mapped,
        fraction_bases_mapped=(bases_mapped / bases_total) if bases_total > 0 else 0.0,
    )

    unmapped_df = pd.DataFrame({"unmapped_species_column": unmapped})
    return out, report, unmapped_df


# ============================================================
# LOGICAL BLOCK 4: Load tree and ensure rooted (supports .gz)
# ============================================================

def load_gtdb_tree(tree_path: str) -> TreeNode:
    tree_path = resolve_tree_path(tree_path)

    # load .gz safely
    if tree_path.endswith(".gz"):
        with gzip.open(tree_path, "rt") as fh:
            newick = fh.read()
        tree = TreeNode.read([newick])
    else:
        tree = TreeNode.read(tree_path)

    # IMPORTANT: tree tips in your file are "RS GCF ..." (spaces). Canonicalise.
    tree = canonicalise_tree_tip_names(tree)

    # root at midpoint
    try:
        tree = tree.root_at_midpoint()
    except Exception:
        pass

    return tree


# ============================================================
# LOGICAL BLOCK 5: Compute UniFrac distance matrices
# ============================================================

def _pairwise_unifrac_dm(
    X: np.ndarray,
    ids: List[str],
    taxa: List[str],
    tree: TreeNode,
    weighted: bool,
) -> DistanceMatrix:
    n = X.shape[0]
    D = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            if weighted:
                d = weighted_unifrac(X[i], X[j], taxa=taxa, tree=tree)
            else:
                d = unweighted_unifrac(X[i], X[j], taxa=taxa, tree=tree)
            D[i, j] = float(d)
            D[j, i] = float(d)

    return DistanceMatrix(D, ids=ids)


def compute_unifrac(gtdb_matrix: pd.DataFrame, tree: TreeNode, weighted: bool = True) -> DistanceMatrix:
    if "sample_id" not in gtdb_matrix.columns:
        raise ValueError("gtdb_matrix must include sample_id")

    ids = gtdb_matrix["sample_id"].astype(str).tolist()
    taxa = [c for c in gtdb_matrix.columns if c != "sample_id"]
    if not taxa:
        raise ValueError("No taxa (GTDB tip) columns found after mapping.")

    # Canonicalise matrix taxa too (just in case)
    rename = {t: canonical_gtdb_tip(t) for t in taxa}
    gtdb_matrix = gtdb_matrix.rename(columns=rename)
    taxa = [c for c in gtdb_matrix.columns if c != "sample_id"]

    tip_names = {t.name for t in tree.tips() if t.name is not None}
    keep = [t for t in taxa if t in tip_names]
    dropped = [t for t in taxa if t not in tip_names]
    if dropped:
        gtdb_matrix = gtdb_matrix.drop(columns=dropped)
        taxa = keep

    if not taxa:
        raise ValueError(
            "After matching against tree tips, no taxa remain.\n"
            "This means the GTDB IDs in your matrix still do not match the tree tip labels."
        )

    X = gtdb_matrix[taxa].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return _pairwise_unifrac_dm(X=X, ids=ids, taxa=taxa, tree=tree, weighted=weighted)


# ============================================================
# LOGICAL BLOCK 6: Save + PCoA plot
# ============================================================

def save_distance_matrix_csv(dm: DistanceMatrix, out_csv: str) -> None:
    safe_mkdir(os.path.dirname(out_csv))
    df = pd.DataFrame(dm.data, index=dm.ids, columns=dm.ids)
    df.to_csv(out_csv)


def plot_pcoa_from_dm(dm: DistanceMatrix, metadata: pd.DataFrame, out_png: str, title: str) -> None:
    ord_res = pcoa(dm)
    coords = ord_res.samples.iloc[:, :2].copy()
    coords["sample_id"] = coords.index.astype(str)

    md = metadata.copy()
    md["sample_id"] = md["sample_id"].astype(str)
    md["collection_date"] = pd.to_datetime(md["collection_date"], dayfirst=True, errors="coerce")

    m = md.merge(coords, on="sample_id", how="inner")
    if m.empty:
        raise ValueError("No overlap between UniFrac DM ids and metadata sample_id.")

    pc1, pc2 = ord_res.proportion_explained.iloc[:2].to_numpy(dtype=float) * 100.0

    plt.figure(figsize=(9, 7))
    ax = plt.gca()

    for grp, sub in m.groupby("pre_or_post_fish"):
        ax.scatter(sub["PC1"], sub["PC2"], label=str(grp), s=45)

    for _, r in m.iterrows():
        d = pd.to_datetime(r["collection_date"]).strftime("%Y-%m-%d")
        ax.text(r["PC1"], r["PC2"], d, fontsize=7, alpha=0.85)

    ax.set_xlabel(f"PCoA1 ({pc1:.1f}%)")
    ax.set_ylabel(f"PCoA2 ({pc2:.1f}%)")
    ax.set_title(title)
    ax.legend(frameon=False)

    plt.tight_layout()
    safe_mkdir(os.path.dirname(out_png))
    plt.savefig(out_png, dpi=300)
    plt.close()


# ============================================================
# LOGICAL BLOCK 7: UniFrac over time (collapse replicates + kinetics + trajectories)
# ============================================================

def collapse_by_site_group_date_from_dm(dm: DistanceMatrix, metadata: pd.DataFrame) -> Tuple[DistanceMatrix, pd.DataFrame]:
    md = metadata.copy()
    md["sample_id"] = md["sample_id"].astype(str)
    md["collection_date"] = pd.to_datetime(md["collection_date"], dayfirst=True, errors="coerce")

    md = md[md["sample_id"].isin(dm.ids)].copy()
    if md.empty:
        raise ValueError("No overlap between metadata sample_id and UniFrac DM ids.")

    ord_res = pcoa(dm)
    coords = ord_res.samples.copy()
    coords["sample_id"] = coords.index.astype(str)

    m = md.merge(coords, on="sample_id", how="inner")
    pc_cols = [c for c in coords.columns if c.startswith("PC")]
    if not pc_cols:
        raise ValueError("PCoA did not produce PC coordinates (unexpected).")

    rows = []
    centroids = []
    ids_c = []

    for (site, grp, date), sub in m.groupby(["site", "pre_or_post_fish", "collection_date"]):
        C = sub[pc_cols].to_numpy(dtype=float)
        cen = C.mean(axis=0)
        new_id = f"site{int(site)}_{grp}_{pd.to_datetime(date).strftime('%Y%m%d')}"
        ids_c.append(new_id)
        centroids.append(cen)
        rows.append({"sample_id": new_id, "site": site, "pre_or_post_fish": grp, "collection_date": date})

    centroids = np.vstack(centroids)
    D = np.sqrt(((centroids[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
    dm_c = DistanceMatrix(D, ids=ids_c)
    mc = pd.DataFrame(rows)
    return dm_c, mc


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
            rows.append({
                "site": site,
                "pre_or_post_fish": grp,
                "collection_date": r["collection_date"],
                "distance": float(dm[baseline_id, r["sample_id"]]),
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
    safe_mkdir(os.path.dirname(outpath))
    d = df.copy()
    d["collection_date"] = pd.to_datetime(d["collection_date"])

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    for grp, subg in d.groupby("pre_or_post_fish"):
        for site, subs in subg.groupby("site"):
            subs = subs.sort_values("collection_date")
            ax.plot(subs["collection_date"], subs["distance"], linestyle="--", marker="o",
                    label=f"{grp} site {int(site)}")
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


def trajectory_stats_and_plot(outdir: str, dm: DistanceMatrix, meta: pd.DataFrame, label: str):
    safe_mkdir(outdir)
    meta = meta.copy()
    meta["collection_date"] = pd.to_datetime(meta["collection_date"])

    ord_res = pcoa(dm)
    coords2 = ord_res.samples.iloc[:, :2].copy()
    coords2["sample_id"] = coords2.index.astype(str)

    m = meta.merge(coords2, on="sample_id", how="inner")
    stats_rows = []

    plt.figure(figsize=(9, 7))
    ax = plt.gca()

    for (site, grp), sub in m.groupby(["site", "pre_or_post_fish"]):
        sub = sub.sort_values("collection_date")
        if sub.shape[0] < 2:
            continue

        xy = sub[["PC1", "PC2"]].to_numpy(dtype=float)
        steps = np.sqrt(((xy[1:] - xy[:-1]) ** 2).sum(axis=1))
        stats_rows.append({
            "label": label,
            "site": site,
            "pre_or_post_fish": grp,
            "n_timepoints": int(sub.shape[0]),
            "path_length": float(np.sum(steps)),
            "net_displacement": float(np.sqrt(((xy[-1] - xy[0]) ** 2).sum())),
            "mean_step": float(np.mean(steps)) if len(steps) else 0.0,
        })

        ax.plot(xy[:, 0], xy[:, 1], marker="o", linewidth=2, label=f"{grp} site {int(site)}")
        for i in range(len(xy) - 1):
            ax.annotate("", xy=xy[i + 1], xytext=xy[i], arrowprops=dict(arrowstyle="->", alpha=0.6))

    ax.set_title(f"Temporal trajectories in PCoA space ({label})")
    ax.set_xlabel("PCoA1")
    ax.set_ylabel("PCoA2")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"trajectory_pcoa_{label}.png"), dpi=300)
    plt.close()

    pd.DataFrame(stats_rows).to_csv(os.path.join(outdir, f"trajectory_stats_{label}.csv"), index=False)


# ============================================================
# LOGICAL BLOCK 8
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(description="Compute GTDB-based UniFrac + time-series kinetics/trajectories.")
    p.add_argument("--species_matrix_csv", required=True)
    p.add_argument("--metadata_csv", required=True)
    p.add_argument("--gtdb_metadata_tsv_gz", required=True)
    p.add_argument("--gtdb_tree", required=True, help="bac120_r226.tree.gz (or .tree)")
    p.add_argument("--outdir", required=True)
    p.add_argument("--no_weighted", action="store_true")
    p.add_argument("--no_unweighted", action="store_true")
    p.add_argument("--chunk_size", type=int, default=250_000)
    p.add_argument("--make_pcoa", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    safe_mkdir(args.outdir)

    species_mat = pd.read_csv(args.species_matrix_csv, dtype={"sample_id": str})
    metadata = pd.read_csv(args.metadata_csv, dtype={"sample_id": str})

    print("[UniFrac] Building NCBI species -> GTDB rep mapping...")
    map_res = build_ncbi_species_to_gtdb_rep_mapping(args.gtdb_metadata_tsv_gz, chunk_size=args.chunk_size)
    print(f"[UniFrac] Scanned {map_res.n_rows_scanned} GTDB rows; mapped {map_res.n_species_mapped} NCBI species names.")

    print("[UniFrac] Mapping species matrix to GTDB tree tips...")
    gtdb_mat, report, unmapped_df = map_species_matrix_to_gtdb_tips(species_mat, map_res.mapping)

    pd.DataFrame([report.__dict__]).to_csv(os.path.join(args.outdir, "unifrac_mapping_report.csv"), index=False)
    unmapped_df.to_csv(os.path.join(args.outdir, "unifrac_unmapped_species_columns.csv"), index=False)
    gtdb_mat.to_csv(os.path.join(args.outdir, "gtdb_tip_matrix.csv"), index=False)

    print(f"[UniFrac] Fraction bases mapped: {report.fraction_bases_mapped:.3f}")
    print("[UniFrac] Loading GTDB tree...")
    tree = load_gtdb_tree(args.gtdb_tree)

    if not args.no_weighted:
        print("[UniFrac] Computing weighted UniFrac DM...")
        dm_w = compute_unifrac(gtdb_mat, tree=tree, weighted=True)
        save_distance_matrix_csv(dm_w, os.path.join(args.outdir, "weighted_unifrac_distance_matrix.csv"))

        if args.make_pcoa:
            plot_pcoa_from_dm(dm_w, metadata, os.path.join(args.outdir, "weighted_unifrac_pcoa.png"),
                              title="PCoA — weighted UniFrac (GTDB)")

        dm_wc, md_wc = collapse_by_site_group_date_from_dm(dm_w, metadata)
        base_df = distance_to_baseline_timeseries(dm_wc, md_wc)
        prev_df = distance_to_previous_timeseries(dm_wc, md_wc)

        if not base_df.empty:
            base_df.to_csv(os.path.join(args.outdir, "weighted_unifrac_kinetics_baseline.csv"), index=False)
            plot_kinetics(os.path.join(args.outdir, "weighted_unifrac_kinetics_baseline.png"),
                          base_df, "Weighted UniFrac — distance to baseline over time")

        if not prev_df.empty:
            prev_df.to_csv(os.path.join(args.outdir, "weighted_unifrac_kinetics_previous.csv"), index=False)
            plot_kinetics(os.path.join(args.outdir, "weighted_unifrac_kinetics_previous.png"),
                          prev_df, "Weighted UniFrac — distance to previous over time")

        trajectory_stats_and_plot(args.outdir, dm_wc, md_wc, label="weighted_unifrac")

    if not args.no_unweighted:
        print("[UniFrac] Computing unweighted UniFrac DM...")
        dm_u = compute_unifrac(gtdb_mat, tree=tree, weighted=False)
        save_distance_matrix_csv(dm_u, os.path.join(args.outdir, "unweighted_unifrac_distance_matrix.csv"))

        if args.make_pcoa:
            plot_pcoa_from_dm(dm_u, metadata, os.path.join(args.outdir, "unweighted_unifrac_pcoa.png"),
                              title="PCoA — unweighted UniFrac (GTDB)")

        dm_uc, md_uc = collapse_by_site_group_date_from_dm(dm_u, metadata)
        base_df = distance_to_baseline_timeseries(dm_uc, md_uc)
        prev_df = distance_to_previous_timeseries(dm_uc, md_uc)

        if not base_df.empty:
            base_df.to_csv(os.path.join(args.outdir, "unweighted_unifrac_kinetics_baseline.csv"), index=False)
            plot_kinetics(os.path.join(args.outdir, "unweighted_unifrac_kinetics_baseline.png"),
                          base_df, "Unweighted UniFrac — distance to baseline over time")

        if not prev_df.empty:
            prev_df.to_csv(os.path.join(args.outdir, "unweighted_unifrac_kinetics_previous.csv"), index=False)
            plot_kinetics(os.path.join(args.outdir, "unweighted_unifrac_kinetics_previous.png"),
                          prev_df, "Unweighted UniFrac — distance to previous over time")

        trajectory_stats_and_plot(args.outdir, dm_uc, md_uc, label="unweighted_unifrac")

    print("[UniFrac] Done.")


if __name__ == "__main__":
    main()
