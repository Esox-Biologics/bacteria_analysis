# bacteria/run_pipeline.py
# bacteria/run_pipeline.py
from __future__ import annotations

import argparse
import os
import subprocess
from collections import defaultdict

import pandas as pd

from bacteria.alpha import alpha_from_counts, summarize_replicates
from bacteria.matrices import build_long_table, build_matrix
from bacteria.plotting import save_time_series_with_ci, save_violin_with_points
from bacteria.rarefaction import choose_threshold_auto, pseudo_rarefy_replicates
from bacteria.taxonomy import taxids_to_lineage
from bacteria.templates import list_sample_files, load_sample_table


ALPHA_METRICS = ["shannon", "simpson", "observed_otus", "pielou_e", "fisher_alpha"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Bacteria diversity pipeline (taxonomy + pseudo-rarefaction + alpha + optional beta)."
    )
    p.add_argument("--input_folder", required=True, help="Folder of per-sample CSV tables (e.g., 10.csv, 11.csv...)")
    p.add_argument("--metadata_file", required=True, help="CSV with sample_id, site, collection_date, pre_or_post_fish")
    p.add_argument("--outdir", required=True, help="Output folder")
    p.add_argument("--n_reps", type=int, default=50, help="Pseudo-rarefaction replicates per sample (for CI)")
    p.add_argument("--seed", type=int, default=1, help="Random seed")

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--auto", action="store_true", help="Use min total bases across samples")
    mode.add_argument("--threshold", type=int, help="User-defined threshold (e.g., 1000000000)")

    # Beta pipeline (CLI call)
    p.add_argument("--run_beta", action="store_true", help="Run beta_diversity_pipeline.py on mean matrices.")
    p.add_argument(
        "--beta_metrics",
        nargs="+",
        default=["braycurtis", "jaccard", "canberra", "euclidean_hellinger"],
        help="Beta metrics to run (space-separated).",
    )
    p.add_argument("--permutations", type=int, default=999, help="PERMANOVA permutations for beta diversity.")
    p.add_argument("--label_max_points", type=int, default=250, help="Max points to label in ordinations.")
    return p.parse_args()


def mean_matrix(mats: list[pd.DataFrame]) -> pd.DataFrame:
    if not mats:
        raise ValueError("No matrices provided to mean_matrix().")
    all_cols = sorted({c for m in mats for c in m.columns})
    if "sample_id" not in all_cols:
        raise ValueError("Matrices must include sample_id column")
    aligned = []
    for m in mats:
        mm = m.copy()
        for c in all_cols:
            if c not in mm.columns:
                mm[c] = 0
        mm = mm[all_cols]
        aligned.append(mm)
    big = pd.concat(aligned, ignore_index=True)
    return big.groupby("sample_id", as_index=False).mean(numeric_only=True)


def _alpha_from_sample_long(sample_long: pd.DataFrame, level: str) -> dict[str, float]:
    if level not in {"species", "genus"}:
        raise ValueError("level must be 'species' or 'genus'")
    counts = (
        sample_long.groupby(level, dropna=False)["subsampled_bases"]
        .sum()
        .to_numpy(dtype=float)
    )
    return alpha_from_counts(counts)


def _stable_seed(base_seed: int, sample_id: str) -> int:
    sid = str(sample_id).encode("utf-8")
    return int(base_seed + (sum(sid) % 1_000_000))


def _normalize_prepost(meta: pd.DataFrame) -> pd.DataFrame:
    m = meta.copy()
    m["pre_or_post_fish"] = (
        m["pre_or_post_fish"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"pre": "Pre", "post": "Post"})
        .fillna(m["pre_or_post_fish"].astype(str).str.strip())
    )
    return m


def _print_group_counts(df: pd.DataFrame, label: str) -> None:
    if "pre_or_post_fish" in df.columns:
        print(f"[{label}] group counts:\n{df['pre_or_post_fish'].value_counts(dropna=False)}")


def _metric_is_plottable(df: pd.DataFrame, y: str, group_col: str) -> bool:
    """
    Plot only if both groups have at least 1 non-NaN value for y.
    Prevents the 'only one group' violin issue due to NaNs.
    """
    if y not in df.columns or group_col not in df.columns:
        return False
    gvals = df[group_col].dropna().unique().tolist()
    if len(gvals) < 2:
        return False
    ok_groups = 0
    for g in gvals:
        n = df.loc[df[group_col] == g, y].dropna().shape[0]
        if n > 0:
            ok_groups += 1
    return ok_groups >= 2


def _run_beta_cli(matrix_csv: str, metadata_csv: str, outdir: str, metrics: list[str], permutations: int, seed: int, label_max_points: int):
    os.makedirs(outdir, exist_ok=True)
    metrics_arg = ",".join([m.strip() for m in metrics if m.strip()])
    cmd = [
        "python", "bacteria/beta_diversity_pipeline.py",
        "--matrix_csv", matrix_csv,
        "--metadata_csv", metadata_csv,
        "--outdir", outdir,
        "--metrics", metrics_arg,
        "--permutations", str(permutations),
        "--seed", str(seed),
        "--label_max_points", str(label_max_points),
    ]
    print("[BETA] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    if args.n_reps <= 0:
        raise SystemExit("--n_reps must be > 0")

    os.makedirs(args.outdir, exist_ok=True)
    plots_dir = os.path.join(args.outdir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Load metadata
    meta = pd.read_csv(args.metadata_file, dtype={"sample_id": str})
    meta["sample_id"] = meta["sample_id"].astype(str).str.strip()
    meta = _normalize_prepost(meta)

    # Parse dates robustly (ISO-friendly)
    meta["collection_date"] = pd.to_datetime(meta["collection_date"], errors="coerce")
    if meta["collection_date"].isna().any():
        bad = meta.loc[meta["collection_date"].isna(), "sample_id"].tolist()[:10]
        raise SystemExit(f"Some collection_date values could not be parsed (example sample_ids: {bad})")

    # Load sample tables
    files = list_sample_files(args.input_folder, "*.csv")
    if not files:
        raise SystemExit(f"No CSV files found in {args.input_folder}")

    sample_objs = [load_sample_table(f) for f in files]
    sample_dfs = [s.df for s in sample_objs]

    # Threshold
    threshold = choose_threshold_auto(sample_dfs) if args.auto else int(args.threshold)
    print(f"[THRESHOLD] {threshold} ({'auto' if args.auto else 'fixed'})")

    # Taxonomy lookup (single call)
    all_taxids = sorted({tid for s in sample_objs for tid in s.df["tax_id"].astype(str).unique().tolist()})
    lineage_df = taxids_to_lineage(all_taxids)
    lineage_df["genus"] = lineage_df["genus"].fillna("Unclassified")
    lineage_df["species"] = lineage_df["species"].fillna("Unclassified")

    species_alpha_rep: dict[str, list[dict]] = defaultdict(list)
    genus_alpha_rep: dict[str, list[dict]] = defaultdict(list)
    rep_long_rows: dict[int, list[pd.DataFrame]] = {i: [] for i in range(args.n_reps)}

    kept_samples = 0
    for s in sample_objs:
        try:
            reps = pseudo_rarefy_replicates(
                s.df,
                threshold=threshold,
                n_reps=args.n_reps,
                seed=_stable_seed(args.seed, s.sample_id),
            )
        except ValueError as e:
            print(f"[SKIP] sample {s.sample_id}: {e}")
            continue

        kept_samples += 1

        for rep_i, rare in enumerate(reps):
            rare = rare.merge(lineage_df, on="tax_id", how="left")
            rare["genus"] = rare["genus"].fillna("Unclassified")
            rare["species"] = rare["species"].fillna("Unclassified")

            long_df = build_long_table(s.sample_id, rare)
            rep_long_rows[rep_i].append(long_df)

            species_alpha_rep[s.sample_id].append(_alpha_from_sample_long(long_df, "species"))
            genus_alpha_rep[s.sample_id].append(_alpha_from_sample_long(long_df, "genus"))

        print(f"Processed sample {s.sample_id} with {args.n_reps} replicates")

    if kept_samples == 0:
        raise SystemExit("All samples were skipped (threshold too high?).")

    # Summarise alpha
    species_summary = pd.DataFrame([summarize_replicates(rows, sid) for sid, rows in species_alpha_rep.items()])
    genus_summary = pd.DataFrame([summarize_replicates(rows, sid) for sid, rows in genus_alpha_rep.items()])

    # Merge metadata (must succeed)
    species_out = species_summary.merge(meta, on="sample_id", how="left")
    genus_out = genus_summary.merge(meta, on="sample_id", how="left")

    _print_group_counts(species_out, "species_alpha")
    _print_group_counts(genus_out, "genus_alpha")

    if species_out["pre_or_post_fish"].isna().any():
        missing = species_out.loc[species_out["pre_or_post_fish"].isna(), "sample_id"].tolist()[:10]
        raise SystemExit(f"Metadata merge failed for some samples (example sample_ids: {missing})")

    # Save alpha tables
    species_alpha_file = os.path.join(args.outdir, "species_alpha_diversity.csv")
    genus_alpha_file = os.path.join(args.outdir, "genus_alpha_diversity.csv")
    species_out.to_csv(species_alpha_file, index=False)
    genus_out.to_csv(genus_alpha_file, index=False)
    print("Saved:", species_alpha_file)
    print("Saved:", genus_alpha_file)

    # Build mean matrices
    species_mats: list[pd.DataFrame] = []
    genus_mats: list[pd.DataFrame] = []
    for rep_i in range(args.n_reps):
        rows = rep_long_rows.get(rep_i, [])
        if not rows:
            continue
        long_df = pd.concat(rows, ignore_index=True)
        species_mats.append(build_matrix(long_df, "species"))
        genus_mats.append(build_matrix(long_df, "genus"))

    species_mean = mean_matrix(species_mats)
    genus_mean = mean_matrix(genus_mats)

    species_matrix_file = os.path.join(args.outdir, "species_matrix_mean.csv")
    genus_matrix_file = os.path.join(args.outdir, "genus_matrix_mean.csv")
    species_mean.to_csv(species_matrix_file, index=False)
    genus_mean.to_csv(genus_matrix_file, index=False)
    print("Saved:", species_matrix_file)
    print("Saved:", genus_matrix_file)

    # Alpha plots (only plot metrics that exist for BOTH groups)
    for level_name, df in [("species", species_out), ("genus", genus_out)]:
        for metric in ALPHA_METRICS:
            y = f"{metric}_mean"
            if not _metric_is_plottable(df, y=y, group_col="pre_or_post_fish"):
                print(f"[WARN] Skipping plot for {level_name} {metric}: not enough non-NaN values in both groups.")
                continue

            save_violin_with_points(
                df=df,
                y=y,
                group="pre_or_post_fish",
                outpath=os.path.join(plots_dir, f"{metric}_{level_name}_violin_prepost.png"),
                title=f"{metric} ({level_name}) pre vs post",
            )

            save_time_series_with_ci(
                df=df,
                y_mean=f"{metric}_mean",
                y_lo=f"{metric}_ci_lower",
                y_hi=f"{metric}_ci_upper",
                time_col="collection_date",
                group="pre_or_post_fish",
                outpath=os.path.join(plots_dir, f"{metric}_{level_name}_timeseries.png"),
                title=f"{metric} ({level_name}) over time (mean ± 95% CI)",
            )

    # Beta pipeline (CLI) — guaranteed to create plots if script works
    if args.run_beta:
        beta_root = os.path.join(args.outdir, "beta_diversity")
        os.makedirs(beta_root, exist_ok=True)

        # Run on the CSVs we just created (avoids DF API mismatch issues)
        _run_beta_cli(
            matrix_csv=species_matrix_file,
            metadata_csv=args.metadata_file,
            outdir=os.path.join(beta_root, "species"),
            metrics=args.beta_metrics,
            permutations=args.permutations,
            seed=args.seed,
            label_max_points=args.label_max_points,
        )
        _run_beta_cli(
            matrix_csv=genus_matrix_file,
            metadata_csv=args.metadata_file,
            outdir=os.path.join(beta_root, "genus"),
            metrics=args.beta_metrics,
            permutations=args.permutations,
            seed=args.seed,
            label_max_points=args.label_max_points,
        )

        print("[BETA] Done. Look in:", beta_root)
        print("[BETA] Expected: beta_root/<level>/beta/<metric>/*.png")

    print("completed")


if __name__ == "__main__":
    main()
