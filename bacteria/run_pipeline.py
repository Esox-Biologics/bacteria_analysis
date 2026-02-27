# bacteria/run_pipeline.py

# bacteria/run_pipeline.py
from __future__ import annotations

import argparse
import os
from collections import defaultdict

import pandas as pd

from bacteria.alpha import alpha_from_counts, summarize_replicates
from bacteria.beta_diversity_pipeline import run_beta_pipeline
from bacteria.matrices import build_long_table, build_matrix
from bacteria.plotting import save_time_series_with_ci, save_violin_with_points
from bacteria.rarefaction import choose_threshold_auto, pseudo_rarefy_replicates
from bacteria.taxonomy import taxids_to_lineage
from bacteria.templates import list_sample_files, load_sample_table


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

    # Beta
    p.add_argument("--run_beta", action="store_true", help="Run beta diversity pipeline on mean matrices.")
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
    # stable across runs (unlike Python's hash randomization), using simple sum of bytes
    sid = str(sample_id).encode("utf-8")
    return int(base_seed + (sum(sid) % 1_000_000))


def _validate_alpha_metadata(df: pd.DataFrame, label: str) -> None:
    # Ensure required columns exist and look sensible
    required = ["pre_or_post_fish", "collection_date"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"[{label}] Missing column after merge: {c}")

    # two groups?
    groups = df["pre_or_post_fish"].dropna().astype(str).unique().tolist()
    print(f"[{label}] pre_or_post_fish groups found:", groups)
    if len(groups) < 2:
        print(f"[WARN] [{label}] Only {len(groups)} group(s) found. Violin/U-test and grouped time-series will be limited.")
        print(f"[WARN] [{label}] Check metadata merge: sample_id values must match table filenames.")

    # date parse
    d = pd.to_datetime(df["collection_date"], dayfirst=True, errors="coerce")
    n_bad = int(d.isna().sum())
    if n_bad > 0:
        print(f"[WARN] [{label}] {n_bad} rows have unparseable collection_date and will be dropped in time-series plots.")


def main():
    args = parse_args()
    if args.n_reps <= 0:
        raise SystemExit("--n_reps must be > 0")

    os.makedirs(args.outdir, exist_ok=True)
    plots_dir = os.path.join(args.outdir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Load metadata
    meta = pd.read_csv(args.metadata_file, dtype={"sample_id": str})
    meta["sample_id"] = meta["sample_id"].astype(str)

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

    # Store alpha replicates per sample_id
    species_alpha_rep: dict[str, list[dict]] = defaultdict(list)
    genus_alpha_rep: dict[str, list[dict]] = defaultdict(list)

    # replicate index -> list of long tables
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

    # Merge metadata (CRITICAL for correct plots)
    species_out = species_summary.merge(meta, on="sample_id", how="left")
    genus_out = genus_summary.merge(meta, on="sample_id", how="left")

    _validate_alpha_metadata(species_out, "species_alpha")
    _validate_alpha_metadata(genus_out, "genus_alpha")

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

    if not species_mats or not genus_mats:
        raise SystemExit("No replicate matrices could be built (unexpected).")

    species_mean = mean_matrix(species_mats)
    genus_mean = mean_matrix(genus_mats)

    species_matrix_file = os.path.join(args.outdir, "species_matrix_mean.csv")
    genus_matrix_file = os.path.join(args.outdir, "genus_matrix_mean.csv")
    species_mean.to_csv(species_matrix_file, index=False)
    genus_mean.to_csv(genus_matrix_file, index=False)
    print("Saved:", species_matrix_file)
    print("Saved:", genus_matrix_file)

    # Alpha plots (these depend on metadata merge working)
    for level_name, df in [("species", species_out), ("genus", genus_out)]:
        for metric in ["shannon", "simpson", "observed_otus", "pielou_e", "fisher_alpha"]:
            save_violin_with_points(
                df=df,
                y=f"{metric}_mean",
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

    # Beta pipeline (new)
    if args.run_beta:
        beta_root = os.path.join(args.outdir, "beta_diversity")
        os.makedirs(beta_root, exist_ok=True)

        print("[BETA] Output root:", beta_root)
        print("[BETA] Metrics:", args.beta_metrics)

        try:
            print("[BETA] Running on species matrix...")
            run_beta_pipeline(
                matrix_df=species_mean,
                metadata_df=meta,
                outdir=os.path.join(beta_root, "species"),
                metrics=args.beta_metrics,
                permutations=args.permutations,
                seed=args.seed,
                label_max_points=args.label_max_points,
            )
            print("[BETA] Species beta complete.")

            print("[BETA] Running on genus matrix...")
            run_beta_pipeline(
                matrix_df=genus_mean,
                metadata_df=meta,
                outdir=os.path.join(beta_root, "genus"),
                metrics=args.beta_metrics,
                permutations=args.permutations,
                seed=args.seed,
                label_max_points=args.label_max_points,
            )
            print("[BETA] Genus beta complete.")
        except Exception as e:
            print("[ERROR] Beta pipeline failed:", repr(e))
            raise

        print("[BETA] Done. Look in:", beta_root)
        print("[BETA] Expected structure: beta_root/<level>/beta/<metric>/*.png")

    print("completed")


if __name__ == "__main__":
    main()
