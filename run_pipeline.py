# bacteria/run_pipeline.py
from __future__ import annotations

import argparse
import os

import pandas as pd

from bacteria.alpha import alpha_from_counts, summarize_replicates
from bacteria.beta_timeseries import distance_to_baseline
from bacteria.matrices import build_long_table, build_matrix
from bacteria.plotting import save_time_series_with_ci, save_violin_with_points
from bacteria.rarefaction import choose_threshold_auto, pseudo_rarefy_replicates
from bacteria.taxonomy import taxids_to_lineage
from bacteria.templates import list_sample_files, load_sample_table


def parse_args():
    p = argparse.ArgumentParser(
        description="Bacteria diversity pipeline (taxonomy + pseudo-rarefaction + alpha/beta)."
    )
    p.add_argument("--input_folder", required=True, help="Folder of per-sample CSV tables")
    p.add_argument(
        "--metadata_file",
        required=True,
        help="CSV with sample_id, site, collection_date, pre_or_post_fish (and any other columns)",
    )
    p.add_argument("--outdir", required=True, help="Output folder")
    p.add_argument("--n_reps", type=int, default=50, help="Number of pseudo-rarefaction replicates")
    p.add_argument("--seed", type=int, default=1, help="Random seed")

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--auto", action="store_true", help="Use min total bases across samples as threshold")
    mode.add_argument("--threshold", type=int, help="User-defined threshold (e.g., 1000000000)")
    return p.parse_args()


def mean_matrix(mats: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Align columns across replicate matrices, then take mean per (sample_id, taxon).
    mats must be wide tables with sample_id + taxa columns.
    """
    if not mats:
        raise ValueError("No matrices provided")

    all_cols = sorted({c for m in mats for c in m.columns})
    if "sample_id" not in all_cols:
        raise ValueError("Matrices must include sample_id")

    aligned = []
    for m in mats:
        mm = m.copy()
        for c in all_cols:
            if c not in mm.columns:
                mm[c] = 0
        mm = mm[all_cols]
        aligned.append(mm)

    big = pd.concat(aligned, ignore_index=True)
    out = big.groupby("sample_id", as_index=False).mean(numeric_only=True)
    return out


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    plots_dir = os.path.join(args.outdir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Metadata
    meta = pd.read_csv(args.metadata_file, dtype={"sample_id": str})
    meta["sample_id"] = meta["sample_id"].astype(str)

    # Load sample tables
    files = list_sample_files(args.input_folder, "*.csv")
    if not files:
        raise SystemExit(f"No CSV files found in {args.input_folder}")

    sample_objs = [load_sample_table(f) for f in files]
    sample_dfs = [s.df for s in sample_objs]

    # Choose threshold
    if args.auto:
        threshold = choose_threshold_auto(sample_dfs)
        print(f"[AUTO] threshold = {threshold}")
    else:
        threshold = int(args.threshold)
        print(f"[FIXED] threshold = {threshold}")

    # Taxonomy (single call)
    all_taxids = sorted({tid for s in sample_objs for tid in s.df["tax_id"].astype(str).unique().tolist()})
    lineage_df = taxids_to_lineage(all_taxids)
    lineage_df["genus"] = lineage_df["genus"].fillna("Unclassified")
    lineage_df["species"] = lineage_df["species"].fillna("Unclassified")

    # Containers
    species_alpha_rep: dict[str, list[dict]] = {}
    genus_alpha_rep: dict[str, list[dict]] = {}
    species_matrices: list[pd.DataFrame] = []
    genus_matrices: list[pd.DataFrame] = []

    # Replicates
    for rep in range(args.n_reps):
        long_rows = []

        for s in sample_objs:
            try:
                rare = pseudo_rarefy_replicates(
                    s.df, threshold=threshold, n_reps=1, seed=args.seed + rep
                )[0]
            except ValueError as e:
                print(f"[SKIP] sample {s.sample_id}: {e}")
                continue

            rare = rare.merge(lineage_df, on="tax_id", how="left")
            rare["genus"] = rare["genus"].fillna("Unclassified")
            rare["species"] = rare["species"].fillna("Unclassified")
            long_rows.append(build_long_table(s.sample_id, rare))

        if not long_rows:
            raise SystemExit("All samples were skipped (threshold too high?).")

        long_df = pd.concat(long_rows, ignore_index=True)

        species_mat = build_matrix(long_df, "species")
        genus_mat = build_matrix(long_df, "genus")
        species_matrices.append(species_mat)
        genus_matrices.append(genus_mat)

        for mat, store in [(species_mat, species_alpha_rep), (genus_mat, genus_alpha_rep)]:
            taxa_cols = [c for c in mat.columns if c != "sample_id"]
            for _, row in mat.iterrows():
                sid = str(row["sample_id"])
                counts = row[taxa_cols].to_numpy(dtype=float)
                metrics = alpha_from_counts(counts)
                store.setdefault(sid, []).append(metrics)

        print(f"Replicate {rep+1}/{args.n_reps} done")

    # Summarise alpha (mean + 95% CI)
    species_summary = pd.DataFrame([summarize_replicates(v, k) for k, v in species_alpha_rep.items()])
    genus_summary = pd.DataFrame([summarize_replicates(v, k) for k, v in genus_alpha_rep.items()])

    species_out = species_summary.merge(meta, on="sample_id", how="left")
    genus_out = genus_summary.merge(meta, on="sample_id", how="left")

    species_alpha_file = os.path.join(args.outdir, "species_alpha_diversity.csv")
    genus_alpha_file = os.path.join(args.outdir, "genus_alpha_diversity.csv")
    species_out.to_csv(species_alpha_file, index=False)
    genus_out.to_csv(genus_alpha_file, index=False)
    print("Saved:", species_alpha_file)
    print("Saved:", genus_alpha_file)

    # Replicate-mean matrices for beta
    species_mean = mean_matrix(species_matrices)
    genus_mean = mean_matrix(genus_matrices)

    species_matrix_file = os.path.join(args.outdir, "species_matrix_mean.csv")
    genus_matrix_file = os.path.join(args.outdir, "genus_matrix_mean.csv")
    species_mean.to_csv(species_matrix_file, index=False)
    genus_mean.to_csv(genus_matrix_file, index=False)

    # Plots
    for level_name, df in [("species", species_out), ("genus", genus_out)]:
        for metric in ["shannon", "simpson", "observed_otus", "pielou_e", "fisher_alpha"]:
            y = f"{metric}_mean"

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

    # Beta diversity distance-to-baseline
    for level_name, mat in [("species", species_mean), ("genus", genus_mean)]:
        beta_df = distance_to_baseline(
            matrix=mat,
            metadata=meta,
            metric="braycurtis",
            time_col="collection_date",
            group_cols=["site", "pre_or_post_fish"],
        )
        beta_out = os.path.join(args.outdir, f"beta_distance_to_baseline_{level_name}_braycurtis.csv")
        beta_df.to_csv(beta_out, index=False)
        print("Saved:", beta_out)

    print("Done.")


if __name__ == "__main__":
    main()
