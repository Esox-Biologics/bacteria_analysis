# tests/test_all.py - was asked, mandatory - ?
import numpy as np
import pandas as pd

from bacteria.alpha import alpha_from_counts, summarize_replicates
from bacteria.matrices import build_long_table, build_matrix
from bacteria.rarefaction import choose_threshold_auto, pseudo_rarefy_one, pseudo_rarefy_replicates
from bacteria.taxonomy import ensure_species_format, infer_genus_species_from_lineage
from bacteria.templates import compute_bases, total_bases_from_table


def test_compute_bases_nonnegative_and_int():
    df = pd.DataFrame(
        {
            "reference_length": [10, 20],
            "average_depth_full_reference": [3, -1],
        }
    )
    bases = compute_bases(df)
    assert (bases >= 0).all()
    assert str(bases.dtype).startswith("int")


def test_total_bases_from_table():
    df = pd.DataFrame({"reference_length": [10], "average_depth_full_reference": [5]})
    assert total_bases_from_table(df) == 50


def test_choose_threshold_auto_min_total():
    a = pd.DataFrame({"reference_length": [10], "average_depth_full_reference": [10]})  # 100
    b = pd.DataFrame({"reference_length": [10], "average_depth_full_reference": [5]})   # 50
    thr = choose_threshold_auto([a, b])
    assert thr == 50


def test_pseudo_rarefy_one_sums_to_threshold():
    df = pd.DataFrame(
        {
            "tax_id": ["1", "2", "3"],
            "reference_length": [100, 100, 100],
            "average_depth_full_reference": [10, 10, 10],
        }
    )
    rng = np.random.default_rng(0)
    out = pseudo_rarefy_one(df, threshold=1000, rng=rng)
    assert int(out["subsampled_bases"].sum()) == 1000
    assert (out["subsampled_bases"] >= 0).all()


def test_pseudo_rarefy_replicates_count():
    df = pd.DataFrame(
        {
            "tax_id": ["1", "2"],
            "reference_length": [100, 100],
            "average_depth_full_reference": [10, 10],
        }
    )
    reps = pseudo_rarefy_replicates(df, threshold=500, n_reps=5, seed=123)
    assert len(reps) == 5
    assert all(int(r["subsampled_bases"].sum()) == 500 for r in reps)


def test_build_long_table_requires_columns():
    df = pd.DataFrame({"genus": ["G"], "species": ["S"], "subsampled_bases": [1]})
    out = build_long_table("A", df)
    assert set(out.columns) == {"sample_id", "genus", "species", "subsampled_bases"}


def test_build_matrix_sums_duplicates():
    long = pd.DataFrame(
        {
            "sample_id": ["A", "A", "A"],
            "species": ["X", "X", "Y"],
            "genus": ["G", "G", "G2"],
            "subsampled_bases": [5, 7, 2],
        }
    )
    m = build_matrix(long, "species")
    x = m.loc[m["sample_id"] == "A", "X"].iloc[0]
    assert x == 12


def test_alpha_summary_ci_ordered():
    rows = [{"shannon": 1.0}, {"shannon": 2.0}, {"shannon": 3.0}]
    out = summarize_replicates(rows, "A")
    assert out["shannon_ci_lower"] <= out["shannon_mean"] <= out["shannon_ci_upper"]


def test_alpha_from_counts_zero():
    out = alpha_from_counts(np.array([0, 0, 0]))
    assert out["shannon"] == 0.0


def test_ensure_species_format_prepends_genus():
    g, s = ensure_species_format("Escherichia", "coli")
    assert g == "Escherichia"
    assert s == "Escherichia coli"


def test_infer_genus_species_from_lineage():
    g, s = infer_genus_species_from_lineage("Bacteria;Proteobacteria;Escherichia;Escherichia coli")
    assert g == "Escherichia"
    assert s == "Escherichia coli"
