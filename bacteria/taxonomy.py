# bacteria/taxonomy.py
from __future__ import annotations

from typing import Iterable, Tuple

import pandas as pd
import pytaxonkit


def ensure_species_format(genus: str | None, species: str | None) -> Tuple[str | None, str | None]:
    """
    Ensure species names are standardized as "Genus species" (binomial) when possible.

    - If species already starts with genus (case-insensitive), keep it.
    - If species looks like just an epithet (e.g. "coli") and genus is known, prepend genus.
    - If species is missing, return (genus, None).
    """
    if genus is not None and isinstance(genus, str):
        genus = genus.strip() or None
    else:
        genus = None

    if species is not None and isinstance(species, str):
        species = species.strip() or None
    else:
        species = None

    if species is None:
        return (genus, None)

    # normalize multiple spaces
    species_clean = " ".join(species.split())

    if genus is None:
        return (None, species_clean)

    genus_clean = " ".join(genus.split())

    # if already "Genus something"
    if species_clean.lower().startswith(genus_clean.lower() + " "):
        return (genus_clean, species_clean)

    # if it looks like an epithet (one token), prepend genus
    if len(species_clean.split()) == 1:
        return (genus_clean, f"{genus_clean} {species_clean}")

    # otherwise leave as-is (could be strain / multi-token)
    return (genus_clean, species_clean)


def infer_genus_species_from_lineage(lineage: str) -> Tuple[str | None, str | None]:
    """
    Best-effort inference from a semicolon-separated lineage string:
    genus := second-to-last token, species := last token.
    """
    if not isinstance(lineage, str) or not lineage.strip():
        return (None, None)
    parts = [p.strip() for p in lineage.split(";") if p.strip()]
    if not parts:
        return (None, None)
    species = parts[-1]
    genus = parts[-2] if len(parts) >= 2 else None
    return (genus, species)


def taxids_to_lineage(taxids: Iterable[str], data_dir: str | None = None) -> pd.DataFrame:
    """
    Convert tax_ids -> genus/species using pytaxonkit.lineage.

    Returns DataFrame with columns: tax_id (str), genus (str|NA), species (str|NA)
    """
    taxids = [str(t) for t in taxids if pd.notna(t)]
    taxids_unique = list(dict.fromkeys(taxids))

    if not taxids_unique:
        return pd.DataFrame(columns=["tax_id", "genus", "species"])

    res = pytaxonkit.lineage(taxids_unique, data_dir=data_dir)

    if "TaxID" not in res.columns:
        raise KeyError(f"Expected 'TaxID' from pytaxonkit.lineage, got: {list(res.columns)}")

    res = res.rename(columns={"TaxID": "tax_id"})
    res["tax_id"] = res["tax_id"].astype(str)

    # Prefer rank-aware extraction if available; otherwise use lineage string heuristic.
    # Different pytaxonkit versions can differ; we implement robust fallback.
    lineage_col = None
    for c in ("Lineage", "FullLineage"):
        if c in res.columns:
            lineage_col = c
            break

    if lineage_col is None:
        # last resort: keep Name as species
        res["genus"] = pd.NA
        res["species"] = res["Name"] if "Name" in res.columns else pd.NA
        out = res[["tax_id", "genus", "species"]].copy()
        return out

    gs = res[lineage_col].apply(infer_genus_species_from_lineage)
    res["genus"] = gs.apply(lambda x: x[0])
    res["species"] = gs.apply(lambda x: x[1])

    # Standardize species format
    fixed = res.apply(lambda r: ensure_species_format(r.get("genus"), r.get("species")), axis=1)
    res["genus"] = fixed.apply(lambda x: x[0])
    res["species"] = fixed.apply(lambda x: x[1])

    return res[["tax_id", "genus", "species"]].copy()
