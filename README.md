Bacteria Diversity Analysis Pipeline

The pipeline performs:

1. Taxonomy resolution by the pytaxonkit;
2. Pseudo-rarefaction using a multivariate hypergeometric distribution
3. Alpha diversity calculation (with bootstrap CIs)
4. Beta diversity analysis using Bray–Curtis dissimilarity
5. Time-series visualisation of diversity metrics

The primary goal is to compare microbial diversity across time and between experimental conditions (e.g. pre-fish vs post-fish).

---
## Reproducible Environment

This project includes an `environment.yml` file that defines all required software dependencies.

This ensures that all collaborators use the same:
- Python version
- Library versions
- Statistical implementations

To create the environment:

## Inputs

### 1. Abundance Tables (*.csv, each file is a sample)

Each file should contain the columns:
- `tax_id`
- `reference_length`
- `average_depth_full_reference`
Each file name is the the sample ID.
---

### 2. Metadata (*.csv)

The metadata file should contain the following variables (columns):

- `sample_id` (matching CSV filenames without extension)
- `collection_date`
- `pre_or_post_fish`
- `site`
- `total_bases` (total sequencing bases - for pseudorarefaction)
---

## Installation required packages

Create and activate a conda environment.

### Run tests
## Running the Pipeline
## Rarefaction Options: automatic threshold (--auto) and user-defined threshold (--threshold XXXXXX) [last case: e.g. XXXXXX 1000000000, where XXXXXX is the number of bases]
Rarefaction uses a multivariate hypergeometric distribution (sampling without replacement), which preserves finite sequencing depth and prevents artificial inflation of low-abundance taxa.
---
## Outputs

The pipeline generates the following outputs in the output directory: 

### Alpha Diversity

- `species_alpha_diversity.csv`
- `genus_alpha_diversity.csv`

Each file contains:
- Mean alpha diversity metric across rarefaction replicates
- 95% confidence intervals
- Metadata merged for downstream plotting

### Beta Diversity

## Beta diversity (ordination + temporal kinetics)

This project computes beta diversity using multiple distance metrics and produces:

- NMDS ordination (stress + PERMANOVA)
- PCoA ordination (% variance explained + PERMANOVA)
- Temporal kinetics per metric:
  - distance-to-baseline over time (site 1 and site 2 as dashed lines; mean across sites as solid line)
  - distance-to-previous over time (same line styling)
- Temporal trajectory analysis in PCoA space (arrows over time + summary statistics)

### Supported beta metrics
- Bray–Curtis (`braycurtis`)
- Jaccard presence/absence (`jaccard`)
- Canberra (`canberra`)
- Euclidean after Hellinger transform (`euclidean_hellinger`)

### Inputs
- A wide abundance matrix CSV (rows = sample_id, columns = taxa; values = bases/counts), e.g.:
  - `diversity_out/species_matrix_mean.csv`
  - `diversity_out/genus_matrix_mean.csv`
- A metadata CSV with at least:
  - `sample_id`, `site`, `collection_date`, `pre_or_post_fish`

### Abundance Matrices

- `species_matrix_mean.csv`
- `genus_matrix_mean.csv`

Replicate-mean abundance matrices suitable for downstream analysis.

### Plots

All visualisations are saved in: <outdir>/plots/

Plots include:
- Violin plots comparing pre- vs post-fish diversity
- Time-series alpha diversity plots (mean ± 95% CI)

---

## Alpha Diversity Metrics

The following metrics are calculated:

- Shannon index (primary diversity metric)
- Simpson index (dominance-sensitive)
- Observed OTUs (richness) # actually it is the number of observed taxa (species or genera)
- Pielou’s evenness
- Fisher’s alpha

Confidence intervals are estimated across rarefaction replicates.

---

## Beta Diversity

Beta diversity is calculated using:

- Bray–Curtis dissimilarity

Time-series analysis quantifies divergence from baseline samples, allowing assessment of ecological drift or treatment-induced shifts over time.

---

## Testing

Unit tests are implemented using `pytest`.

To run tests: pytest

## Necessary tools

- Python 3.11
- numpy
- pandas
- scipy
- scikit-bio
- seaborn
- matplotlib
- pytaxonkit
- pytest
