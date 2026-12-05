# Alignment-Free Clustering of Hantavirus Nucleotide Sequences Using *k*-mers

This project explores alignment-free bioinformatics analysis of nucleotide sequences from four representative species of the genus *Orthohantavirus* using *k*-mer frequency profiles (*k* ∈ {3, 4, 5, 6}), dimensionality reduction, and unsupervised machine learning.

The goal is to evaluate whether clustering techniques can recover biologically meaningful groupings across genomic segments (**L**, **M**, **S**) and viral species, identify discriminative *k*-mer biomarkers, and measure how partial sequences affect clustering quality.

---

## Biological Context

Hantaviruses are negative-sense, single-stranded RNA viruses (genome length ~11,800–12,500 nt) divided into three genomic segments:
* **L segment (Large, ~6,500 nt):** Encodes the RNA-dependent RNA polymerase.
* **M segment (Medium, ~3,600 nt):** Encodes surface envelope glycoproteins responsible for host cell entry.
* **S segment (Small, ~1,700 nt):** Encodes the nucleocapsid protein.

Four species are analyzed: *Orthohantavirus hantanense* (Hantaan), *O. dobravaense* (Dobrava-Belgrade), *O. puumalaense* (Puumala), and *O. sinnombreense* (Sin Nombre).

---

## Datasets & Preprocessing

Sequences were sourced from the **NCBI Virus** database (stored in standard cDNA `{A, C, G, T}` format, with `T` representing RNA uracil `U`). Preprocessing included:
* Removing synthetic, unverified, recombinant, and vaccine-patent sequences.
* Filtering out sequences containing ambiguous nucleotide characters.
* Standardizing segment labels and imputing missing segment annotations from sequence titles.
* Removing sequences shorter than **350 nt** from the full dataset to mitigate length noise.

Two datasets were evaluated independently for each *k*-mer size:

| Species | Complete Sequences (`complete_sequences.csv`) | All Sequences (`all_sequences.csv`, ≥ 350 nt) |
| :--- | :---: | :---: |
| *O. hantanense* | 249 (91 S, 72 M, 86 L) | 1,667 (648 S, 598 M, 421 L) |
| *O. puumalaense* | 123 (53 S, 39 M, 31 L) | 2,828 (1,764 S, 684 M, 380 L) |
| *O. dobravaense* | 37 (18 S, 12 M, 7 L) | 438 (308 S, 92 M, 38 L) |
| *O. sinnombreense* | 18 (6 S, 6 M, 6 L) | 246 (95 S, 109 M, 42 L) |
| **Total** | **427** (168 S, 129 M, 130 L) | **5,179** (2,815 S, 1,483 M, 881 L) |

---

## Methodology

1. **Feature Extraction (*k*-mers):** Computed length-normalized relative frequencies for *k* ∈ {3, 4, 5, 6} (yielding 64, 256, 1,024, and 4,096 features respectively) via `help_functions.py`.
2. **Dimensionality Reduction (PCA):** Retained the minimum number of principal components explaining **80% cumulative variance** to reduce noise and mitigate the curse of dimensionality; the first three components were used for 3D visualization.
3. **Clustering & Hyperparameter Tuning:** Evaluated **K-Means**, **Agglomerative Hierarchical Clustering**, and **Gaussian Mixture Models (GMM)**. The upper bound on the number of clusters was capped at *k* ≤ 8 to preserve biological interpretability (accounting for 3 segments and 4 species without artificially fracturing natural groups).
4. **Evaluation & Biomarker Discovery:** Assessed models using **Silhouette Score** and **Davies-Bouldin Index**, validated clusters against true segment and species labels, and extracted cluster-defining *k*-mer biomarkers using **Z-scores**.

**Code Design:** Core pipeline steps (*k*-mer extraction, PCA, clustering, evaluation, and plotting) are modularized into reusable functions in `clustering/help_functions.py`, making the workflow easy to extend to additional *k*-mer lengths, clustering algorithms, or viral datasets.

---

## Clustering Results

| *k* | Dataset | Features | PCA Comps (80% var.) | K-Means (*k* / Sil / DB) | GMM (*k* / Sil / DB) | Agglomerative (*k* / Linkage / Sil / DB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **3** | Complete | 64 | 9 | 7 / 0.5559 / 0.7669 | 4 / 0.5379 / 0.8741 | 7 / `complete` / **0.5641** / **0.6959** |
| **3** | All | 64 | 20 | 8 / **0.2388** / **1.4699** | 7 / 0.2252 / 1.6411 | 7 / `ward` / 0.2238 / 1.7797 |
| **4** | Complete | 256 | 23 | 8 / 0.4171 / **1.0587** | 8 / 0.4171 / **1.0587** | 8 / `ward` / **0.4362** / 1.1588 |
| **4** | All | 256 | 50 | 8 / **0.2033** / **1.8283** | 8 / 0.1834 / 1.8748 | 8 / `ward` / 0.1758 / 1.9611 |
| **5** | Complete | 1,024 | 39 | 8 / 0.3668 / 1.4640 | 8 / 0.3558 / 1.4229 | 8 / `ward` / **0.3738** / **1.3392** |
| **5** | All | 1,024 | 109 | 7 / 0.1569 / 1.9490 | 8 / 0.1215 / 1.9252 | 8 / `ward` / **0.1774** / **1.9097** |
| **6** | Complete | 4,096 | 58 | 8 / 0.2798 / 1.8140 | 8 / 0.2802 / 1.8201 | 8 / `ward` / **0.2919** / **1.5292** |
| **6** | All | 4,096 | 214 | 8 / 0.1242 / 2.2285 | 2 / **0.1540** / **1.6349** | 8 / `ward` / 0.1362 / 2.2663 |

---

## Key Findings & Biological Insights

* **Impact of Partial Sequences & Dimensionality:** Complete sequences consistently achieve higher Silhouette scores and lower Davies-Bouldin indices than the full dataset, which requires nearly 4× as many PCA components at *k* = 6 (214 vs. 58) due to length noise. Increasing *k* from 3 to 6 degrades internal metrics due to feature sparsity and the curse of dimensionality.
* **Algorithm Robustness & Chaining Effect:** While Agglomerative Clustering slightly edges out K-Means on complete sequences, **K-Means** proved the most robust overall. Standard linkages (`single`, `complete`, `average`) suffered from the chaining effect on the full dataset (and at *k* = 6 on complete sequences), collapsing data into two trivial clusters; switching to `ward` linkage resolved this. GMM similarly collapsed to *k* = 2 on 6-mers for the full dataset.
* **Segment-Level Biological Signal:**
  * **S segment** carries the strongest species-specific signal across all experiments, consistently separating viral species into pure clusters—matching its higher evolutionary divergence driven by host immune interaction.
  * **M segment** remains unified at *k* = 3 (complete sequences) and begins splitting along phylogenetic/species lines at *k* = 4 and *k* = 5.
  * **L segment** is the most conserved across species, grouping into a single cluster across *k* = 3, 4, 5 and only splitting into two sub-clusters at *k* = 6 (complete sequences).
* **Underrepresented Species:** Despite low sample counts, *O. dobravaense* reliably forms distinct clusters due to a sufficient number of S-segment sequences, whereas *O. sinnombreense* only forms an independent cluster at *k* = 3 on complete sequences.

---

## Project Structure
```text
├── data/
│   ├── raw/
│   │   ├── {dobrava_belgrade,hantaan,puumala,sin_nombre}.fasta     # Raw NCBI nucleotide sequences
│   │   └── {dobrava_belgrade,hantaan,puumala,sin_nombre}_all.csv   # Raw NCBI metadata tables
│   ├── processed_sequences/
│   │   └── final/
│   │       ├── complete_sequences.csv      # Filtered complete sequences 
│   │       └── all_sequences.csv           # Filtered complete + partial sequences
│   └── sequences_kmers/
│       ├── complete_{3,4,5,6}_mers.csv     # k-mer frequency matrices for complete sequences
│       ├── all_{3,4}_mers.csv              # k-mer frequency matrices for all sequences (5/6-mers omitted due to size)
│       ├── summary_{3,4,5,6}_mers.csv      # Clustering metrics per k-mer length
│       └── final_summary.csv               # Aggregated clustering results across all experiments
├── preprocessing/
│   ├── preprocessing_{dobrava_belgrade,hantaan,puumala,sin_nombre}.ipynb  # Per-species cleaning & filtering
│   └── build_dataset.ipynb                 # Merges cleaned species into final complete & all datasets
├── clustering/
│   ├── 3_mers_analysis.ipynb               # 3-mer analysis and clustering
│   ├── 4_mers_analysis.ipynb               # 4-mer analysis and clustering
│   ├── 5_mers_analysis.ipynb               # 5-mer analysis and clustering
│   ├── 6_mers_analysis.ipynb               # 6-mer analysis and clustering
│   └── help_functions.py                   # Helper functions for k-mers, PCA, clustering & plots
├── report.pdf                              # Full project report (Serbian)
└── README.md
