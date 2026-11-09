# BFMRX Benchmark Audit — v1.0
### Dataset Audit Manifests & Benchmark Evaluation Resource for the Kaggle Multi-Region Bone Fracture Dataset

[![License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](LICENSE)

---

## 1. Executive Summary & Study Overview

This repository provides an image-level audit of cross-partition overlap in the Kaggle bone-fracture dataset (10,581 radiographs) and evaluates how performance estimates differ across conventional and family-disjoint partition configurations.

### Key Audit Findings
1. **Duplicate Byte Streams:** Across 10,581 radiographs, exactly **3,888 unique image byte streams** exist (6,693 files represent identical physical duplicates).
2. **Cross-Partition Overlap in Conventional Splits:** 
   - In the **Original Kaggle split**, **98.81%** (500/506) of test radiographs share an image-derived visual family with training images, and **97.04%** (491/506) share an exact byte MD5 hash.
   - In the **Literature 70:10:20 benchmark**, **95.27%** (2,015/2,115) of test radiographs share a visual family with training, and **85.86%** (1,816/2,115) share an exact byte hash.
3. **Evaluation on Shared Test Radiographs ($N = 426$):** Evaluating ResNet-18 models on the exact subset of 426 test radiographs mutually present in both literature and clean test sets demonstrates a substantial performance divergence: 100.00% accuracy under the overlap-affected literature configuration versus **59.15%** under the family-disjoint configuration (paired McNemar $\chi^2 = 172.01$, $p = 2.70 \times 10^{-39}$).
4. **Zero Detected Overlap Under Applied Criteria:** The unified family-disjoint split exhibits zero detected cross-partition overlap across image-derived visual families, exact byte MD5 hashes, and decoded pixel matrices under the specified audit criteria.
5. **No Cross-Class Label Inconsistencies:** The audit verified **zero cross-class byte duplicates** and **zero cross-class uncompressed pixel duplicates** across the entire 10,581-image corpus.

> [!NOTE]
> Visual families represent **image-derived visual families** grouped algorithmically through filename lineage and multi-tier cryptographic and pixel matching; they do not represent clinically verified patient cohorts.

---

## 2. Repository Layout

```
kaggle-dataset-leak-free/
├── README.md
├── LICENSE
│
├── manifests/
│   ├── image_audit_manifest.csv        # Comprehensive image feature & hash ledger (10,581 rows)
│   ├── split_manifest.csv              # Four partition assignments across all 10,581 radiographs
│   ├── family_components.csv           # 657 image-derived visual-family components
│   ├── shared_426_test_cohort.csv      # 426 identical test radiographs evaluation cohort
│   └── cross_class_match_ledger.csv    # Multi-tier cross-class contradiction audit ledger
│
├── benchmark_results/
│   ├── partition_summary.csv           # Cross-split overlap comparison table (Stages 1-4)
│   ├── model_metrics_by_seed.csv       # Multi-seed ResNet-18 benchmark metrics (Seeds 42, 123, 456)
│   ├── per_image_predictions.csv       # Continuous model probabilities & predictions (N = 426)
│   └── shared_cohort_mcnemar.csv       # Paired 2x2 contingency table & McNemar statistics
│
└── documentation/
    ├── data_dictionary.md              # Column-by-column schema definitions & data types
    ├── audit_methodology.md            # Mathematical formulation of hashes, D4 dHash, & MILP
    └── reproduction_guide.md           # Dataset sourcing, partition usage, & replication guide
```

---

## 3. Directory & File Details

### A. Manifests (`manifests/`)
1. **`split_manifest.csv`** (10,581 rows): Maps each radiograph to its assignment across four configurations:
   - `original_kaggle_split`: Original Kaggle folders (Train: 9,246, Val: 829, Test: 506).
   - `literature_benchmark_split`: Standard literature benchmark (Train: 7,406, Val: 1,060, Test: 2,115).
   - `naive_stem_split`: Naive stem grouping (retains 19 cross-split byte leaks).
   - `unified_clean_milp_split`: Family-disjoint partition from HiGHS MILP (zero detected overlap).
2. **`image_audit_manifest.csv`** (10,581 rows): Radiograph-level catalog containing raw file MD5, decoded 8-bit BT.601 pixel matrix SHA-256, and visual-family identifiers.
3. **`family_components.csv`** (657 rows): Registry of 657 visual-family components spanning 1 to 218 images per component, confirming 100% diagnostic label purity.
4. **`shared_426_test_cohort.csv`** (426 rows): The 426 test radiographs common to both literature and clean test sets (195 fractured, 231 normal) with overlap annotations.
5. **`cross_class_match_ledger.csv`** (6 rows): Documents 0 cross-class MD5 matches, 0 pixel SHA-256 matches, 2 canonical dHash collisions (theta = 0; 14 images), 462 raw filename conflicts, and 74 stems.

### B. Benchmark Results (`benchmark_results/`)
1. **`partition_summary.csv`**: Macro-level summary of test size, class balance, and cross-split overlap percentages across all four stages.
2. **`model_metrics_by_seed.csv`**: ResNet-18 metrics across Seeds 42, 123, and 456 for all four configurations.
3. **`shared_cohort_mcnemar.csv`**: Paired $2 	imes 2$ contingency table ($a = 252, b = 174, c = 0, d = 0$) and Edwards continuity-corrected McNemar test ($\chi^2 = 172.01, p = 2.70 \times 10^{-39}$).
4. **`per_image_predictions.csv`** (426 rows): True continuous model prediction probabilities $P(Y = 1 \mid x)$ and binary predictions for each radiograph in the shared cohort (Stage 2 AUC: 100.00%, Stage 4 AUC: 62.00%).

### C. Documentation (`documentation/`)
1. **`data_dictionary.md`**: Complete variable codebook specifying variable names, data types, permitted values, and clinical/technical descriptions for all CSV files.
2. **`audit_methodology.md`**: Mathematical formulations of ITU-R BT.601 luminance extraction, difference hashing under the $D_4$ dihedral group, graph Union-Find clustering, and the HiGHS MILP optimization model.
3. **`reproduction_guide.md`**: Step-by-step guide to download the original Kaggle dataset, index radiographs using the manifests, and replicate benchmark analyses.

---

## 4. Citation & License

### Citation
```bibtex
@article{shikhrakar2026bfmrx,
  title={BFMRX Benchmark Audit: Image-Level Audit of Cross-Partition Overlap in a Kaggle Bone-Fracture Dataset},
  author={Shikhrakar, Arshi},
  year={2026}
}
```

### License
All manifests, benchmark outputs, and documentation in this repository are licensed under the Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
