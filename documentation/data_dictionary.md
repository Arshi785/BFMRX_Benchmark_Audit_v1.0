# Data Dictionary: BFMRX Benchmark Audit — v1.0

This data dictionary formally describes the schema, variable definitions, data types, permitted values, and semantic interpretations for all manifest and benchmark result files in this repository.

---

## 1. `manifests/split_manifest.csv` (10,581 rows)

The master multi-partition mapping linking each radiograph to its assignment across four benchmark configurations.

| Column | Data Type | Permitted Values / Format | Description |
| :--- | :--- | :--- | :--- |
| `image_id` | Integer | `1` to `10581` | Unique primary key identifying the radiograph record. |
| `filename` | String | Filename with extension (e.g. `0.jpg`, `IMG_0442.jpeg`) | Raw image filename as distributed in the Kaggle archive. |
| `relative_path` | String | e.g. `train/fractured/0.jpg` | Relative path within the original Kaggle folder hierarchy. |
| `ground_truth` | String | `'fractured'`, `'not fractured'` | Primary diagnostic classification string. |
| `class` | String | `'fractured'`, `'not fractured'` | Exact alias of `ground_truth`. |
| `label` | Integer | `1`, `0` | Binary diagnostic label (`1` = fractured, `0` = not fractured). |
| `original_kaggle_split` | String | `'train'`, `'val'`, `'test'` | Partition in the original Kaggle repository (Train: 9,246, Val: 829, Test: 506). |
| `original_split` | String | `'train'`, `'val'`, `'test'` | Alias of `original_kaggle_split`. |
| `literature_benchmark_split`| String | `'train'`, `'val'`, `'test'` | Standard 70:10:20 literature benchmark partition (Train: 7,406, Val: 1,060, Test: 2,115). |
| `new_split` | String | `'train'`, `'val'`, `'test'` | Alias of `literature_benchmark_split`. |
| `naive_stem_split` | String | `'train'`, `'val'`, `'test'` | Partition from naive regex stem deduplication (retains 19 residual cross-split byte leaks). |
| `exact_leakfree_split` | String | `'train'`, `'val'`, `'test'` | Alias of `naive_stem_split`. |
| `unified_clean_milp_split` | String | `'train'`, `'val'`, `'test'` | Optimized family-disjoint partition from HiGHS MILP (0.00% detected cross-split overlap). |
| `unified_leakfree_split` | String | `'train'`, `'val'`, `'test'` | Alias of `unified_clean_milp_split`. |

---

## 2. `manifests/image_audit_manifest.csv` (10,581 rows)

Low-level radiographic catalog containing file digests, uncompressed pixel matrix hashes, and visual-family identifiers.

| Column | Data Type | Permitted Values / Format | Description |
| :--- | :--- | :--- | :--- |
| `image_id` | Integer | `1` to `10581` | Unique primary key. |
| `filename` | String | Image filename | Raw filename string. |
| `relative_path` | String | Relative path | Archive relative path. |
| `class` | String | `'fractured'`, `'not fractured'` | Diagnostic classification. |
| `ground_truth` | String | `'fractured'`, `'not fractured'` | Alias of `class`. |
| `label` | Integer | `1`, `0` | Binary integer label. |
| `original_split` | String | `'train'`, `'val'`, `'test'` | Kaggle author partition. |
| `original_kaggle_split` | String | `'train'`, `'val'`, `'test'` | Alias of `original_split`. |
| `literature_split` | String | `'train'`, `'val'`, `'test'` | Literature benchmark partition. |
| `literature_benchmark_split`| String | `'train'`, `'val'`, `'test'` | Alias of `literature_split`. |
| `new_split` | String | `'train'`, `'val'`, `'test'` | Alias of `literature_split`. |
| `clean_milp_split` | String | `'train'`, `'val'`, `'test'` | HiGHS MILP clean partition. |
| `unified_clean_milp_split` | String | `'train'`, `'val'`, `'test'` | Alias of `clean_milp_split`. |
| `unified_leakfree_split` | String | `'train'`, `'val'`, `'test'` | Alias of `clean_milp_split`. |
| `md5` | String | 32-character hexadecimal | MD5 digest of raw image file bytes. |
| `pixel_sha256` | String | 64-character hexadecimal | SHA-256 digest of decoded 8-bit ITU-R BT.601 uncompressed luminance pixel matrix. |
| `family_id` | String | `<class>___<canonical_stem>` (e.g. `fractured___0`, `not fractured___102`) | Image-derived visual-family component identifier. |

---

## 3. `manifests/family_components.csv` (657 rows)

Registry of all 657 image-derived visual-family connected components.

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `family_id` | String | Component identifier in format `<class>___<stem>` (e.g. `fractured___0`, `not fractured___patient_1`). |
| `total_images` | Integer | Total number of physical radiographs in this family (range: 1 to 218). |
| `num_fractured` | Integer | Number of fractured radiographs in this family. |
| `num_normal` | Integer | Number of non-fractured radiographs in this family. |
| `canonical_stem` | String | Invariant base filename stem representing the patient series. |
| `assigned_split` | String | Partition assigned by HiGHS MILP (`train`: 445 families, `val`: 128 families, `test`: 84 families). |
| `has_exact_duplicates` | Integer (0/1) | `1` if any radiographs in this family share an exact byte MD5 hash; `0` otherwise. |

---

## 4. `manifests/shared_426_test_cohort.csv` (426 rows)

Evaluation cohort of 426 test radiographs mutually present in both Stage 2 (literature) and Stage 4 (clean) test partitions.

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `image_id` | Integer | Unique identifier matching `split_manifest.csv`. |
| `filename` | String | Image filename. |
| `relative_path` | String | Archive relative path. |
| `ground_truth` | String | Diagnostic class (195 fractured, 231 normal). |
| `class` | String | Alias of `ground_truth`. |
| `label` | Integer | Binary label (`1` = fractured, `0` = normal). |
| `stage2_lit_leak_family` | Integer (0/1) | `1` if radiograph shares a visual family with Stage 2 training (412/426 = 96.71%). |
| `stage2_lit_leak_byte` | Integer (0/1) | `1` if radiograph shares an exact MD5 hash with Stage 2 training (376/426 = 88.26%). |
| `stage4_clean_leak_family`| Integer (0/1) | `0` (zero detected visual family overlap in Stage 4). |
| `stage4_clean_leak_byte` | Integer (0/1) | `0` (zero detected exact byte overlap in Stage 4). |

---

## 5. `manifests/cross_class_match_ledger.csv` (6 rows)

Audit ledger documenting cross-class duplicate checks across five descriptor tiers.

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `audit_tier` | String | Hierarchy level (Tier 1: MD5, Tier 2: Pixel SHA-256, Tier 3a: dHash theta=0, Tier 3b: dHash theta<=5, Tier 4: Filename, Tier 5: Stem). |
| `comparison_descriptor` | String | Mathematical descriptor evaluated. |
| `resolution_domain` | String | Feature extraction domain. |
| `cross_class_matches` | Integer | Count of unique descriptors appearing in both diagnostic classes. |
| `affected_images` | Integer | Number of physical radiographs involved. |
| `interpretation_and_handling` | String | Methodological interpretation and handling rationale. |

---

## 6. `benchmark_results/` Files

1. **`partition_summary.csv`**: Summary of sample sizes, class balance, visual family counts, and cross-split overlap percentages across Stages 1–4.
2. **`model_metrics_by_seed.csv`**: ResNet-18 benchmark performance metrics (Accuracy, Sensitivity, Specificity, Precision, F1-Score, AUROC) across Seeds 42, 123, and 456.
3. **`shared_cohort_mcnemar.csv`**: Paired $2 \times 2$ contingency matrix ($a = 252$, $b = 174$, $c = 0$, $d = 0$) and continuity-corrected McNemar statistic ($\chi^2 = 172.01$, $p = 2.70 \times 10^{-39}$).
4. **`per_image_predictions.csv`**: Model prediction outputs for each radiograph in the 426 shared cohort:
   - `stage2_lit_pred` (int): Predicted binary class from Stage 2 model (Seed 42).
   - `stage2_lit_prob` (float): Softmax probability $P(Y = 1 \mid x)$ from Stage 2 model.
   - `stage4_clean_pred` (int): Predicted binary class from Stage 4 model (Seed 42).
   - `stage4_clean_prob` (float): Softmax probability $P(Y = 1 \mid x)$ from Stage 4 model.
