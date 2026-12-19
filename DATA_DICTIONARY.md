# Data dictionary

## `split/bfmrx_split_and_folds_v2.csv` (10,581 rows, one per image)
| Column | Meaning |
|---|---|
| `image_id` | Number of the image, 1 to 10581 (same as version 1.0) |
| `filename`, `relative_path` | Name and path in the Kaggle download |
| `class`, `label` | Dataset label; 1 = fractured, 0 = not fractured |
| `md5` | MD5 of the file; equal values mean identical files |
| `duplicate_family` | Duplicate family (582). Families are connected through exact, correlation or registration links |
| `split_group` | Group kept whole in the split (565): families, some joined by weaker associations |
| `family_disjoint_split` | New split: train, val, test |
| `cv_fold` | Fold 0 to 4 in which the image is tested |
| `original_split` | Split in the Kaggle download |
| `literature_split` | Our reconstruction of the published 70:10:20 split |
| `naive_split` | Split by simplified filename |

## `split/duplicate_families_v2.csv` (582 rows)
`images`, `distinct_files`, `fractured` and `not_fractured` are counts. The other columns are as above.

## `split/image_links_v2.csv` (one row per link between two distinct files)
| Column | Meaning |
|---|---|
| `image_id_a`, `filename_a`, `md5_a` (and `_b`) | The two files; the first image with that MD5 is shown |
| `rule` | `exact`: same pixels. `ncc64`: correlation of at least 0.98. `sift_registered`: local features with registration. `lineage_plus_sift` and `possible_same_exam`: weaker associations |
| `duplicate` | True for the first three rules. False: used only to keep images together |
| `n_inliers` | Agreeing local-feature points |
| `reg_ncc`, `reg_ssim`, `reg_grad_ncc` | Correlation, structural similarity and gradient correlation after alignment |
| `ncc64` | Best correlation of the 64 x 64 images over eight orientations |
| `reflected`, `rotation_deg` | Estimated mirroring and rotation |

## Predictions
| Column | Meaning |
|---|---|
| `p_last`, `p_best` | Probability of fracture after the last epoch (primary) and at the best validation epoch |
| `config` | Partition (`original`, `literature`, `naive`, `new`) or fold (`cv0` to `cv4`) |
| `condition` | Image added to training: `unrelated`, `altered` or `exact` |
| `family`, `duplicate_family` | Duplicate family |
| `family_v2` | Same as `split_group` |
| `rotation`, `fold`, `seed` | Design of the controlled experiment and random seed |
| `alteration` | `clear` if the altered copy differs clearly from the test image |
| `image_list_sha256`, `training_list_sha256` | Checksum of the list of training files |

In `code/`, `family_strict` is the duplicate family and `family_v2` the split group.

## `split/human_labels_240_pairs.csv` (240 rows)
| Column | Meaning |
|---|---|
| `pair_id`, `image_id_a`, `image_id_b` | The pair and its two images |
| `stratum` | Sampling stratum (perceptual-hash distance, correlation, filename stem, or random control) |
| `reader_1` to `reader_3` | Label chosen by each reader, working alone |
| `majority` | `copy` or `distinct` if at least two readers agreed; otherwise `unresolved` |
| `unanimous` | All three gave the same answer (copy or distinct) |
| `direct_link`, `same_family` | Whether the final rule links the two files directly, or puts them in the same duplicate family |
| `dhash_distance` | Perceptual-hash distance, for comparison |

`human_label_results.json` holds the agreement and scores.
