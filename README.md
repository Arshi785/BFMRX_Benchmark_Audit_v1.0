# BFMRX Benchmark Audit, version 2.0

Split, folds, image links, saved predictions and code for an audit of the Kaggle Multi-Region Bone Fracture Classification Dataset (10,581 radiographs).

**Authors:** Arshi Sheikh, Shailendra Singh

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25409257.svg)](https://doi.org/10.5281/zenodo.25409257)

Version 2.0: doi:10.5281/zenodo.25409257. All versions: doi:10.5281/zenodo.24078681.

**Use version 2.0, not 1.0.** The split in version 1.0 still had altered copies between its parts. See `CHANGES_SINCE_V1.md`.

## Start here
Most users need one file: `split/bfmrx_split_and_folds_v2.csv`. It has one row per image. Join it to your Kaggle download by `relative_path`.

| Need | Column |
|---|---|
| One fixed split (7,406 / 1,060 / 2,115 images) | `family_disjoint_split` |
| Five-fold cross-validation | `cv_fold` (0-4) |
| Your own split | keep every `split_group` whole |

## Contents
| Path | Content |
|---|---|
| `split/` | Split and folds; 582 duplicate families; all image links with their evidence; labels of 240 pairs by three readers |
| `code/inputs/`, `code/rebuild_v2/` | File and pixel fingerprints; all candidate pairs; final links |
| `code/gate/`, `code/analysis/` | Recall on 240 constructed copies; matches between classes; perceptual-hash thresholds |
| `code/search_check/` | Repeated search and wider search |
| `code/experiments/final/` | ResNet-18 on four partitions and in cross-validation: predictions, histories, results |
| `code/experiments/e4v2/` | Controlled experiment, ResNet-18 (90 runs) |
| `code/experiments/e4v2_models/` | Controlled experiment, MobileNetV3-Large and DenseNet-121 (60 runs) |
| `code/experiments/e4/` | Earlier exploratory experiment (60 runs) |
| `code/scripts/`, `code/matching/`, `code/tests/` | Code and unit tests |
| `DATA_DICTIONARY.md` | Meaning of the columns |
| `CHECKSUMS_SHA256.txt` | Checksum of every file |

Images and model weights are not included. Images must be downloaded from Kaggle.

## Limits
- The split has no detected duplicate links between its parts under the main search. It is **not** a patient-level split: the dataset has no patient identifiers.
- Links were found by software. Three readers (software developers, not authors) labeled 240 pairs; the majority decided 238, and the links agreed with all 238. Difficult pairs were oversampled, so this is not an error rate for the dataset. In the main search, 96.7% of 240 constructed copies were found, but only 80% of copies with several changes.
- A wider search, run after training, added one duplicate link that crosses the split. It joins a left and a right wrist with different side markers and was judged a false match.
  It also added 21 weaker associations; 7 join training and test images. They are in `code/search_check/wide_new_links.csv`. The split was not changed.
- Fracture labels come from the dataset and were not checked.
- Two protocol files mention reviewer numbers. They are kept exactly as written before the runs.

## Run the code
Python 3.10. From `code/`:

```
pip install -r requirements.txt
python setup_images.py --images "/path/to/Bone_Fracture_Binary_Classification"
```

The second command checks all 10,581 files against their MD5 values. To repeat only the analysis of the saved predictions, no images are needed: add `--skip-check` and give any folder name.

| Step | Command | Needs images |
|---|---|---|
| Results of the partitions | `python scripts/final_analyze.py` | No |
| Controlled experiment | `python scripts/e4v2_analyze.py` and `python scripts/e4v2_models.py analyze` | No |
| Families and split | `python scripts/rebuild_02_split.py` | No |
| Unit tests | `python -m pytest -q` | No |
| Full search (about 1 hour on 10 cores) | `python scripts/rebuild_01_search_pairs.py` | Yes |
| Training | `python scripts/final_run.py`, `python scripts/e4v2_run.py`, `python scripts/e4v2_models.py run` | Yes |

`final_verify.py`, `e4v2_verify.py` and `e4v2_models.py check` also need the model weights, so they work only after you train the models yourself.
Training skips a run when its prediction file exists. To train again, first move the saved `predictions` folders away.
The split solver has a time limit of 120 seconds, so a slower computer may return a different split. The published split is the file in `split/`.

## Citation
Please cite the dataset and the article.

Dataset (this version): Sheikh A, Singh S. BFMRX Benchmark Audit: Dataset Audit Manifests and Benchmark Evaluation Resource for the Kaggle Multi-Region Bone Fracture Dataset. Version 2.0. Zenodo; 2026. doi:10.5281/zenodo.25409257.

Article: Sheikh A, Singh S. Kaggle Bone Fracture Radiograph Benchmark: Extensive Data Leakage and Family-Disjoint Partitioning. Manuscript under review, 2026.

```bibtex
@misc{sheikh2026bfmrx_data,
  title     = {{BFMRX} Benchmark Audit: Dataset Audit Manifests and Benchmark Evaluation Resource for the Kaggle Multi-Region Bone Fracture Dataset},
  author    = {Sheikh, Arshi and Singh, Shailendra},
  year      = {2026},
  version   = {2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25409257}
}

@unpublished{sheikh2026bfmrx,
  title  = {Kaggle Bone Fracture Radiograph Benchmark: Extensive Data Leakage and Family-Disjoint Partitioning},
  author = {Sheikh, Arshi and Singh, Shailendra},
  note   = {Manuscript under review},
  year   = {2026}
}
```

The images belong to the Kaggle dataset by Rodrigo M (Bone Fracture Multi-Region X-ray Data, 2024) and are not part of this release.

## License
CC BY 4.0 (see `LICENSE`). The Kaggle images keep their own license.
