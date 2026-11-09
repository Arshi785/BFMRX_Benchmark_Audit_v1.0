# Dataset Usage & Replication Guide: BFMRX Benchmark Audit

This guide explains how to acquire the underlying public radiography files, map them to the provided frozen audit manifests, implement leak-free partitioning in deep learning pipelines, and replicate the reported benchmark analyses.

---

## 1. Sourcing the Underlying Radiography Data

The manifests in this repository audit and partition the publicly available Kaggle Multi-Region Bone Fracture Dataset:
- **Dataset Title:** Bone Fracture Binary Classification
- **Dataset Source:** Kaggle (`https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data`)
- **License:** Open Data Commons Attribution License (ODC-By v1.0)
- **Total Physical Files:** 10,581 radiographs distributed across `train/`, `val/`, and `test/` folders with `fractured/` and `not fractured/` subdirectories.

---

## 2. Manifest Organization & Interpretation

All partition mappings and audit metadata are located in the `manifests/` directory:
- **`manifests/split_manifest.csv`**: Contains all 10,581 records with filenames, relative directory paths, diagnostic labels, and assignment columns across all four experimental configurations:
  - `original_kaggle_split`: The published Kaggle split (9,246 train, 829 val, 506 test).
  - `literature_benchmark_split`: Standard literature 70:10:20 split (7,406 train, 1,060 val, 2,115 test).
  - `naive_stem_split`: Naive regex stem grouping (7,406 train, 1,060 val, 2,115 test).
  - `unified_clean_milp_split`: The clean, family-disjoint partition (7,406 train, 1,060 val, 2,115 test).
- **`manifests/image_audit_manifest.csv`**: Contains raw file MD5 digests and uncompressed 8-bit BT.601 pixel matrix SHA-256 digests.
- **`manifests/family_components.csv`**: Enumerates the 657 image-derived visual-family components and their assigned partitions.
- **`manifests/shared_426_test_cohort.csv`**: Specifies the 426 test radiographs common to both Stage 2 and Stage 4.

---

## 3. Integrating the Clean Partition into PyTorch / TensorFlow

To load radiographs without cross-partition visual family or byte leakage, use `manifests/split_manifest.csv` as your dataset index:

```python
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

DATA_ROOT = "/path/to/downloaded/Bone_Fracture_Binary_Classification"
MANIFEST_PATH = "manifests/split_manifest.csv"

# Load the split manifest
manifest_df = pd.read_csv(MANIFEST_PATH)

# Select desired partition ('train', 'val', or 'test') under the clean split
train_records = manifest_df[manifest_df['unified_clean_milp_split'] == 'train']
val_records   = manifest_df[manifest_df['unified_clean_milp_split'] == 'val']
test_records  = manifest_df[manifest_df['unified_clean_milp_split'] == 'test']

print(f"Clean Partition Counts: Train={len(train_records)}, Val={len(val_records)}, Test={len(test_records)}")

# PyTorch Dataset integration
class BoneFractureDataset(Dataset):
    def __init__(self, records_df, root_dir, transform=None):
        self.df = records_df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.root_dir, row['relative_path'])
        image = Image.open(img_path).convert("RGB")
        label = int(row['label']) # 1 = fractured, 0 = not fractured
        if self.transform:
            image = self.transform(image)
        return image, label
```

---

## 4. Replicating the 426-Image Paired Analysis

The paired statistical significance evaluation compares model predictions on the 426 test radiographs mutually evaluated in both Stage 2 (literature) and Stage 4 (clean HiGHS MILP):
1. **Cohort Specification:** Load `manifests/shared_426_test_cohort.csv` ($N = 426$, 195 fractured, 231 normal).
2. **Prediction Inspection:** Review individual prediction outputs in `benchmark_results/per_image_predictions.csv`.
3. **Contingency Matrix:** In `benchmark_results/shared_cohort_mcnemar.csv`:
   - Both models correct ($a$): 252 radiographs
   - Stage 2 correct only ($b$): 174 radiographs
   - Stage 4 correct only ($c$): 0 radiographs
   - Both models incorrect ($d$): 0 radiographs
4. **Continuity-Corrected McNemar Statistic:**
   $$\chi^2 = \frac{(|b - c| - 1)^2}{b + c} = \frac{(|174 - 0| - 1)^2}{174} = 172.0057, \quad p = 2.70 \times 10^{-39}$$
