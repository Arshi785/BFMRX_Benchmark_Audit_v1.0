# Changes since version 1.0

| Topic | Version 1.0 | Version 2.0 |
|---|---|---|
| Linking of altered copies | Perceptual hash (dHash) and filename groups | Image correlation, and local features with geometric registration |
| Duplicate families | 657 | 582 |
| Groups kept whole in the split | 657 families | 565 split groups (families plus weaker associations) |
| Family-disjoint split | 7 test and 12 validation images still had an altered copy in training | No detected duplicate links between parts in the main search |
| Cross-validation folds | None | Five |
| Training | 3 seeds | 30 epochs, 5 seeds |
| Controlled experiment | None | One exact or altered copy added to training; three architectures |
| Code | Not included | Included |

**Why dHash was replaced:** at distance 5 or less it matched 83,802 pairs of one fractured and one non-fractured file.

**Please do not use from version 1.0:** `unified_clean_milp_split`, `family_components.csv`, and the accuracy values. The original, literature and naive splits are the same in both versions.
