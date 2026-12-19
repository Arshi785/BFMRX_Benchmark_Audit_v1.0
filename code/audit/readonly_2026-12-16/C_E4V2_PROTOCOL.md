# E4_v2 protocol (proposed, not run)

**Question (Reviewer 2.3):** how much does one exact copy, or one altered copy, of a test image in training raise accuracy on that image?

| Condition | Block added to the same base set |
|---|---|
| Unrelated | one image from each of k other families, same classes |
| Exact | the test image's own file, once (byte-identical) |
| Altered | one verified altered copy of the test image, never identical in bytes or pixels |

- **Units:** 123 families have a verified altered copy (65 non-fractured, 58 fractured). Each is tested once per rotation with one image.
- **Sampling:** 3 rotations x 5 folds. 24-25 test families per fold. All other images of test and donor families are left out of training and validation. The altered copy is drawn from direct links, preferring NCC64 < 0.98 (336 of 369 pairs; the other 33 are light edits and are flagged).
- **Matched across conditions:** base, validation, test, number of images, classes, source families per block, steps per epoch.
- **Seeds:** design seed `[2026, rotation]`. Training seeds 0 and 1, the same for all three conditions (same starting weights and batch order).
- **Runs:** 3 x 5 x 2 x 3 = 90, ResNet-18, same settings as E4, 30 epochs. The last epoch is the primary result, so validation cannot favor a condition. Each run must save its training list and checksum.

## Analysis, fixed in advance
1. For each family, average correctness over rotations and seeds in each condition. Family is the unit (n = 123).
2. Primary: exact minus unrelated, and altered minus unrelated. Secondary: exact minus altered.
3. 95% CI: bootstrap of families, 10,000 draws. P-value: family-level sign-flip permutation; Holm correction for the two primary tests.
4. Report every fold and seed. Sensitivity: best-validation epoch; clear alterations only; mean predicted probability of the true class.
5. Report exact minus altered as inconclusive if its interval includes zero. Expected half-width is about 6-10 points, so small differences cannot be resolved.

## Limits
One copy per image among about 2,200 training images is a weaker dose than in the real splits, where a test image often has many relatives.
The result covers families that have altered copies, not single-image families. Training sets share images across folds; the family bootstrap does not capture all of that.

Files: `C1_E4v2_pairs_manifest.csv`, `C2_E4v2_base_val_manifest.csv`, `C3_E4v2_design_checks.csv`, `c_e4v2_design.py`.
