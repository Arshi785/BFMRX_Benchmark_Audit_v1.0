# Final evaluation protocol (written 16 Dec 2026, before any run)

- Model and settings as in the submitted paper: ResNet-18 (ImageNet weights), 128x128, AdamW 1e-4, batch 64, horizontal flip. Changed: 30 epochs instead of 10, 5 seeds (0-4) instead of 3.
- Fixed splits: new split (`split_v2`), original, reconstructed literature, naive. The submitted family-disjoint split is superseded and not rerun.
- Main evaluation: 5-fold cross-validation over the 565 split-grouping units (`fold_v2`). About 12% of the remaining units per class form the validation set (seed 2026). 5 seeds per fold.
- Primary result: last epoch. Secondary: best validation AUROC epoch, as in the submitted paper.
- Metrics: accuracy, balanced accuracy, sensitivity, specificity, AUROC; mean and SD over seeds; 95% CI by bootstrap of duplicate families (582) in the test set, using predictions from all seeds.
- Splits have different test sets. Differences between them are descriptive; the effect of leakage is estimated by E4 and E4_v2 only.
- Reviewer 2.1: on the new split, also report accuracy for test images from families with 1, 2-10 and more than 10 images, and family-averaged accuracy.
- 45 runs. Each saves its image list, predictions, history and weights. No results are summarized until all runs pass the integrity check.
