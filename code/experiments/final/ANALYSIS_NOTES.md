# Analysis choices (written 16 Dec 2026, after training, before any accuracy was viewed)
PROTOCOL.md left these open:
- Cross-validation: each seed gives one prediction per image (5 folds together, 10,581 images). Accuracy, balanced accuracy, sensitivity and specificity use these pooled predictions at threshold 0.5. AUROC is calculated inside each fold and averaged, because scores of different models are not on one scale; pooled AUROC is also saved.
- Mean and SD (n-1) over 5 seeds. CI: 2,000 bootstrap samples of duplicate families, percentile method, metric averaged over seeds in each sample.
- Positive class: fractured (label 1), checked against the folder names.
- Family size = number of files of that duplicate family in the 10,581 files.
- A majority-class baseline is reported next to the results.
