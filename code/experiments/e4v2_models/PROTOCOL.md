# Two more models in the controlled leakage experiment (written 16 Dec 2026, before any full run)

**Reason:** Reviewer 3.2 suggested one or two more models. **Question:** does the effect of one exact or one altered copy also appear in MobileNetV3-Large and DenseNet-121?

- Same image pairs, training settings and statistics as E4_v2. Only the model changes. ImageNet starting weights.
- Rotation 0 only: all 123 families, each tested once; 5 folds; seeds 0 and 1; 3 conditions. 30 runs per model, 60 in total.
- The earlier plan was 40 runs in E4. It was changed before any run, because E4 cannot separate exact from altered copies.
- Primary result: last epoch. Each model is analyzed separately, with the E4_v2 code. Models are not ranked and no other models will be added.
- Both models are reported whatever the result. An interval that includes zero is reported as inconclusive.
- ResNet-18 used 3 rotations, so its estimate is more precise. For a like-for-like view, ResNet-18 rotation 0 is also shown.
- Order: run, check, then analyze. No accuracy is viewed before the check passes.
- A 2-epoch technical test of one run per model was made in a temporary folder to confirm that the code works. Its accuracy was not viewed.
- If the repeat search (`search_check/`) finds a new duplicate link between a test image and its training set here, the affected pairs are listed and the analysis is repeated without them.

Start (after training and the repeat search, from the main folder):
`nohup caffeinate -i python3 -W ignore scripts/e4v2_models.py run > experiments/e4v2_models/run.log 2>&1 &`
