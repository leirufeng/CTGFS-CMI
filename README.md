# CTGFS-CMI

[中文说明](README_中文.md)

Predict circRNA–miRNA associations from RNA sequences and a bipartite training graph. This repository includes three benchmarks, the 75 released PyTorch checkpoints, 15 fitted logistic stackers, saved predictions and [per-split test metrics](metrics/per_fold_metrics_10d.csv).

## Set up

Use Python 3.10 in a fresh environment, from the root of a complete clone. The tested package versions are in [requirements.txt](requirements.txt). For GPU execution, use a PyTorch 2.8.0 build compatible with your CUDA driver. The commands below also work with `--device cpu`. Device selection is automatic if omitted.

```bash
python -m pip install -r requirements.txt
python predict_10d.py verify
python -m unittest discover -s tests -v
```

Verification checks the release manifest, recomputes stacked scores from archived snapshot predictions, and compares all seven test metrics with the saved metadata and CSV. It does not run the neural networks. Keep original file bytes and line endings when copying this repository.

## Run the released weights

```bash
python predict_10d.py evaluate --datasets CMI-9589 --folds 1
python predict_10d.py evaluate
```

The first command evaluates one holdout. The second runs all 15. Each model uses five checkpoint files and the corresponding `stacker_10d.json`. Scores, metrics and differences from the archived predictions are written under `outputs/reevaluation/`. No fitting occurs. The command evaluates the supplied test pairs in their original node order.

## Train from scratch

Select a validation protocol explicitly. Both commands below train on the first supplied CMI-9589 split, with no need for precomputed neural outputs.

```bash
python train_10d.py --protocol shared --datasets CMI-9589 --folds 1
python train_10d.py --protocol disjoint --datasets CMI-9589 --folds 1
```

| Protocol | Early stopping and checkpoint selection | Logistic regression fitting |
| --- | --- | --- |
| `shared` (released weights) | Entire validation set | Same validation set |
| `disjoint` | Stratified half of validation | Remaining half only |

Each dataset has five predefined pair holdouts, approximately 80% training, 10% validation and 10% test. The five test sets are disjoint and cover about half of the sampled benchmark pairs in total. Unlabelled pairs are treated as benchmark negatives. Only training positives form the graph. The test labels do not determine checkpoint selection, stacker fitting or the fixed 0.5 threshold.

Both paths select five epochs from one trajectory by the mean of validation AUROC and average precision (AP). Logistic regression uses five individual logits followed by five training-graph statistics. The snapshots are not averaged in the 10D model. The legacy `aupr` field records scikit-learn average precision.

Omit both filters to train all 15 models. Pass `--output-dir` to select another base directory. For example, to train all disjoint models in a separate run:

```bash
python train_10d.py --protocol disjoint --output-dir outputs/full
```

Each run creates `<base>/<protocol>/per_fold_metrics_10d.csv` and `<base>/<protocol>/models/<dataset>/fold<N>/`. The default base is `outputs/training`. Completed folds are protected against overwriting. New prediction archives include the validation row indices for both roles, and metadata records their counts and overlap. The supplied `models/` remain unchanged. Training is stochastic and may yield different selected epochs and metrics even with fixed seeds.

To replay the new disjoint model from the one-split example:

```bash
python predict_10d.py evaluate --models-dir outputs/training/disjoint/models --datasets CMI-9589 --folds 1
```

By default this writes to `outputs/training/disjoint/reevaluation/`. Use `--output-dir` on the evaluation command to change this destination.

## Historical training entry point

The original shared-validation runner remains available. It computes both a 6D control and the 10D model on the same checkpoints. The 10D row is `snapshot_logits_structure_10d`.

```bash
python -m circpu.experiments_historical_stacking preflight
python -m circpu.experiments_historical_stacking worker --device cuda:0
python -m circpu.experiments_historical_stacking summarize
```

Use `--device cpu` on systems without CUDA. This runner uses **zero-based** data file indices 0–4 and writes under `outputs/historical_protocol_6d_10d_20261103/`. The top-level training and evaluation commands both use **one-based** folds 1–5. The source package is `circpu`. Imports through `codes` remain available for older scripts. For new 10D runs use the top-level commands above, which use the included `5fold_CV` files.
