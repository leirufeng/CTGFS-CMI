"""Train CTGFS-CMI on the supplied pair holdouts and export replayable 10D models."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from circpu import experiments_historical_stacking as historical
from circpu import experiments_snapshot_stacking as stacking
from circpu.data import load_fold
from circpu.experiments_ablation import ExperimentConfig, run_experiment
from predict_10d import DATASETS, ROOT, read_json, save_json, stacking_probability

VARIANT = "snapshot_logits_structure_10d"


def fit(dataset, index, device, protocol, work):
    """Use the original two training implementations, never archived test predictions."""
    if protocol == "shared":
        settings, inputs, sources = historical.historical_arguments()
        result = historical.train_one(dataset, index, work, device, settings, inputs, sources)
        source = work / "results" / dataset / f"fold{index}"
        return source, source / "snapshots", result, settings, result["validation_role"]

    if protocol != "disjoint":
        raise ValueError(f"Unknown validation protocol: {protocol}")
    data = load_fold(dataset, index, ROOT, torch.device(device))
    neural, source = work / "neural", work / "stacking"
    trained = run_experiment(data, neural, ExperimentConfig())
    result = stacking.fit_and_score(neural, source, dataset, index, "fivefold")
    settings = dict(trained["config"], sequence_encoder="transformer", eval_batch_size=8192)
    result["epochs_run"] = trained["epochs_run"]
    return source, neural, result, settings, "disjoint_selection_and_stacker_fit"


def export(dataset, index, protocol, folder, fitted):
    source, weights, result, settings, role = fitted
    params = read_json(source / "stackers.json")[VARIANT]
    metrics = result["variants"][VARIANT]["test"]
    folder.mkdir()
    with np.load(source / "predictions.npz") as arrays:
        saved = {"snapshot_epochs": arrays["snapshot_epochs"]}
        for part in ("validation", "test"):
            key = f"snapshot_{part}_probabilities"
            for k in (key, f"{part}_structure", f"{part}_pairs", f"{part}_labels"):
                saved[k] = arrays[k]
            scores = stacking_probability(saved[key], saved[f"{part}_structure"], params)
            np.testing.assert_allclose(scores, arrays[f"{VARIANT}_{part}"], atol=1e-12, rtol=0)
            saved[f"stacking_10d_{part}_probabilities"] = scores
        indices = np.arange(len(saved["validation_labels"]))
        if protocol == "disjoint":
            select, meta = arrays["selection_indices"], arrays["meta_indices"]
            np.testing.assert_array_equal(np.sort(np.r_[select, meta]), indices)
        else:
            select = meta = indices
        np.savez_compressed(folder / "predictions.npz", **saved,
                            selection_indices=select, meta_indices=meta)
    for rank in range(1, 6):
        name = f"snapshot_rank{rank}.pt"
        raw = torch.load(weights / name, map_location="cpu", weights_only=True)
        torch.save({"dataset": dataset, "fold": index, "rank": rank,
                    "state_dict": raw["state_dict"], "protocol": protocol,
                    "settings": settings}, folder / name)
    save_json(folder / "stacker_10d.json", params)
    save_json(folder / "metadata.json", {
        "dataset": dataset, "fold_one_based": index + 1, "checkpoint_fold_zero_based": index,
        "settings": settings, "validation_role": role, "protocol": protocol,
        "n_selection": len(select), "n_meta": len(meta),
        "n_overlap": len(np.intersect1d(select, meta)),
        "snapshot_epochs_one_based": (saved["snapshot_epochs"] + 1).tolist(),
        "epochs_run": result["epochs_run"], "threshold": 0.5, "test_metrics": metrics,
    })
    if protocol == "shared":
        curve = read_json(source / "legacy_result.json")["logs"]
    else:
        curve = read_json(weights / "learning_curve.json")
    save_json(folder / "learning_curve.json", curve)
    return metrics


def train_fold(dataset, fold, device, protocol, model_root):
    parent = (model_root / dataset).resolve()
    target = parent / f"fold{fold}"
    if target.exists():
        raise FileExistsError(f"{target} already exists. Choose another --output-dir.")
    parent.mkdir(parents=True, exist_ok=True)
    # Inherit the output folder's access permissions, also on Windows. Python's
    # private temporary directory ACL would otherwise follow the renamed model.
    work = parent / f".staging-{uuid4().hex}"
    work.mkdir()
    try:
        fitted = fit(dataset, fold - 1, device, protocol, work)
        metrics = export(dataset, fold - 1, protocol, work / "model", fitted)
        (work / "model").rename(target)
    finally:
        if work.resolve() == work and work.parent == parent:
            shutil.rmtree(work)
    print(json.dumps({"dataset": dataset, "fold": fold, "protocol": protocol,
                      "model_dir": str(target), "test": metrics}), flush=True)


def summarize(folder, protocol):
    rows = []
    for ds in DATASETS:
        for fold in range(1, 6):
            path = folder / "models" / ds / f"fold{fold}" / "metadata.json"
            if not path.is_file():
                continue
            meta = read_json(path)
            if (meta["dataset"], meta["fold_one_based"], meta["protocol"]) != (ds, fold, protocol):
                raise ValueError(f"Wrong model or protocol in {path}")
            rows.append({"dataset": ds, "fold": fold, "protocol": protocol, **meta["test_metrics"]})
    with (folder / "per_fold_metrics_10d.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=["shared", "disjoint"],
                        help="shared uses the same validation pairs twice; disjoint uses stratified halves")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "training")
    args = parser.parse_args()
    folder = args.output_dir.resolve() / args.protocol
    if folder.is_relative_to((ROOT / "models").resolve()):
        parser.error("Use an output directory outside the released models/")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a compatible PyTorch build.")
    torch.set_num_threads(4)
    for dataset in dict.fromkeys(args.datasets):
        for fold in dict.fromkeys(args.folds):
            train_fold(dataset, fold, args.device, args.protocol, folder / "models")
            summarize(folder, args.protocol)


if __name__ == "__main__":
    main()
