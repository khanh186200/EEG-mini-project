"""Benchmark the ML1 spatial-linear pipelines on one EEG epoch at a time."""

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_latency_benchmark(
    data_dir: Path, splits_dir: Path, *, warmup: int = 20, runs: int = 500, seed: int = 42,
    synthetic: bool = False,
) -> dict:
    import numpy as np
    import pandas as pd

    from scripts.evaluation.benchmark_latency_ml2 import _summarize_timings
    from scripts.evaluation.synthetic_eeg import N_TRAIN, make_synthetic_eeg
    from scripts.training.ml1.spatial_linear import get_spatial_linear_models
    from src.models.ml2_erp import load_protocol_folds

    if synthetic:
        epochs, labels = make_synthetic_eeg(seed)
        train_idx = np.arange(N_TRAIN)
        test = np.broadcast_to(epochs[-1:] * 1e6, (warmup + runs, *epochs.shape[1:]))
    else:
        epochs = np.load(data_dir / "X_clean.npy", mmap_mode="r")
        metadata = pd.read_csv(data_dir / "metadata.csv", dtype={"trial_uid": str})
        labels = metadata["label" if "label" in metadata.columns else "y"].to_numpy(dtype=int)
        if len(epochs) != len(labels):
            raise ValueError("X_clean.npy and metadata.csv have different row counts")
        trial_sha = hashlib.sha256("\n".join(metadata["trial_uid"]).encode()).hexdigest()
        _, folds, _ = load_protocol_folds(splits_dir, "cs5", expected_sha256=trial_sha)
        fold = next(fold for fold in folds if fold["fold"] == 0)
        train_idx = fold["train_idx"]
        test_idx = fold["test_idx"][:warmup + runs]
        if len(test_idx) < warmup + runs:
            raise ValueError("ML1 fold 0 has too few test epochs for the requested warm-up and runs")
        test = epochs[test_idx] * 1e6
    models = get_spatial_linear_models(random_state=seed, baseline_decim=5)
    results = []
    with tempfile.TemporaryFile() as stream:
        train = np.memmap(stream, dtype=np.float32, mode="w+",
                          shape=(len(train_idx), *epochs.shape[1:]))
        for start in range(0, len(train_idx), 256):
            batch = train_idx[start:start + 256]
            train[start:start + len(batch)] = epochs[batch] * 1e6
        train_labels = labels[train_idx]
        for name, model in models.items():
            model.fit(train, train_labels)
            for epoch in test[:warmup]:
                model.predict_proba(epoch[None, ...])
            times_ms = []
            for epoch in test[warmup:]:
                trial = epoch[None, ...]
                start = time.perf_counter()
                model.predict_proba(trial)
                times_ms.append((time.perf_counter() - start) * 1000)
            results.append({
                "model_name": name, "device": "cpu", "batch_size": 1,
                "protocol_fit": "synthetic" if synthetic else "cs5_clean",
                "fold_fit": None if synthetic else 0, "n_train_samples": len(train_idx),
                "n_warmup": warmup, "n_runs": len(times_ms),
                **_summarize_timings(times_ms),
            })
        del train
    return {
        "protocol": "single_trial_inference_latency_end_to_end",
        "branch": "ML1",
        "input_kind": "synthetic EEG" if synthetic else "recorded EEG",
        "batch_size": 1,
        "input_shape": [1, *epochs.shape[1:]],
        "n_warmup": warmup,
        "n_runs": runs,
        "benchmarks": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--synthetic", action="store_true", help="Use generated EEG and proxy fits")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 2:
        parser.error("Warm-up must be nonnegative and at least two runs are required")

    payload = run_latency_benchmark(
        args.data_dir, args.splits_dir, warmup=args.warmup, runs=args.runs, seed=args.seed,
        synthetic=args.synthetic,
    )
    suffix = "_synthetic" if args.synthetic else ""
    output = args.output or ROOT / f"results/metrics/ml1/inference_latency_ml1{suffix}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for entry in payload["benchmarks"]:
        print(f"{entry['model_name']}: {entry['mean_ms']:.3f} ms/epoch "
              f"(median {entry['median_ms']:.3f}, p95 {entry['p95_ms']:.3f})")
    print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
