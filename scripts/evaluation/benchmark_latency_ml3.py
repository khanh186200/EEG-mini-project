"""Đo độ trễ suy luận single-trial End-to-End trên CPU cho ML3 (3 kịch bản)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import xgboost as xgb

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.metrics import _sanitize_json_value
from src.features.ml3_feature_store import W5_WINDOW_NAMES, compute_h4_wavelet_features
from src.features.ml3_features import (
    DEFAULT_TIME_WINDOWS,
    TemporalFeatureExtractor,
    WaveletConfig,
    WaveletFeatureExtractor,
)


def _measure(fn: Callable[[], Any], *, n_warmup: int, n_runs: int) -> Dict[str, float]:
    for _ in range(n_warmup):
        _ = fn()
    times_ms: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": mean_ms,
        "std_ms": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95.0)),
        "p99_ms": float(np.percentile(arr, 99.0)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "iqr_ms": float(q75 - q25),
        "throughput_epochs_per_sec": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }


def _fit_xgb_cpu(n_features: int, n_trees: int, seed: int) -> xgb.XGBClassifier:
    """Fit nhanh XGBoost depth=3 trên CPU để làm proxy suy luận đúng số chiều đặc trưng."""
    rng = np.random.default_rng(seed)
    X_syn = rng.standard_normal((64, n_features), dtype=np.float32)
    y_syn = np.zeros(64, dtype=np.int64)
    y_syn[:16] = 1
    rng.shuffle(y_syn)
    cols = np.linspace(0, n_features - 1, 200, dtype=int)
    X_syn[np.ix_(y_syn == 1, cols)] += 1.5

    clf = xgb.XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        device="cpu",
        n_estimators=n_trees,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=1.0,
        subsample=0.8,
        colsample_bytree=0.02,
        reg_alpha=0.1,
        reg_lambda=5.0,
        max_bin=16,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_syn, y_syn, verbose=False)
    clf.set_params(device="cpu", n_jobs=1)
    clf.get_booster().set_param({"device": "cpu", "nthread": 1})
    return clf


def run_latency_benchmark(
    output_path: Path = Path("results/metrics/ml3/inference_latency_ml3.json"),
    *,
    warmup: int = 50,
    runs: int = 500,
    wavelet_warmup: int = 3,
    wavelet_runs: int = 15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Đo đúng 3 kịch bản End-to-End CPU cho ML3 XGBoost."""
    x_epoch = np.random.default_rng(seed).standard_normal((1, 127, 251), dtype=np.float32)
    times_s = np.linspace(-0.2, 0.8, 251, dtype=np.float64)
    ch_names = [f"Ch{i + 1:03d}" for i in range(127)]
    w5_windows = [w for w in DEFAULT_TIME_WINDOWS if w.name in set(W5_WINDOW_NAMES)]

    temporal_ext = TemporalFeatureExtractor(times_s, ch_names, DEFAULT_TIME_WINDOWS)
    wavelet_ext = WaveletFeatureExtractor(times_s, ch_names, w5_windows, WaveletConfig())

    def extract_temporal(ep: np.ndarray) -> np.ndarray:
        vals, _ = temporal_ext.transform(ep, sampling_rate_hz=250.0)
        return np.ascontiguousarray(vals, dtype=np.float32)

    def extract_combined_w5(ep: np.ndarray) -> np.ndarray:
        t_vals = extract_temporal(ep)
        wav_raw, wav_names = wavelet_ext.transform(ep, sampling_rate_hz=250.0)
        h4_vals, _ = compute_h4_wavelet_features(
            wav_raw, wav_names, windows=W5_WINDOW_NAMES, include_gamma=False
        )
        return np.ascontiguousarray(np.concatenate([t_vals, h4_vals], axis=1), dtype=np.float32)

    clf_comb = _fit_xgb_cpu(10287, 300, seed)
    clf_temp = _fit_xgb_cpu(7112, 300, seed + 1)

    specs = [
        ("ML3 XGBoost combined_w5 (LOSO, 300 trees)", "combined_w5", 10287, 300, wavelet_warmup, wavelet_runs,
         lambda: clf_comb.predict_proba(extract_combined_w5(x_epoch), iteration_range=(0, 300))),
        ("ML3 XGBoost combined_w5 (Within, 150 trees)", "combined_w5", 10287, 150, wavelet_warmup, wavelet_runs,
         lambda: clf_comb.predict_proba(extract_combined_w5(x_epoch), iteration_range=(0, 150))),
        ("ML3 XGBoost temporal_only (LOSO, 300 trees)", "temporal", 7112, 300, warmup, runs,
         lambda: clf_temp.predict_proba(extract_temporal(x_epoch))),
    ]

    benchmarks: List[Dict[str, Any]] = []
    for name, fset, n_feat, n_trees, n_wu, n_rn, fn in specs:
        stats_d = _measure(fn, n_warmup=n_wu, n_runs=n_rn)
        benchmarks.append(
            {
                "model_name": name,
                "feature_set": fset,
                "n_features": n_feat,
                "n_trees": n_trees,
                "device": "cpu",
                "batch_size": 1,
                "input_shape": [1, 127, 251],
                "n_warmup": n_wu,
                "n_runs": n_rn,
                **stats_d,
            }
        )

    payload = _sanitize_json_value(
        {
            "protocol": "single_trial_inference_latency_end_to_end",
            "branch": "ML3",
            "device": "cpu",
            "batch_size": 1,
            "input_shape": [1, 127, 251],
            "xgboost_version": xgb.__version__,
            "cpu_name": platform.processor() or platform.machine(),
            "python_version": platform.python_version(),
            "benchmarks": benchmarks,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for b in benchmarks:
        print(f"{b['model_name']}: {b['mean_ms']:.3f} ± {b['std_ms']:.3f} ms (median {b['median_ms']:.3f}, p95 {b['p95_ms']:.3f})")
    print(f"Saved: {output_path}")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/metrics/ml3/inference_latency_ml3.json"))
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--wavelet-warmup", type=int, default=3)
    parser.add_argument("--wavelet-runs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_latency_benchmark(
        output_path=args.output,
        warmup=args.warmup,
        runs=args.runs,
        wavelet_warmup=args.wavelet_warmup,
        wavelet_runs=args.wavelet_runs,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
