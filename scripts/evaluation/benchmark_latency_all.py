"""Run the single-trial inference latency benchmarks for ML1–ML3 and DL1–DL2."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
BENCHMARKS = {
    "ML1": ("benchmark_latency_ml1.py", "spatial-linear pipeline", "synthetic EEG"),
    "ML2": ("benchmark_latency_ml2.py", "feature extraction + classifier", "synthetic EEG"),
    "ML3": ("benchmark_latency_ml3.py", "feature extraction + proxy XGBoost", "synthetic EEG"),
    "DL1": ("benchmark_latency_dl1.py", "forward pass with initialized weights", "synthetic EEG"),
    "DL2": ("benchmark_latency.py", "forward pass with initialized weights", "synthetic EEG"),
}


def run_script(script, args, output, extra=()):
    command = [
        sys.executable, "-X", "utf8", str(SCRIPTS / script), "--output", str(output),
        "--warmup", str(args.warmup), "--runs", str(args.runs), *extra,
    ]
    result = subprocess.run(command, cwd=ROOT, stderr=subprocess.PIPE,
                            encoding="utf-8", errors="replace")
    if result.returncode:
        details = result.stderr.strip().splitlines()
        reason = details[-1] if details else f"exit code {result.returncode}"
        raise RuntimeError(f"{script}: {reason}")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    return json.loads(output.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded-ml", action="store_true",
                        help="Use recorded EEG for ML1 and ML2")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed",
                        help="Processed data directory for --recorded-ml")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits",
                        help="Split directory for --recorded-ml")
    parser.add_argument("--output-dir", type=Path, help="New or empty directory for this run")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--wavelet-warmup", type=int, default=3)
    parser.add_argument("--wavelet-runs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42, help="Seed for ML1, ML2 and ML3")
    args = parser.parse_args()
    if min(args.warmup, args.wavelet_warmup) < 0 or min(args.runs, args.wavelet_runs) < 2:
        parser.error("Warm-up must be nonnegative and each benchmark needs at least two runs")

    if args.output_dir is None:
        parent = ROOT / "results/benchmark_runs"
        parent.mkdir(parents=True, exist_ok=True)
        output_dir = Path(tempfile.mkdtemp(prefix="latency-", dir=parent))
    else:
        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if any(output_dir.iterdir()):
            parser.error(f"Output directory must be empty: {output_dir}")

    if args.recorded_ml:
        eeg_options = ("--data-dir", str(args.data_dir.resolve()),
                       "--splits-dir", str(args.splits_dir.resolve()))
    else:
        eeg_options = ("--synthetic",)
    eeg_options = (*eeg_options, "--seed", str(args.seed))
    options = {
        "ML1": eeg_options,
        "ML2": (*eeg_options, "--no-dl2-reference"),
        "ML3": ("--wavelet-warmup", str(args.wavelet_warmup), "--wavelet-runs",
                str(args.wavelet_runs), "--seed", str(args.seed)),
        "DL1": ("--device", "cpu"),
    }
    rows = []
    failures = {}
    for branch, (script, scope, input_kind) in BENCHMARKS.items():
        print(f"\n{branch}", flush=True)
        output = output_dir / f"{branch.lower()}.json"
        try:
            payload = run_script(script, args, output, options.get(branch, ()))
            rows.extend(dict(row, branch=branch, scope=scope,
                             input_kind=payload.get("input_kind", input_kind))
                        for row in payload["benchmarks"])
            if branch == "DL1" and payload["cuda_available"]:
                gpu = run_script(script, args, output_dir / "dl1_cuda.json", ("--device", "cuda"))
                rows.extend(dict(row, branch=branch, scope=scope, input_kind=input_kind)
                            for row in gpu["benchmarks"])
        except Exception as error:
            failures[branch] = f"{type(error).__name__}: {error}"
            print(f"{branch}: {failures[branch]}", file=sys.stderr, flush=True)

    fields = (
        "branch", "model_name", "protocol_fit", "device", "scope", "input_kind",
        "batch_size", "n_train_samples", "n_warmup", "n_runs", "mean_ms", "median_ms", "p95_ms",
        "classifier_only_mean_ms", "classifier_only_median_ms", "classifier_only_p95_ms",
    )
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            classifier_timings = row.get("classifier_only", {})
            writer.writerow(dict(
                row,
                classifier_only_mean_ms=classifier_timings.get("mean_ms"),
                classifier_only_median_ms=classifier_timings.get("median_ms"),
                classifier_only_p95_ms=classifier_timings.get("p95_ms"),
            ))
    (output_dir / "summary.json").write_text(
        json.dumps({"benchmarks": rows, "failures": failures}, indent=2), encoding="utf-8"
    )
    print(f"\nResults: {output_dir}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
