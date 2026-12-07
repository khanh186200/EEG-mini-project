"""Evaluate RQ1 on fixed Within/LOSO test predictions and report CS5 ablation."""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.handover_validation import (
    PREDICTION_KEYS, validate_per_fold_csv, validate_predictions_npz,
)
from src.evaluation.statistics_rq2 import MODEL_STEMS
from src.models.ml2_erp import load_protocol_folds


METRICS = ("roc_auc", "pr_auc", "balanced_accuracy", "f1_target", "sensitivity", "specificity")


def find_artifact(directory: Path, name: str, *, required: bool = True) -> Path | None:
    matches = [path for path in directory.rglob(name) if path.is_file()]
    if len(matches) > 1 or (required and not matches):
        raise ValueError(f"Expected one {name} in {directory}, found {len(matches)}")
    return matches[0] if matches else None


def load_test_predictions(path: Path, tasks: list[dict], expected_sha: str) -> pd.DataFrame:
    issues = validate_predictions_npz(path)
    if issues:
        raise ValueError(f"{path}: " + "; ".join(issue.message for issue in issues))
    with np.load(path, allow_pickle=False) as payload:
        frame = pd.DataFrame({key: payload[key] for key in PREDICTION_KEYS})
    frame = frame.sort_values("trial_idx", ignore_index=True)
    if not np.array_equal(frame["trial_idx"], np.arange(sum(len(task["test_idx"]) for task in tasks))):
        raise ValueError(f"{path}: predictions must cover every test epoch exactly once")
    trial_sha = hashlib.sha256("\n".join(frame["trial_uid"]).encode("utf-8")).hexdigest()
    if trial_sha != expected_sha:
        raise ValueError(f"{path}: trial IDs do not match the split checksum")
    for task in tasks:
        test = frame.iloc[task["test_idx"]]
        if not (test["subject_id"].eq(task["subject_id"]) & test["fold"].eq(task["fold"])).all():
            raise ValueError(f"{path}: prediction assignments do not match the fixed test fold")
    return frame


def score_subjects(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (subject, fold), block in frame.groupby(["subject_id", "fold"], sort=True):
        y, pred, prob = block["y_true"], block["y_pred"], block["y_prob"]
        if y.nunique() != 2:
            raise ValueError(f"{subject}, fold {fold}: both test classes are required")
        rows.append({
            "subject_id": subject,
            "n_trials": len(block),
            "roc_auc": roc_auc_score(y, prob),
            "pr_auc": average_precision_score(y, prob),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "f1_target": f1_score(y, pred, zero_division=0),
            "sensitivity": recall_score(y, pred, pos_label=1),
            "specificity": recall_score(y, pred, pos_label=0),
        })
    groups = pd.DataFrame(rows).groupby("subject_id", sort=True)
    subjects = groups[list(METRICS)].mean()
    subjects["n_trials"] = groups["n_trials"].sum()
    subjects["n_folds"] = groups.size()
    return subjects.reset_index()


def summarize(scores: pd.DataFrame) -> dict:
    return {
        f"{metric}_{stat}": getattr(scores[metric], stat)()
        for metric in METRICS
        for stat in ("mean", "std")
    }


def evaluate(handover_dir: Path, splits_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary, subject_tables, ablation = [], [], []
    reference = None
    for protocol in ("within", "loso"):
        _, tasks, split_sha = load_protocol_folds(splits_dir, protocol)
        indices = np.concatenate([task["test_idx"] for task in tasks])
        if not np.array_equal(np.sort(indices), np.arange(len(indices))):
            raise ValueError(f"{protocol}: each epoch must appear in exactly one test fold")
        for branch, model in MODEL_STEMS.items():
            path = find_artifact(handover_dir, f"{model}_{protocol}_preds.npz")
            frame = load_test_predictions(path, tasks, split_sha)
            truth = frame[["trial_uid", "subject_id", "y_true"]]
            if reference is None:
                reference = truth
            elif not truth.equals(reference):
                raise ValueError(f"{path}: labels differ across models or protocols")
            subjects = score_subjects(frame)
            subject_tables.append(subjects.assign(protocol=protocol, branch=branch, model=model))
            summary.append({
                "protocol": protocol, "branch": branch, "model": model,
                "n_subjects": len(subjects), "n_trials": len(frame), "n_test_folds": len(tasks),
                **summarize(subjects),
            })

    _, cs5_tasks, _ = load_protocol_folds(splits_dir, "cs5")
    expected_cs5 = {task["fold"] for task in cs5_tasks}
    for branch, model in MODEL_STEMS.items():
        for variant in ("clean", "no_ica"):
            path = find_artifact(
                handover_dir, f"{model}_cs5_{variant}_per_fold.csv", required=variant == "clean",
            )
            row = {"branch": branch, "model": model, "variant": variant, "available": path is not None}
            if path is not None:
                issues = validate_per_fold_csv(path)
                if issues:
                    raise ValueError(f"{path}: " + "; ".join(issue.message for issue in issues))
                scores = pd.read_csv(path).rename(columns={"bal_acc": "balanced_accuracy"})
                if len(scores) != len(expected_cs5) or set(scores["fold"]) != expected_cs5:
                    raise ValueError(f"{path}: expected one result per fixed CS5 fold")
                row.update(n_test_folds=len(scores), **summarize(scores))
            ablation.append(row)
    return pd.DataFrame(summary), pd.concat(subject_tables, ignore_index=True), pd.DataFrame(ablation)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handover-dir", type=Path, default=ROOT / "results/handover_standard")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    parser.add_argument("--output-dir", type=Path, help="New or empty directory for the CSV files")
    args = parser.parse_args()
    if args.output_dir and args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error(f"Output directory must be empty: {args.output_dir}")
    try:
        summary, subjects, ablation = evaluate(args.handover_dir, args.splits_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")

    if args.output_dir:
        output_dir = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        parent = ROOT / "results/benchmark_runs"
        parent.mkdir(parents=True, exist_ok=True)
        output_dir = Path(tempfile.mkdtemp(prefix="classification-", dir=parent))
    summary.to_csv(output_dir / "summary.csv", index=False)
    subjects.to_csv(output_dir / "by_subject.csv", index=False)
    ablation.to_csv(output_dir / "cs5_ablation.csv", index=False)
    results = summary[["protocol", "branch", "roc_auc_mean", "pr_auc_mean",
                       "balanced_accuracy_mean", "f1_target_mean"]]
    print(results.round(4).to_string(index=False))
    print(f"\nResults: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
