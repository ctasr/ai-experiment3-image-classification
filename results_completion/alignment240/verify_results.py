"""CPU-only verification of public validation contrasts; never imports a CNN or reads test data."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

NAMES = ("raw_accuracy", "raw_NLL64_descriptive", "two_view_accuracy", "two_view_NLL_FP64")
SEEDS = (42, 17, 73)


def need(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def within(root, relative):
    path = (root / relative).resolve()
    need(not Path(relative).is_absolute() and path.is_relative_to(root.resolve()), "Relative path escaped the package")
    return path


def close(actual, expected, name, tolerance=2e-13):
    need(np.allclose(actual, expected, rtol=0, atol=tolerance), name + " differs")


def bootstrap(values, labels):
    # Preserve the frozen draw order, class counts, shared draws and chunk100.
    rng = np.random.default_rng(20261202)
    draws = np.zeros((10000, 4), dtype=np.float64)
    for label in np.unique(labels):
        group = values[labels == label]
        for start in range(0, 10000, 100):
            index = rng.integers(0, len(group), size=(min(100, 10000 - start), len(group)))
            draws[start:start + len(index)] += group[index].sum(1)
    return draws / len(values)


def verify_metrics(metrics, population, count_per_class):
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    need(matrix.shape == (10, 10) and np.all(matrix >= 0), "Invalid validation confusion matrix")
    need(int(matrix.sum()) == population and np.all(matrix.sum(1) == count_per_class), "Validation population differs")
    need(int(matrix.trace()) == metrics["correct"], "Correct count differs from confusion matrix")
    close(metrics["accuracy"], matrix.trace() / population, "accuracy")
    close(metrics["per_class_accuracy"], matrix.diagonal() / matrix.sum(1), "per-class accuracy")


def verify(study, baseline):
    summary, provenance = read(study / "summary.json"), read(study / "provenance.json")
    repo = study.parent.parent
    need(summary["seeds"] == list(SEEDS) and summary["partition"] == "validation", "Only the fixed validation study is supported")
    need(summary["derived_sanitized"] and provenance["derived_sanitized"], "Delivery transformation must be explicit")
    for record in provenance["delivery_files"]:
        path = within(repo, record["path"])
        need(path.stat().st_size == record["bytes"] and digest(path) == record["sha256"], "Public artifact bytes differ: " + record["path"])
    with (study / "paired_contrasts.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    need(len(rows) == 5000, "Expected5000 unique validation images")
    indices = np.asarray([int(row["official_train_index"]) for row in rows])
    labels = np.asarray([int(row["true_class"]) for row in rows])
    need(len(np.unique(indices)) == 5000 and np.all(np.diff(indices) > 0), "Image identity/order differs")
    need(np.array_equal(np.unique(labels), np.arange(10)) and np.all(np.bincount(labels) == 500), "Class stratification differs")
    values = np.asarray([[float(row[name + "_B_minus_A_mean_over_seeds"]) for name in NAMES] for row in rows], dtype=np.float64)
    need(values.shape == (5000, 4) and np.isfinite(values).all(), "Invalid paired contrasts")
    for j, name in enumerate(NAMES):
        close(values[:, j].mean(), summary["mean_delta"][name], name + " mean")
    samples = bootstrap(values, labels)
    intervals = {name: np.quantile(samples[:, j], [.025, .975]).tolist() for j, name in enumerate(NAMES)}
    for name in NAMES:
        close(intervals[name], summary["conditional_ci95"][name], name + " conditional CI")
    native_deltas, raw_net, q_net, q_nll = [], [], [], []
    baseline_files = set()
    for seed in SEEDS:
        pair = summary["per_seed"][str(seed)]
        for role in ("A", "B"):
            case = pair[role]
            for policy in ("raw", "two_view"):
                verify_metrics(case[policy], 5000, 500)
            records = case["records"]
            record_root = repo if role == "A" else baseline
            loaded = {}
            for kind in ("config", "result", "history"):
                path = within(record_root, records[kind]["path"])
                need(digest(path) == records[kind]["sha256"], "Original run record differs")
                if kind != "history":
                    loaded[kind] = read(path)
                    if records[kind].get("json_pointer") == "/config":
                        loaded[kind] = loaded[kind]["config"]
                else:
                    with path.open(encoding="utf-8-sig", newline="") as stream:
                        loaded[kind] = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
                if role == "B":
                    baseline_files.add(records[kind]["path"])
            need(loaded["config"] == case["config"] and loaded["result"]["config"] == case["config"], "Fixed recipe differs")
            history = loaded["history"]
            need(len(history) == 240 and [int(row["epoch"]) for row in history] == list(range(1, 241)), "Full240 history missing")
            need(all(row["train_samples"] == 45000 and row["validation_samples"] == 5000 for row in history), "Training population differs")
            best = min(history, key=lambda row: (-row["validation_accuracy"], row["validation_ce"], row["epoch"]))
            need(int(best["epoch"]) == case["checkpoint"]["epoch"], "BEST selection differs")
            close(best["validation_accuracy"], case["raw"]["accuracy"], "BEST replay accuracy")
            close(best["validation_ce"], case["raw"]["native_ce"], "Native BF16 CE replay", 1e-6)
            close(sum(row["seconds"] for row in history), case["cost"]["observed_seconds_total"], "Untrimmed observed wall time", 1e-7)
            close(loaded["result"]["best_validation_ce"], case["raw"]["native_ce"], "Original result native CE", 1e-6)
        a, b = pair["A"], pair["B"]
        raw_net.append(b["raw"]["correct"] - a["raw"]["correct"])
        q_net.append(b["two_view"]["correct"] - a["two_view"]["correct"])
        native_deltas.append(b["raw"]["native_ce"] - a["raw"]["native_ce"])
        q_nll.append(b["two_view"]["NLL_FP64"] - a["two_view"]["NLL_FP64"])
        close(raw_net[-1], pair["delta"]["raw_net_correct"], "Per-seed raw net")
        close(q_net[-1], pair["delta"]["two_view_net_correct"], "Per-seed two-view net")
        close(native_deltas[-1], pair["delta"]["raw_native_ce"], "Per-seed native CE")
    close(np.mean(native_deltas), summary["mean_raw_native_CE_delta"], "Mean native BF16 CE")
    close(np.mean(raw_net) / 5000, summary["mean_delta"]["raw_accuracy"], "Seed-mean raw accuracy")
    close(np.mean(q_net) / 5000, summary["mean_delta"]["two_view_accuracy"], "Seed-mean two-view accuracy")
    checks = {"sum_raw_net_correct_at_least15": sum(raw_net) >= 15,
              "raw_positive_seeds_at_least2": sum(value > 0 for value in raw_net) >= 2,
              "no_seed_raw_net_correct_below_minus5": all(value >= -5 for value in raw_net),
              "mean_raw_native_CE_nonpositive": float(np.mean(native_deltas)) <= 0,
              "raw_conditional_bootstrap95_lower_positive": intervals["raw_accuracy"][0] > 0,
              "mean_two_view_net_correct_nonnegative": float(np.mean(q_net)) >= 0,
              "mean_two_view_NLL_nonpositive": float(np.mean(q_nll)) <= 0}
    need(checks == summary["gate"]["checks"], "Prespecified gate checks differ")
    need(bool(all(checks.values())) == summary["gate"]["passed"] == summary["gate"]["overall_confirmed"], "Gate outcome differs")
    need(not summary["executed_scope"]["new_official_test_executed"] and not summary["executed_scope"]["full_A42_reproduction_executed"], "This failed-confirmation study cannot contain conditional test/reproduction results")
    return {"verification_passed": True, "scientific_gate_passed": summary["gate"]["passed"],
            "images": 5000, "fixed_seeds": list(SEEDS), "bootstrap_repetitions": 10000,
            "recomputed_conditional_ci95": intervals, "gate_checks": checks,
            "historical_B_records_checked": len(baseline_files), "GPU_or_test_data_used": False,
            "scope": "Public CSV verifies four conditional intervals; native CE and per-seed gates are checked separately against public run records."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--baseline-root", type=Path, help="Only for an unmerged delta: existing public repository containing historical B records")
    args = parser.parse_args()
    study = args.study_dir.resolve()
    baseline = args.baseline_root.resolve() if args.baseline_root else study.parent.parent
    print(json.dumps(verify(study, baseline), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
