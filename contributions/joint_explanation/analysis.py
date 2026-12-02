"""CPU-only fixed J analysis and public paired-CSV verification."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np

METHODS = ("joint", "single_original_probability", "branch_relu_sum")
SEEDS = (42, 17, 73)
N_IMAGES = 5000
BOOTSTRAP_REPETITIONS = 10000
BOOTSTRAP_SEED = 20261201
BOOTSTRAP_CHUNK = 200
SCHEMA = "joint_explanation_paired_analysis_v1"
PRIMARY_NAMES = ("joint_minus_single_original_probability", "joint_minus_branch_relu_sum")
SECONDARY_NAMES = tuple(f"{m}_minus_existing_random" for m in METHODS)



class InputError(ValueError):
    """An identity, schema or prespecified-protocol check failed."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise InputError(f"Expected JSON object: {path}")
    return value


def require(condition: Any, message: str) -> None:
    if not bool(condition):
        raise InputError(message)


def stratified_bootstrap_means(values: np.ndarray, labels: np.ndarray, *,
                               repetitions: int = BOOTSTRAP_REPETITIONS,
                               seed: int = BOOTSTRAP_SEED,
                               chunk: int = BOOTSTRAP_CHUNK) -> np.ndarray:
    """Every sampled image supplies every contrast: no independent contrast draws."""
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    require(values.ndim == 2 and len(values) == len(labels), "Bootstrap shape mismatch.")
    rng = np.random.default_rng(seed)
    totals = np.zeros((repetitions, values.shape[1]), dtype=np.float64)
    for label in np.unique(labels):
        group = values[labels == label]
        for start in range(0, repetitions, chunk):
            end = min(start + chunk, repetitions)
            selected = rng.integers(0, len(group), size=(end - start, len(group)))
            totals[start:end] += group[selected].sum(axis=1)
    return totals / len(values)


def _sign_counts(values: np.ndarray) -> dict[str, int]:
    return {"positive": int(np.count_nonzero(values > 0)), "zero_exact": int(np.count_nonzero(values == 0)),
            "negative": int(np.count_nonzero(values < 0))}


def _interval(samples: np.ndarray, confidence: float) -> list[float]:
    alpha = (1 - confidence) / 2
    return np.quantile(samples, [alpha, 1 - alpha], method="linear").tolist()


def compute_statistics(rows: list[dict[str, Any]], *,
                       repetitions: int = BOOTSTRAP_REPETITIONS) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    drops = np.stack([r["drops"] for r in rows])  # seed x image x method
    random = np.stack([r["random_mean_drop"] for r in rows])
    mean_drops = drops.mean(axis=0)
    primary_per_seed = drops[:, :, [0]] - drops[:, :, 1:]
    primary = primary_per_seed.mean(axis=0)
    secondary_per_seed = drops - random[:, :, None]
    secondary = secondary_per_seed.mean(axis=0)
    # Shared resamples also retain secondary conditional descriptive intervals.
    combined = np.column_stack((primary, secondary))
    boot = stratified_bootstrap_means(combined, rows[0]["labels"], repetitions=repetitions)
    primary_summary = []
    for j, name in enumerate(PRIMARY_NAMES):
        per_seed = {str(seed): float(primary_per_seed[i, :, j].mean()) for i, seed in enumerate(SEEDS)}
        mean = float(primary[:, j].mean())
        ci95, ci975 = _interval(boot[:, j], .95), _interval(boot[:, j], .975)
        checks = {"mean_positive": mean > 0, "bonferroni_97_5_lower_positive": ci975[0] > 0,
                  "all_seed_means_nonnegative": all(v >= 0 for v in per_seed.values())}
        primary_summary.append({"name": name, "control": METHODS[j + 1], "mean": mean,
                                "ci95": ci95, "ci97_5_bonferroni": ci975,
                                "per_seed_mean": per_seed, "per_image_sign_counts": _sign_counts(primary[:, j]),
                                "gate_checks": checks, "passes_prespecified_gate": all(checks.values())})
    secondary_summary = []
    for j, name in enumerate(SECONDARY_NAMES):
        secondary_summary.append({"name": name, "method": METHODS[j], "mean": float(secondary[:, j].mean()),
                                  "ci95_descriptive": _interval(boot[:, j + 2], .95),
                                  "per_seed_mean": {str(seed): float(secondary_per_seed[i, :, j].mean())
                                                    for i, seed in enumerate(SEEDS)},
                                  "per_image_sign_counts": _sign_counts(secondary[:, j])})
    agreement, flat, ties, bridge = {}, {}, {}, {}
    pair_indices = ((0, 1), (0, 2), (1, 2))
    for left, right in pair_indices:
        name = f"{METHODS[left]}_vs_{METHODS[right]}"
        per_seed = {str(r["seed"]): float(np.mean(np.all(r["positions"][:, left] == r["positions"][:, right], axis=1)))
                    for r in rows}
        agreement[name] = {"per_seed_rate": per_seed, "mean_seed_rate": float(np.mean(list(per_seed.values())))}
    for j, method in enumerate(METHODS):
        flat[method] = {"per_seed_count": {str(r["seed"]): int(np.count_nonzero(r["flat"][:, j])) for r in rows},
                        "per_seed_rate": {str(r["seed"]): float(r["flat"][:, j].mean()) for r in rows}}
        if all("tie_count" in r for r in rows):
            ties[method] = {"per_seed_images_with_tied_argmax": {str(r["seed"]): int(np.count_nonzero(r["tie_count"][:, j] > 1))
                                                               for r in rows},
                            "per_seed_max_tie_count": {str(r["seed"]): int(r["tie_count"][:, j].max()) for r in rows},
                            "definition": "Exact number of FP32 pooled windows equal to the maximal score; flat maps remain included."}
    for r in rows:
        delta = r["drops"][:, 0] - r["old_joint_drop"]
        absolute = np.abs(delta)
        k = int(np.argmax(absolute))
        bridge[str(r["seed"])] = {"max_abs_drop_difference": float(absolute[k]),
                                 "max_at_official_index": int(r["indices"][k]),
                                 "mean_signed_drop_difference": float(delta.mean()),
                                 "mean_abs_drop_difference": float(absolute.mean()),
                                 "count_abs_difference_gt_2e_6": int(np.count_nonzero(absolute > 2e-6))}
    per_class = {}
    for label in np.unique(rows[0]["labels"]):
        mask = rows[0]["labels"] == label
        per_class[str(int(label))] = {"n": int(mask.sum()),
                                     "primary_mean": {name: float(primary[mask, j].mean())
                                                      for j, name in enumerate(PRIMARY_NAMES)}}
    success = all(c["passes_prespecified_gate"] for c in primary_summary)
    summary = {"schema": SCHEMA, "method_order": list(METHODS), "seeds": list(SEEDS),
               "unique_images": len(primary), "statistical_unit": "one image after averaging the three frozen seeds",
               "primary": primary_summary, "secondary_vs_existing_random": secondary_summary,
               "method_mean_drop": {method: {"mean": float(mean_drops[:, j].mean()),
                                            "per_seed_mean": {str(seed): float(drops[i, :, j].mean())
                                                              for i, seed in enumerate(SEEDS)}}
                                    for j, method in enumerate(METHODS)},
               "position_agreement": agreement, "flat": flat,
               "exact_argmax_ties": {"status": "available" if ties else "not_provided_in_fixed_input_schema",
                                      "methods": ties},
               "old_new_joint_bridge": {"per_seed": bridge,
                                        "max_abs_drop_difference": max(v["max_abs_drop_difference"] for v in bridge.values()),
                                        "identity_windows_all_images": True},
               "per_true_class": per_class,
               "success_rule": "Both means>0; both equal-tailed 97.5% lower bounds>0; all three per-seed means>=0 for each control.",
               "passes_prespecified_success_rule": success,
               "verdict": "passes_prespecified_conditional_gate" if success else "does_not_pass_prespecified_conditional_gate",
               "statistics": {"bootstrap_repetitions": repetitions, "bootstrap_seed": BOOTSTRAP_SEED,
                              "rng": "numpy.default_rng/PCG64", "class_order": sorted(per_class),
                              "stratification": "true class; preserve each class count",
                              "same_draws_for_all_contrasts": True, "chunk": BOOTSTRAP_CHUNK,
                              "quantile_method": "linear", "ci95_quantiles": [.025, .975],
                              "ci97_5_bonferroni_quantiles": [.0125, .9875]},
               "interpretation_limits": [
                   "Conditional analysis of the fixed 5000 validation images/design and three frozen models; not 15000 independent images.",
                   "Image bootstrap does not include retraining, teacher, split, previous selection or universal coverage uncertainty.",
                   "The endpoint is fixed-target probability drop, not classification accuracy or object localization correctness.",
                   "A positive occlusion contrast does not establish causality or superiority to logit-target Grad-CAM.",
                   "single_original_probability is original-view probability Grad-CAM, not ordinary logit-target CAM.",
                   "Negative, zero, flat and tied cases are retained; no new metric, seed, window or example search."
               ]}
    arrays = {"indices": rows[0]["indices"], "labels": rows[0]["labels"], "target": rows[0]["target"],
              "mean_drops": mean_drops, "primary": primary, "random_mean_drop": random.mean(axis=0),
              "secondary": secondary, "joint_bridge_mean": np.stack([r["drops"][:, 0] - r["old_joint_drop"] for r in rows]).mean(axis=0)}
    return summary, arrays


def write_derived(output_dir: Path, summary: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "paired_contrasts.csv"
    fields = ["official_index", "true_label", "fixed_target"] + [f"{m}_drop_mean3seeds" for m in METHODS] \
        + list(PRIMARY_NAMES) + ["existing_random_drop_mean3seeds"] + list(SECONDARY_NAMES) + ["new_minus_old_joint_drop_mean3seeds"]
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i in range(len(arrays["indices"])):
            writer.writerow([int(arrays["indices"][i]), int(arrays["labels"][i]), int(arrays["target"][i])]
                            + arrays["mean_drops"][i].tolist() + arrays["primary"][i].tolist()
                            + [float(arrays["random_mean_drop"][i])] + arrays["secondary"][i].tolist()
                            + [float(arrays["joint_bridge_mean"][i])])
    temporary.replace(csv_path)
    summary["derived_outputs"] = {"paired_contrasts_csv": str(csv_path.resolve()), "paired_contrasts_sha256": sha256(csv_path)}
    temporary_json = output_dir / "summary.json.tmp"
    temporary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary_json.replace(output_dir / "summary.json")


def verify_csv(csv_path, summary_path):
    summary = read_json(summary_path)
    require(summary["method_order"] == list(METHODS) and summary["seeds"] == list(SEEDS), "The fixed method/seed order differs")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    require(len(records) == N_IMAGES, "Expected5000 unique images")
    indices = np.asarray([int(row["official_index"]) for row in records])
    labels = np.asarray([int(row["true_label"]) for row in records])
    targets = np.asarray([int(row["fixed_target"]) for row in records])
    require(len(np.unique(indices)) == N_IMAGES and np.array_equal(np.bincount(labels, minlength=10), np.full(10, 500)), "The fixed balanced population differs")
    require(np.all((targets >= 0) & (targets < 10)), "Invalid fixed targets")
    names = PRIMARY_NAMES + SECONDARY_NAMES
    values = np.asarray([[float(row[name]) for name in names] for row in records], dtype=np.float64)
    require(np.isfinite(values).all(), "Nonfinite paired contrast")
    means = np.asarray([[float(row[f"{method}_drop_mean3seeds"]) for method in METHODS] for row in records])
    require(np.allclose(values[:, 0], means[:, 0] - means[:, 1], rtol=0, atol=2e-16)
            and np.allclose(values[:, 1], means[:, 0] - means[:, 2], rtol=0, atol=2e-16), "Paired contrast algebra differs")
    samples = stratified_bootstrap_means(values, labels)
    gates = []
    intervals = {}
    for column, original in enumerate(summary["primary"]):
        name = PRIMARY_NAMES[column]
        require(original["name"] == name, "Primary order differs")
        for confidence, field in ((.95, "ci95"), (.975, "ci97_5_bonferroni")):
            actual = _interval(samples[:, column], confidence)
            require(np.allclose(actual, original[field], rtol=0, atol=2e-14), "Primary interval differs: " + name)
            intervals[name + "/" + field] = actual
        mean = float(values[:, column].mean())
        require(abs(mean - original["mean"]) < 2e-14, "Primary mean differs")
        per_seed = original["per_seed_mean"]
        require(set(per_seed) == {str(seed) for seed in SEEDS}, "Per-seed summary is incomplete")
        require(abs(np.mean(list(per_seed.values())) - mean) < 2e-14, "Seed means do not match the public CSV average")
        checks = {"mean_positive": mean > 0, "bonferroni_97_5_lower_positive": intervals[name + "/ci97_5_bonferroni"][0] > 0,
                  "all_seed_means_nonnegative": all(value >= 0 for value in per_seed.values())}
        require(checks == original["gate_checks"] and all(checks.values()) == original["passes_prespecified_gate"], "Prespecified gate differs")
        gates.append(all(checks.values()))
    for offset, original in enumerate(summary["secondary_vs_existing_random"]):
        column = offset + 2
        require(abs(float(values[:, column].mean()) - original["mean"]) < 2e-14, "Secondary mean differs")
        require(np.allclose(_interval(samples[:, column], .95), original["ci95_descriptive"], rtol=0, atol=2e-14), "Secondary interval differs")
    require(all(gates) == summary["passes_prespecified_success_rule"], "Joint success verdict differs")
    evidence = summary["recorded_joint_vs_branch_same_window_counts"]
    counts = evidence["per_seed_count"]
    require(counts == {"42": 4991, "17": 4966, "73": 4952}, "Original same-window evidence differs")
    require(evidence["total_count"] == sum(counts.values()) == 14909 and evidence["total_seed_image_pairs"] == 15000, "Same-window count total differs")
    rates = summary["position_agreement"]["joint_vs_branch_relu_sum"]
    for seed, count in counts.items():
        require(abs(count / N_IMAGES - rates["per_seed_rate"][seed]) < 2e-15, "Recorded window rate differs")
    require(abs(sum(counts.values()) / 15000 - rates["mean_seed_rate"]) < 2e-15, "Recorded mean window agreement differs")
    scope = summary["computation_verification_scope"]
    require(scope["strict_first32_gpu_bridge_passed_all_seeds"] is True
            and scope["strict_full5000_old_cache_q_atol2e_6_passed_all_seeds"] is False, "The old-cache bridge scope was overstated")
    require(all(row["full_old_q_atol2e_6_passed"] is False for row in scope["per_seed"]), "Full old-cache failures must be retained")
    return {"verification_passed": True, "passes_prespecified_success_rule": all(gates), "images": N_IMAGES,
            "bootstrap_repetitions": BOOTSTRAP_REPETITIONS, "recomputed_primary_intervals": intervals,
            "recorded_same_window_count": 14909, "recorded_seed_image_pairs": 15000,
            "same_window_evidence_source": "Original position-count receipts; not inferred from probability differences or invented per-image flags.",
            "per_seed_gate_source": "Bound original per-seed summaries; this CSV contains per-image averages across three seeds.",
            "GPU_or_test_or_training_used": False}


def analyze(input_dir, output_dir):
    require(not output_dir.exists() or not any(output_dir.iterdir()), "Use a new derived OUTPUT; do not replace existing result records")
    complete = read_json(input_dir / "compute_complete.json")
    require(complete["state"] == "completed", "Full5000 matched inference is incomplete")
    identity_path = input_dir / "identity.json"
    require(sha256(identity_path) == complete["identity_sha256"], "Output identity changed")
    rows, receipts = [], []
    for seed in SEEDS:
        path = input_dir / f"seed{seed}.npz"
        receipt = read_json(path.with_suffix(".json"))
        require(sha256(path) == receipt["data_sha256"] == complete["data_sha256"][str(seed)]
                and receipt["n"] == N_IMAGES and receipt["identity_sha256"] == sha256(identity_path), "Inference receipt differs")
        with np.load(path, allow_pickle=False) as source:
            row = {name: source[name] for name in source.files}
        require(row["drops"].shape == (N_IMAGES, 3) and row["positions"].shape == (N_IMAGES, 3, 2), "Full method array shape differs")
        if rows:
            require(all(np.array_equal(rows[0][name], row[name]) for name in ("indices", "labels", "target")), "Cross-seed image/target order differs")
        row["seed"] = seed
        rows.append(row)
        receipts.append(receipt)
    summary, arrays = compute_statistics(rows)
    counts = {str(row["seed"]): int(np.all(row["positions"][:, 0] == row["positions"][:, 2], axis=1).sum()) for row in rows}
    summary["recorded_joint_vs_branch_same_window_counts"] = {
        "per_seed_count": counts, "images_each_seed": N_IMAGES,
        "total_count": sum(counts.values()), "total_seed_image_pairs": N_IMAGES * len(SEEDS),
        "source": "Actual saved method positions; not inferred from probability differences."}
    check = read_json(input_dir / "GPU_check.json")
    summary["computation_verification_scope"] = {
        "strict_first32_gpu_bridge_passed_all_seeds": bool(check["passed"]),
        "strict_full5000_old_cache_q_atol2e_6_passed_all_seeds": all(row["old_joint_q_atol2e_6_passed"] for row in receipts),
        "per_seed": [{"seed": row["seed"], "full_old_q_max_abs_all_classes": row["old_joint_q_max_abs_all_classes"],
                      "full_old_q_atol2e_6_passed": row["old_joint_q_atol2e_6_passed"]} for row in receipts],
        "primary_pairing": "All three methods use the same new inference layout; shared cached clean probability cancels in each primary contrast."}
    summary["input_identity_sha256"] = sha256(identity_path)
    summary["formal_new_training_runs"] = 0
    summary["formal_new_official_or_external_tests"] = 0
    write_derived(output_dir, summary, arrays)
    return {"state": "derived", "unique_images": N_IMAGES, "passes_prespecified_success_rule": summary["passes_prespecified_success_rule"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--csv", type=Path, required=True)
    verify.add_argument("--summary", type=Path, required=True)
    derive = commands.add_parser("analyze")
    derive.add_argument("--input-dir", type=Path, required=True)
    derive.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = verify_csv(args.csv, args.summary) if args.command == "verify" else analyze(args.input_dir, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
