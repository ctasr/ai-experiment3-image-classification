"""Manual portable entrypoints; no queue, local guard, power policy or result claims."""
import sys
sys.dont_write_bytecode = True
import argparse
from pathlib import Path
import json

import numpy as np
import torch

from . import adapter as a


def cpu_check(paths):
    if torch.cuda.is_initialized():
        raise RuntimeError("Use a fresh CPU-only process")
    a.validate_paths(paths); identity = a.identity(paths)
    for seed in a.SEEDS:
        left, right = a.config(seed, "A"), a.config(seed, "B")
        a.equal({k: v for k, v in left.items() if k != "alignment"}, {k: v for k, v in right.items() if k != "alignment"}, "matched_recipe")
    if identity["kind"] != "portable_alignment240_v1" or len(identity["legacy_Source12_sha256"]) != 12:
        raise ValueError("Incorrect Source12 identity")
    return {"passed": True, "kind": "portable_alignment240_CPU_identity_only",
            "source_sha256": identity["source_sha256"], "portable_identity_sha256": a.identity_sha(identity),
            "all_fixed_A_B_configs_match_except_alignment": True,
            "original_alignment32_160_not_modified": True, "CUDA_initialized": torch.cuda.is_initialized(),
            "output_created": False, "GPU_bridge_executed": False, "formal_training_executed": False}


def train(paths, seed, role, stop_after, proof_path, pilot2048=False):
    if pilot2048 and stop_after is None:
        raise ValueError("The fixed2048 pilot is preflight-only; formal training always uses45k/5k")
    identity = a.prepare(paths); name = f"{role}_seed{seed}"; folder = paths.output / "runs" / name
    if stop_after is None:
        if proof_path is None:
            raise ValueError("Supply an actually passed source-bound --preflight-proof before full training")
        proof = a.read(proof_path)
        if (proof.get("kind") != "portable_alignment240_AB_resume" or not proof.get("passed")
                or proof.get("identity") != identity or proof.get("epochs") not in (3, 8)):
            raise ValueError("Short GPU proof does not match these exact sources/data/Teacher inputs")
        for key in ("continuous_root", "resumed_root"):
            previous = Path(proof[key]).resolve()
            if paths.output == previous or paths.output.is_relative_to(previous) or previous.is_relative_to(paths.output):
                raise ValueError("Formal training must not inherit preflight checkpoints")
    cfg = a.config(seed, role, pilot2048)
    owner = {"portable_identity_sha256": a.identity_sha(identity), "run": name, "config": cfg,
             "preflight_only": stop_after is not None, "training_core": "unchanged Source12"}
    marker = folder / "alignment240_run.json"
    if marker.exists():
        if a.read(marker) != owner:
            raise ValueError("Run ownership/config/source changed; do not mix checkpoints")
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError("Unowned checkpoint folder")
    else:
        a.write(marker, owner)
    if (folder / "result.json").exists():
        result = a.read(folder / "result.json")
        if result.get("state") != "completed" or result["config"] != cfg:
            raise ValueError("Existing terminal outcome is not an exact successful reuse")
        return {"state": "completed_read_only_reuse", "result": result}
    start_epoch, checkpoint_before = 0, None
    if (folder / "last.pt").exists():
        saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        start_epoch = int(saved["epoch"])
        checkpoint_before = a.sha(folder / "last.pt")
        if stop_after and start_epoch >= stop_after:
            raise ValueError("Short run already reached this boundary; compare it without retraining")
    with a.process_lock(paths.output), a.training_scope(paths):
        result = a.horizon.run(cfg, name, stop_after)
    if a.identity(paths) != identity:
        raise ValueError("Sources, data or Teacher inputs changed during training")
    observed = a.history(folder, None if stop_after else 240)
    segment_file = folder / "portable_execution_segments.json"
    execution = a.read(segment_file) if segment_file.exists() else {
        "portable_identity_sha256": a.identity_sha(identity), "run": name, "segments": []}
    if execution["portable_identity_sha256"] != a.identity_sha(identity) or execution["run"] != name:
        raise ValueError("Execution records belong to different sources or run")
    execution["segments"].append({"start_epoch": start_epoch, "end_epoch": len(observed),
        "requested_stop_after": stop_after, "restored_from_checkpoint": checkpoint_before is not None,
        "checkpoint_before_sha256": checkpoint_before, "checkpoint_after_sha256": a.sha(folder / "last.pt"),
        "history_after_sha256": a.sha(folder / "history.csv")})
    a.write(segment_file, execution)
    a.write(folder / "portable_provenance.json", {"identity": identity, "epochs_observed": len(observed),
            "preflight_only": stop_after is not None, "new_adapter_identity": True,
            "legacy_checkpoint_identity_not_claimed": True})
    return {"run": name, "result": result, "epochs_observed": len(observed)}


def execution_proof(folder, identity, role, expected_segments):
    path = folder / "portable_execution_segments.json"
    record = a.read(path)
    segments = record["segments"]
    if (record["portable_identity_sha256"] != a.identity_sha(identity)
            or record["run"] != f"{role}_seed42"
            or [(s["start_epoch"], s["end_epoch"]) for s in segments] != expected_segments):
        raise ValueError("Resume proof requires actual continuous and split execution records")
    previous = None
    for item in segments:
        if (item["requested_stop_after"] != item["end_epoch"]
                or item["restored_from_checkpoint"] != (previous is not None)
                or item["checkpoint_before_sha256"] != previous):
            raise ValueError("Execution checkpoint chain does not prove the requested resume boundary")
        previous = item["checkpoint_after_sha256"]
    if previous != a.sha(folder / "last.pt") or segments[-1]["history_after_sha256"] != a.sha(folder / "history.csv"):
        raise ValueError("Execution records do not bind the final checkpoint and history")
    return {"path": str(path), "sha256": a.sha(path), "segments": expected_segments}


def gpu_proof(continuous, resumed, epochs, destination):
    continuous, resumed = a.independent_runs(continuous, resumed)
    identity = a.read(continuous / "alignment240_identity.json")
    a.equal(identity, a.read(resumed / "alignment240_identity.json"), "preflight_input_identity")
    a.equal(identity["source_sha256"], a.sources(), "current_source_identity")
    if epochs not in (3, 8):
        raise ValueError("This is a short3/8-epoch proof, not a full240 reproduction")
    checks = {}
    execution_records = {}
    pilot = None
    for role in a.ROLES:
        left, right = a.independent_runs(continuous / "runs" / f"{role}_seed42", resumed / "runs" / f"{role}_seed42")
        for folder in (left, right):
            owner = a.read(folder / "alignment240_run.json")
            if (not owner["preflight_only"] or owner["portable_identity_sha256"] != a.identity_sha(identity)
                    or owner["run"] != f"{role}_seed42"):
                raise ValueError("Expected separately marked preflight runs")
            value = owner["config"].get("pilot_samples")
            if pilot is None:
                pilot = 2048 if value == 2048 else 0
            if value != (2048 if pilot == 2048 else None):
                raise ValueError("All short proof cases must use the same registered sample count")
            checkpoint = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
            if checkpoint["source_sha256"] != identity["source_sha256"]:
                raise ValueError("Short proof checkpoint does not belong to this portable source identity")
            teacher = a.read(folder / "teacher_check.json")
            if not teacher["teacher_loaded"] or not teacher["weights_bn_gradients_unchanged"]:
                raise ValueError("Teacher-freeze proof missing")
        boundary = 1 if epochs == 3 else 3
        execution_records[role] = {
            "continuous": execution_proof(left, identity, role, [(0, epochs)]),
            "resumed": execution_proof(right, identity, role, [(0, boundary), (boundary, epochs)])}
        checks[role] = a.compare_runs(left, right, epochs)
    if Path(destination).exists():
        raise ValueError("Proof receipts are immutable; select a new destination")
    value = {"kind": "portable_alignment240_AB_resume", "passed": True, "identity": identity,
             "epochs": epochs, "checks": checks, "continuous_root": str(continuous), "resumed_root": str(resumed),
             "independent_directories_and_checkpoints": True, "execution_records_verified": execution_records,
             "pilot_samples": 2048 if pilot == 2048 else None,
             "full240_reproduction_claimed": False, "training_core_delegated_unchanged": True}
    a.write(destination, value); return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("cpu-check", "train", "evaluate"):
        entry = sub.add_parser(command); a.add_paths(entry)
        if command == "train":
            entry.add_argument("--role", choices=a.ROLES, required=True)
            entry.add_argument("--seed", type=int, choices=a.SEEDS, required=True)
            entry.add_argument("--stop-after", type=int, choices=(1, 3, 8))
            entry.add_argument("--pilot2048", action="store_true", help="fixed preflight only: first2048 train/1000 validation; config remains240/warm5")
            entry.add_argument("--preflight-proof", type=Path)
        if command == "evaluate":
            entry.add_argument("--role", choices=a.ROLES, required=True)
            entry.add_argument("--seed", type=int, choices=a.SEEDS, required=True)
            entry.add_argument("--checkpoint", type=Path, required=True)
            entry.add_argument("--history", type=Path, required=True)
            entry.add_argument("--split", choices=("validation", "clean_train", "test"), default="validation")
            entry.add_argument("--test-lock", type=Path)
    proof = sub.add_parser("gpu-proof")
    proof.add_argument("--continuous-root", required=True); proof.add_argument("--resumed-root", required=True)
    proof.add_argument("--epochs", type=int, choices=(3, 8), default=3); proof.add_argument("--output", type=Path, required=True)
    compare = sub.add_parser("compare-numeric")
    compare.add_argument("--actual-run", required=True); compare.add_argument("--reference-run", required=True)
    compare.add_argument("--epochs", type=int, choices=(3, 8, 240), required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "gpu-proof":
        result = gpu_proof(args.continuous_root, args.resumed_root, args.epochs, args.output)
    elif args.command == "compare-numeric":
        result = a.compare_runs(args.actual_run, args.reference_run, args.epochs)
        if args.output.exists():
            raise ValueError("Do not overwrite a numerical comparison receipt")
        a.write(args.output, result)
    else:
        paths = a.Paths.from_args(args)
        if args.command == "cpu-check":
            result = cpu_check(paths)
        elif args.command == "train":
            result = train(paths, args.seed, args.role, args.stop_after, args.preflight_proof, args.pilot2048)
        else:
            from .evaluate import evaluate
            result = evaluate(paths, args.role, args.seed, args.checkpoint, args.history, args.split, args.test_lock)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
