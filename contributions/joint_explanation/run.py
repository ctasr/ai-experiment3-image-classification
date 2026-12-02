"""Fixed three-method explanation comparison, using the existing full-validation cache."""
import sys
sys.dont_write_bytecode = True
import os
if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") != ":4096:8":
    raise RuntimeError("Use the frozen process-local CUBLAS_WORKSPACE_CONFIG=:4096:8")
import argparse
import hashlib
import json
import pickle
import random
import time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from contributions.full_explanation import protocol as p
from contributions.full_explanation import engine as old_engine

METHODS = ("joint", "single_original_probability", "branch_relu_sum")
SEEDS = (42, 17, 73)
N = 5000
ATOL = 2e-6
PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode()); h.update(str(value.shape).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def method_windows(map0, map1, device="cpu", batch_size=128):
    """One FP32 pooling rule for all methods; exact ties retain first argmax."""
    if map0.shape != map1.shape or map0.ndim != 3 or map0.shape[1:] != (32, 32):
        raise ValueError("Expected matching N x 32 x 32 signed branch maps")
    if map0.dtype != np.float32 or map1.dtype != np.float32:
        raise ValueError("Cached maps must be FP32")
    if not np.isfinite(map0).all() or not np.isfinite(map1).all():
        raise ValueError("Nonfinite cached map")
    positions, flats, ties = [], [], []
    with torch.inference_mode():
        for start in range(0, len(map0), batch_size):
            a = torch.from_numpy(np.ascontiguousarray(map0[start:start + batch_size])).to(device)
            b = torch.from_numpy(np.ascontiguousarray(map1[start:start + batch_size])).to(device)
            maps = (F.relu(a + b), F.relu(a), F.relu(a) + F.relu(b))
            pp, ff, tt = [], [], []
            for heat in maps:
                pooled = F.avg_pool2d(heat[:, None], 8, stride=1).flatten(1)
                location = pooled.argmax(1)
                pp.append(torch.stack((location // 25, location % 25), 1).cpu().numpy())
                ff.append((heat.amax((1, 2)) == heat.amin((1, 2))).cpu().numpy())
                tt.append((pooled == pooled.amax(1, keepdim=True)).sum(1).cpu().numpy())
            positions.append(np.stack(pp, 1)); flats.append(np.stack(ff, 1)); ties.append(np.stack(tt, 1))
    return {"positions": np.concatenate(positions).astype(np.int64),
            "flat": np.concatenate(flats).astype(bool), "tie_count": np.concatenate(ties).astype(np.int64)}


def masked_stack(normalised, positions):
    """Image-major, then fixed method order. Mask original before any flip."""
    if positions.shape != (len(normalised), 3, 2):
        raise ValueError("Expected three locations per image")
    variants = []
    for image, choices in zip(normalised, positions):
        for yy, xx in choices:
            yy, xx = int(yy), int(xx)
            if not (0 <= yy <= 24 and 0 <= xx <= 24):
                raise ValueError("Invalid 8x8 window")
            value = image.clone(); value[:, yy:yy + 8, xx:xx + 8] = 0
            variants.append(value)
    # Match the old engine's torch.stack, without a channels_last conversion.
    return torch.stack(variants)


def load_cache(args, seed):
    path = Path(args.cache_dir) / "full" / f"seed{seed}.npz"
    receipt = read(path.with_suffix(".json"))
    if receipt.get("state") != "computed" or receipt.get("samples") != N or receipt.get("stage") != "full":
        raise ValueError("Not a completed frozen 5000-image cache")
    if sha(path) != receipt["data_sha256"]:
        raise ValueError("Old cache hash mismatch")
    data = load_npz(path)
    required = {"indices", "labels", "target", "map0", "map1", "q", "loc", "flat", "positions", "maskedq", "high_drop", "random_mean_drop"}
    if not required.issubset(data) or data["q"].shape != (N, 10):
        raise ValueError("Incomplete original cache")
    for key in ("indices", "labels", "target"):
        if data[key].shape != (N,) or not np.issubdtype(data[key].dtype, np.integer):
            raise ValueError("Invalid cached identity array")
    if len(np.unique(data["indices"])) != N or not np.array_equal(np.bincount(data["labels"], minlength=10), np.full(10, 500)):
        raise ValueError("Not the fixed balanced validation population")
    if not ((data["target"] >= 0) & (data["target"] < 10)).all():
        raise ValueError("Invalid fixed target")
    if data["positions"].shape != (N, 11, 2) or data["maskedq"].shape != (N, 11, 10):
        raise ValueError("Invalid existing mask reference")
    original_positions = np.stack((data["loc"] // 25, data["loc"] % 25), 1)
    if not np.array_equal(original_positions, data["positions"][:, 0]):
        raise ValueError("Old joint location and positions disagree")
    return data, receipt


def mapped_raw(args, p, design):
    raw, labels, indices = p.load_validation(args.data_dir)
    lookup = {int(index): row for row, index in enumerate(indices)}
    try:
        rows = np.array([lookup[int(index)] for index in design["indices"]], dtype=np.int64)
    except KeyError as error:
        raise ValueError("Cache index outside original validation split") from error
    if not np.array_equal(indices[rows], design["indices"]) or not np.array_equal(labels[rows], design["labels"]):
        raise ValueError("Raw validation identity differs from cache order")
    return raw[torch.from_numpy(rows)]


def equal_position_check(positions, probabilities):
    counts, max_error = {}, 0.
    for left, right in ((0, 1), (0, 2), (1, 2)):
        same = np.all(positions[:, left] == positions[:, right], axis=1)
        counts[f"{METHODS[left]}__{METHODS[right]}"] = int(same.sum())
        if same.any():
            delta = float(np.max(np.abs(probabilities[same, left] - probabilities[same, right])))
            max_error = max(max_error, delta)
            if delta > ATOL:
                raise RuntimeError("Identical-position methods produced different q outputs")
    return {"same_position_counts": counts, "max_absolute_error": max_error, "atol": ATOL}


def infer_positions(model, raw, positions, stats, p, old_engine, event=None):
    before = p.state_hash(model); flags = {name: module.training for name, module in model.named_modules()}
    rng_before = rng_digest(); started = time.monotonic(); outputs = []; forward_images = 0; layout = []
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Only the explicitly gated GPU stages may infer models")
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        for start in range(0, len(raw), 16):
            x = p.normalise(raw[start:start + 16].to(device), stats)
            stacked = masked_stack(x, positions[start:start + len(x)])
            if len(layout) < 2:
                layout.append({"shape": list(stacked.shape), "stride": list(stacked.stride()), "dtype": str(stacked.dtype)})
            values = []
            for batch in stacked.split(64):
                a, b, q, *_ = old_engine.branches(model, batch)
                if not torch.equal(q, (a + b) / 2):
                    raise RuntimeError("Two-view q identity changed")
                if (not bool(torch.isfinite(q).all()) or bool((q < 0).any()) or bool((q > 1).any())
                        or not torch.allclose(q.sum(1), torch.ones(len(q), device=device), atol=3e-6, rtol=0)):
                    raise FloatingPointError("Invalid FP32 prediction probabilities")
                values.append(q.cpu().numpy()); forward_images += 2 * len(batch)
            outputs.append(np.concatenate(values).reshape(len(x), 3, 10))
            if event and (start % 128 == 0 or start + len(x) == len(raw)):
                event(start + len(x), forward_images)
    p.assert_frozen(model, before)
    if flags != {name: module.training for name, module in model.named_modules()} or rng_digest() != rng_before:
        raise RuntimeError("Inference changed module modes or RNG")
    torch.cuda.synchronize()
    result = np.concatenate(outputs)
    proof = {"forward_images": forward_images, "wall_seconds_including_pauses": time.monotonic() - started,
             "weights_BN_gradients_and_modes_unchanged": True, "RNG_unchanged_during_inference": True,
             "no_clean_forward": True, "layout_examples": layout, **equal_position_check(positions, result)}
    return result, proof


def rng_digest():
    h = hashlib.sha256()
    h.update(pickle.dumps(random.getstate()))
    h.update(pickle.dumps(np.random.get_state()))
    h.update(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_initialized():
        for value in torch.cuda.get_rng_state_all():
            h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def preserve_rng():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state); np.random.set_state(numpy_state); torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_npz(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)


def identity(args):
    cache_dir = args.cache_dir.resolve()
    original = read(cache_dir / "identity.json")
    reused = p.sources()
    if reused != original["source_sha256"] or p.data_identity(args.data_dir) != original["data"]:
        raise ValueError("The full5000 cache must have the unchanged public source/data identity")
    own = {name: sha(PACKAGE / name) for name in ("__init__.py", "run.py", "analysis.py")}
    files = {str(cache_dir / "identity.json"): sha(cache_dir / "identity.json")}
    caches, weights = {}, {}
    for seed in SEEDS:
        weight = getattr(args, f"weights_{seed}").resolve()
        digest = sha(weight)
        if digest != original["weights_sha256"][str(seed)] or digest != p.provenance()["model_weights_sha256"][str(seed)]:
            raise ValueError("Use the fixed original B BEST weight for each seed")
        weights[str(seed)] = {"path": str(weight), "sha256": digest}
        files[str(weight)] = digest
        path = cache_dir / "full" / f"seed{seed}.npz"
        receipt = read(path.with_suffix(".json"))
        if (receipt.get("identity_sha256") != sha(cache_dir / "identity.json")
                or receipt.get("source_sha256") != reused or receipt.get("data_sha256") != sha(path)):
            raise ValueError("Full cache receipt/source identity differs")
        caches[str(seed)] = {"sha256": sha(path), "receipt_sha256": sha(path.with_suffix(".json"))}
        files[str(path)] = sha(path)
        files[str(path.with_suffix(".json"))] = sha(path.with_suffix(".json"))
    for name in ("frozen_design.npz", "compute_complete.json", "GPU_bridge.json"):
        files[str(cache_dir / name)] = sha(cache_dir / name)
    out = args.output_dir.resolve()
    protected = [args.data_dir.resolve(), cache_dir, REPO, *[getattr(args, f"weights_{seed}").resolve() for seed in SEEDS]]
    if any(out == item or out.is_relative_to(item) or item.is_relative_to(out) for item in protected):
        raise ValueError("OUTPUT must be separate from source, data, cache and weights")
    return {"schema": "portable_joint_explanation_v1", "method_order": list(METHODS), "seeds": list(SEEDS),
            "n": N, "sources": own, "reused_sources": reused, "data": original["data"],
            "weights": weights, "cache_records": caches, "immutable_files": files,
            "torch": torch.__version__, "numpy": np.__version__, "new_training": 0,
            "official_or_external_test_opened": False, "fixed_target": "cached original seed42 prediction, locked before new inference"}


def prepare(args):
    if torch.cuda.is_initialized():
        raise RuntimeError("prepare is CPU-only; use a fresh process")
    current = identity(args)
    out = args.output_dir.resolve()
    if out.exists():
        if not (out / "identity.json").exists() or read(out / "identity.json") != current:
            raise ValueError("Nonempty or differently owned OUTPUT")
        receipt = read(out / "prepare.json")
        if sha(out / "prepared_design.npz") != receipt["prepared_design_sha256"]:
            raise ValueError("Prepared cache changed")
        return {"state": "reused_CPU_prepare", "new_forward_images": 0}
    design = load_npz(args.cache_dir / "frozen_design.npz")
    arrays = {key: design[key] for key in ("indices", "labels", "target")}
    diagnostics = []
    with p.preserve_runtime():
        torch.set_num_threads(8)
        for seed in SEEDS:
            data, _ = load_cache(args, seed)
            for key in arrays:
                if key in ("indices", "labels", "target") and not np.array_equal(data[key], arrays[key]):
                    raise ValueError("All seeds must have the same original image order and fixed targets")
            windows = method_windows(data["map0"], data["map1"])
            for key, value in windows.items():
                arrays[f"{key}_seed{seed}"] = value
            diagnostics.append({"seed": seed, "CPU_candidate_joint_window_mismatches": int(np.any(windows["positions"][:, 0] != data["positions"][:, 0], 1).sum())})
    mapped_raw(args, p, arrays)
    if identity(args) != current or torch.cuda.is_initialized():
        raise RuntimeError("CPU prepare changed protected inputs or initialized CUDA")
    out.mkdir()
    write(out / "identity.json", current)
    save_npz(out / "prepared_design.npz", arrays)
    receipt = {"passed": True, "identity_sha256": sha(out / "identity.json"),
               "prepared_design_sha256": sha(out / "prepared_design.npz"), "CPU_window_diagnostics": diagnostics,
               "GPU_all_method_window_freeze_still_required": True, "new_forward_images": 0}
    write(out / "prepare.json", receipt)
    return receipt


def prepared(args):
    out = args.output_dir.resolve()
    value = identity(args)
    if read(out / "identity.json") != value:
        raise ValueError("Prepared sources/data/cache/weights differ")
    gate = read(out / "prepare.json")
    if not gate["passed"] or gate["prepared_design_sha256"] != sha(out / "prepared_design.npz"):
        raise ValueError("CPU prepare does not bind this design")
    return out, value, load_npz(out / "prepared_design.npz")


def check(args):
    out, current, design = prepared(args)
    marker = out / "GPU_check.json"
    if marker.exists():
        value = read(marker)
        if not value["passed"] or value["identity_sha256"] != sha(out / "identity.json") or value["positions_sha256"] != sha(out / "frozen_positions.npz"):
            raise ValueError("Existing GPU check differs")
        return {"state": "reused_GPU_check_read_only", "new_forward_images": 0}
    if (out / "GPU_check_started.json").exists():
        raise ValueError("Preserve an incomplete check; use a new OUTPUT after inspection")
    raw = mapped_raw(args, p, design)
    stats = p.read(args.data_dir / "normalization.json")
    torch.cuda.init()
    torch.cuda.get_rng_state_all()
    before_rng = rng_digest()
    write(out / "GPU_check_started.json", {"fixed_first_images": 32, "identity_sha256": sha(out / "identity.json")})
    frozen = {key: design[key] for key in ("indices", "labels", "target")}
    receipts = []
    with p.preserve_runtime(), preserve_rng():
        for seed in SEEDS:
            runtime = p.configure_FP32(seed)
            cache, _ = load_cache(args, seed)
            windows = method_windows(cache["map0"], cache["map1"], device="cuda")
            if not np.array_equal(windows["positions"][:, 0], cache["positions"][:, 0]) or not np.array_equal(windows["flat"][:, 0], cache["flat"]):
                raise RuntimeError("GPU joint windows/flat flags must exactly match every original cached image")
            for key, value in windows.items():
                frozen[f"{key}_seed{seed}"] = value
            model = old_engine.load_model(getattr(args, f"weights_{seed}"), seed, stats, torch.device("cuda"))
            masked, proof = infer_positions(model, raw[:32], windows["positions"][:32], stats, p, old_engine)
            difference = float(np.max(np.abs(masked[:, 0] - cache["maskedq"][:32, 0])))
            if difference > ATOL:
                raise RuntimeError("The prespecified first32 old-q bridge failed")
            duplicate_positions = np.repeat(windows["positions"][:1, :1], 3, axis=1)
            duplicate, duplicate_proof = infer_positions(model, raw[:1], duplicate_positions, stats, p, old_engine)
            path = out / "check" / f"seed{seed}.npz"
            save_npz(path, {"indices": design["indices"][:32], "labels": design["labels"][:32], "target": design["target"][:32],
                            "positions": windows["positions"][:32], "maskedq": masked,
                            "duplicate_positions": duplicate_positions, "duplicate_maskedq": duplicate})
            receipts.append({"seed": seed, "passed": True, "n": 32, "runtime": runtime, "data_sha256": sha(path),
                             "joint_windows_all5000_equal_original": True, "first32_joint_q_max_abs": difference,
                             "first32_q_atol": ATOL, "compute": proof, "duplicate_compute": duplicate_proof,
                             "same_position_duplicate": equal_position_check(duplicate_positions, duplicate)})
            del model, cache, masked
            torch.cuda.empty_cache()
    if rng_digest() != before_rng or identity(args) != current:
        raise RuntimeError("Check changed RNG or protected inputs")
    save_npz(out / "frozen_positions.npz", frozen)
    gate = {"passed": True, "identity_sha256": sha(out / "identity.json"), "positions_sha256": sha(out / "frozen_positions.npz"),
            "seeds": receipts, "new_forward_images": sum(row["compute"]["forward_images"] + row["duplicate_compute"]["forward_images"] for row in receipts),
            "new_clean_forward_images": 0, "RNG_restored": True, "full5000_old_q_exact_bridge_claimed": False}
    write(marker, gate)
    return gate


def full(args):
    out, current, design = prepared(args)
    gate = read(out / "GPU_check.json")
    if (not gate["passed"] or gate["identity_sha256"] != sha(out / "identity.json")
            or gate["positions_sha256"] != sha(out / "frozen_positions.npz")):
        raise ValueError("The matching three-seed first32 check is required")
    if (out / "compute_complete.json").exists():
        complete = read(out / "compute_complete.json")
        if complete["identity_sha256"] != sha(out / "identity.json") or any(sha(out / f"seed{seed}.npz") != complete["data_sha256"][str(seed)] for seed in SEEDS):
            raise ValueError("Completed outputs changed")
        return {"state": "reused_full_read_only", "new_forward_images": 0}
    if (out / "full_started.json").exists():
        raise ValueError("Preserve partial inference; do not mix a new run with these outputs")
    windows = load_npz(out / "frozen_positions.npz")
    raw = mapped_raw(args, p, design)
    stats = p.read(args.data_dir / "normalization.json")
    torch.cuda.init()
    torch.cuda.get_rng_state_all()
    before_rng = rng_digest()
    write(out / "full_started.json", {"identity_sha256": sha(out / "identity.json"), "n": N})
    receipts = []
    with p.preserve_runtime(), preserve_rng():
        for seed in SEEDS:
            runtime = p.configure_FP32(seed)
            model = old_engine.load_model(getattr(args, f"weights_{seed}"), seed, stats, torch.device("cuda"))
            cache, _ = load_cache(args, seed)
            positions = windows[f"positions_seed{seed}"]
            masked, proof = infer_positions(model, raw, positions, stats, p, old_engine)
            target = design["target"]
            clean = cache["q"][np.arange(N), target]
            selected = masked[np.arange(N)[:, None], np.arange(3)[None, :], target[:, None]]
            drops = clean.astype(np.float64)[:, None] - selected.astype(np.float64)
            arrays = {"indices": design["indices"], "labels": design["labels"], "target": target, "positions": positions,
                      "clean_q_target": clean, "masked_q_target": selected, "drops": drops,
                      "old_joint_drop": cache["high_drop"], "random_mean_drop": cache["random_mean_drop"],
                      "flat": windows[f"flat_seed{seed}"], "tie_count": windows[f"tie_count_seed{seed}"]}
            path = out / f"seed{seed}.npz"
            save_npz(path, arrays)
            difference = float(np.max(np.abs(masked[:, 0] - cache["maskedq"][:, 0])))
            receipt = {"state": "computed", "seed": seed, "n": N, "method_order": list(METHODS),
                       "identity_sha256": sha(out / "identity.json"), "data_sha256": sha(path), "runtime": runtime,
                       "compute": proof, "old_joint_q_max_abs_all_classes": difference,
                       "old_joint_q_atol2e_6_passed": difference <= ATOL}
            write(path.with_suffix(".json"), receipt)
            receipts.append(receipt)
            del model, cache, masked
            torch.cuda.empty_cache()
    if rng_digest() != before_rng or identity(args) != current:
        raise RuntimeError("Full inference changed RNG or protected inputs")
    result = {"state": "completed", "identity_sha256": sha(out / "identity.json"),
              "data_sha256": {str(row["seed"]): row["data_sha256"] for row in receipts},
              "new_forward_images": sum(row["compute"]["forward_images"] for row in receipts),
              "full_old_q_bridge_is_diagnostic_not_a_gate": True, "new_clean_forward_images": 0}
    write(out / "compute_complete.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check", "full"):
        entry = commands.add_parser(name)
        entry.add_argument("--data-dir", type=Path, required=True)
        entry.add_argument("--cache-dir", type=Path, required=True, help="Existing full_explanation run directory containing full/seed42.npz etc.")
        for seed in SEEDS:
            entry.add_argument(f"--weights-{seed}", type=Path, required=True)
        entry.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"prepare": prepare, "check": check, "full": full}[args.command](args), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
