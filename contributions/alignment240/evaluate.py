"""Fixed BEST validation/clean-train replay; official test requires a six-BEST lock."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path, PurePosixPath
import math
import pickle

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from . import adapter as a


def authorize_test(paths, lock_path):
    if lock_path is None:
        raise ValueError("Official test is disabled without --test-lock")
    lock = a.read(lock_path); current = a.identity_sha(a.identity(paths))
    if not lock.get("approved_by_validation_only") or lock.get("portable_identity_sha256") != current or lock.get("policy") != ["raw", "two_view"]:
        raise ValueError("Test lock does not bind this portable source/data/Teacher identity")
    record = lock.get("analysis_confirmation")
    if not isinstance(record, dict) or a.sha(record["path"]) != record["sha256"]:
        raise ValueError("Missing immutable validation-confirmation reference")
    confirmation = a.read(record["path"])
    if (not confirmation.get("overall_confirmed") or confirmation.get("seeds") != list(a.SEEDS)
            or confirmation.get("portable_identity_sha256") != current):
        raise ValueError("The three-seed validation confirmation did not pass")
    checkpoints = lock.get("checkpoints", {})
    confirmed = confirmation.get("checkpoint_sha256", {})
    expected_keys = {f"{role}_seed{seed}" for role in a.ROLES for seed in a.SEEDS}
    if set(checkpoints) != expected_keys or set(confirmed) != expected_keys:
        raise ValueError("Exactly six validation-approved BEST identities are required")
    for key in expected_keys:
        weight = checkpoints[key]
        if not isinstance(weight, dict) or a.sha(weight["path"]) != weight["sha256"] or weight["sha256"] != confirmed[key]:
            raise ValueError("Locked weight differs from its confirmed validation identity")
    return lock


def dataset(paths, partition, lock_path):
    if partition in ("validation", "clean_train"):
        train, validation, stats = a.load_data(paths.data)
        split = a.read(paths.data / "splits/train_validation_seed42.json")
        key = "validation_indices" if partition == "validation" else "train_indices"
        return (validation if partition == "validation" else train), np.asarray(split[key], dtype=np.int64), stats
    authorize_test(paths, lock_path)  # before opening or hashing the official test batch
    manifest = a.read(paths.data / "dataset_manifest.json"); record = manifest["test"]
    parts = PurePosixPath(record["file"].replace("\\", "/")).parts
    if parts[:1] == ("data",):
        parts = parts[1:]
    filename = (paths.data / Path(*parts)).resolve()
    if not filename.is_relative_to(paths.data) or filename.name != "test_batch" or a.sha(filename) != record["sha256"]:
        raise ValueError("Official test path/checksum differs")
    with filename.open("rb") as stream:
        batch = pickle.load(stream, encoding="latin1")
    raw = np.asarray(batch["data"]).reshape(-1, 3, 32, 32).transpose((0, 2, 3, 1))
    images = torch.from_numpy(raw.copy()).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor(batch["labels"], dtype=torch.long)
    if len(labels) != 10000 or not torch.equal(torch.bincount(labels, minlength=10), torch.full((10,), 1000)):
        raise ValueError("Not the original balanced official test population")
    return TensorDataset(images, labels), np.arange(10000, dtype=np.int64), a.read(paths.data / "normalization.json")


def evaluate(paths, role, seed, checkpoint_path, history_path, partition, lock_path=None):
    if partition == "test":
        lock = authorize_test(paths, lock_path)
        allowed = lock["checkpoints"][f"{role}_seed{seed}"]
        if Path(allowed["path"]).resolve() != checkpoint_path.resolve() or allowed["sha256"] != a.sha(checkpoint_path):
            raise ValueError("Requested test checkpoint differs from the validated lock")
    identity = a.prepare(paths); cfg = a.config(seed, role)
    if history_path.name != "history.csv":
        raise ValueError("Provide the unmodified history.csv from the actual completed run")
    rows = a.history(history_path.parent, 240)
    selected = max(rows, key=lambda row: (row["validation_accuracy"], -row["validation_ce"]))
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if saved["config"] != cfg or saved["epoch"] != selected["epoch"]:
        raise ValueError("Checkpoint does not match fixed-recipe validation BEST")
    if any(saved["source_sha256"].get(name) != value for name, value in a.legacy_sources().items()):
        raise ValueError("Checkpoint does not contain the unchanged Source12 identity")
    cache_path = paths.output / "predictions" / partition / f"{role}_seed{seed}_BEST.npz"
    metadata_path = cache_path.with_suffix(".json")
    bound = {"portable_identity_sha256": a.identity_sha(identity), "checkpoint_sha256": a.sha(checkpoint_path),
             "history_sha256": a.sha(history_path), "partition": partition, "role": role, "seed": seed}
    if cache_path.exists() != metadata_path.exists():
        raise ValueError("Partial prediction cache; preserve it instead of silently replacing it")
    if cache_path.exists():
        previous = a.read(metadata_path)
        if previous["binding"] != bound or previous["npz_sha256"] != a.sha(cache_path):
            raise ValueError("Prediction cache belongs to different sources/weights/history")
        return previous
    data, indices, stats = dataset(paths, partition, lock_path)
    if saved["stats"] != stats:
        raise ValueError("Checkpoint normalization differs from the original train-only statistics")
    logits_out, probability_out = {}, {}
    with a.preserve_runtime():
        a.legacy.core.seed_everything(seed)
        model = a.legacy.model_module.build(cfg).to("cuda", memory_format=torch.channels_last)
        model.load_state_dict(saved["model"]); model.eval().requires_grad_(False)
        before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        transform = a.legacy.model_module.Transform(stats, cfg).cuda()
        def view(flip):
            name = "flip" if flip else "raw"; logits_out[name], probability_out[name] = [], []
            def capture(module, inputs, output):
                logits_out[name].append(output.detach().float().cpu().numpy())
                probability_out[name].append(output.detach().float().softmax(1).cpu().numpy())
            class Transform(nn.Module):
                def forward(self, images, training=False):
                    return transform(images.flip(-1) if flip else images, training=False)
            handle = model.register_forward_hook(capture)
            try:
                return a.legacy.engine.epoch_pass(model, a.legacy.engine.make_loader(data, 256), Transform().cuda(),
                        nn.CrossEntropyLoss(), torch.device("cuda"), amp=True)
            finally:
                handle.remove()
        native = view(False)
        flip_native = view(True) if partition != "clean_train" else None
        if model.training or any(p.grad is not None or p.requires_grad for p in model.parameters()):
            raise RuntimeError("Evaluation changed model mode or gradients")
        if any(not torch.equal(value.detach().cpu(), before[name]) for name, value in model.state_dict().items()):
            raise RuntimeError("Evaluation changed weights or BN state")
    labels = data.tensors[1].numpy()
    arrays = {"indices": indices, "labels": labels, "logits_raw": np.concatenate(logits_out["raw"]),
              "prob_raw": np.concatenate(probability_out["raw"])}
    secondary = None
    if partition != "clean_train":
        arrays.update(logits_flip=np.concatenate(logits_out["flip"]), prob_flip=np.concatenate(probability_out["flip"]))
        q = .5 * (arrays["prob_raw"].astype(np.float64) + arrays["prob_flip"].astype(np.float64))
        target_probability = q[np.arange(len(q)), labels]
        if not np.isfinite(q).all() or (target_probability <= 0).any():
            raise FloatingPointError("Nonpositive q target probability; no unregistered NLL clamp")
        arrays["prob_two_view"] = q
        secondary = {"accuracy": float((q.argmax(1) == labels).mean()), "NLL_FP64": float(-np.log(target_probability).mean())}
    if partition == "validation" and (native["accuracy"] != selected["validation_accuracy"] or abs(native["ce"] - selected["validation_ce"]) > 1e-6):
        raise RuntimeError("Native BF16/batch256 BEST replay differs from the supplied history")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(cache_path.name + ".new.npz")
    np.savez_compressed(temporary, **arrays); temporary.replace(cache_path)
    ref = lambda path: {"path": str(Path(path).resolve()), "sha256": a.sha(path)}
    metadata = {"binding": bound, "partition": partition, "method": role, "seed": seed, "n": len(data),
                "batch_size": 256, "batch_count": math.ceil(len(data) / 256), "last_batch_size": (len(data) - 1) % 256 + 1,
                "augmentation": False, "npz_sha256": a.sha(cache_path), "checkpoint": {**ref(checkpoint_path), "kind": "BEST", "epoch": saved["epoch"]},
                "history": ref(history_path), "checkpoint_source_sha256": saved["source_sha256"],
                "portable_source_sha256": identity["source_sha256"], "raw_native_metrics": native, "flip_native_metrics": flip_native,
                "secondary_two_view": secondary, "model_BN_gradients_unchanged": True, "RNG_restored": True,
                "CE_definition": "original BF16 epoch_pass batch-weighted hard-label CE; not FP64 probability NLL",
                "two_view_definition": "GPU FP32 softmax per BF16 view; uncalibrated FP64 probability mean, no clamp",
                "historical_test_is_not_blind": True, "official_test_loaded": partition == "test"}
    a.write(metadata_path, metadata)
    if a.identity(paths) != identity:
        raise RuntimeError("Portable source/input identity changed during evaluation")
    return metadata
