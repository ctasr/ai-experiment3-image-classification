"""Small Source12 path adapter reusing the accepted portable data/Teacher helper.

No original file is edited. A new checkpoint has a separate Source12+helper+
alignment240 identity; it is never described as an original Source10 artifact.
"""
import sys
sys.dont_write_bytecode = True

from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from contributions.alignment import adapter as legacy
from contributions.alignment.check import equal
import horizon_study.train as horizon

PACKAGE = Path(__file__).resolve().parent
REPO = legacy.REPO
SEEDS = (42, 17, 73)
ROLES = {"A": "crop_mix", "B": "mixed_view"}
Paths, add_paths = legacy.Paths, legacy.add_paths
read, sha, write = legacy.read, legacy.sha, legacy.write
load_data, preserve_runtime, process_lock = legacy.load_data, legacy.preserve_runtime, legacy.process_lock
_helper_sources = legacy.sources


def legacy_sources():
    expected = read(REPO / "results_horizon/source_manifest.json")["source_sha256"]
    if len(expected) != 12 or any(sha(REPO / name) != digest for name, digest in expected.items()):
        raise ValueError("Frozen Source12 differs from the historical horizon recipe")
    return expected


def sources():
    original = legacy_sources()
    helpers = _helper_sources()
    if any(name in original and original[name] != digest for name, digest in helpers.items()):
        raise ValueError("Source10 helper and Source12 share inconsistent original sources")
    extra = {"contributions/alignment/check.py": sha(REPO / "contributions/alignment/check.py")}
    extra.update({"contributions/alignment240/" + name: sha(PACKAGE / name)
                  for name in ("__init__.py", "adapter.py", "run.py", "evaluate.py", "config.json")})
    return {**original, **helpers, **extra}


def config(seed, role, pilot2048=False):
    if seed not in SEEDS or role not in ROLES:
        raise ValueError("Only the fixed A/B roles and seeds42/17/73 are defined")
    value = read(PACKAGE / "config.json")
    if (value["width"], value["epochs"], value["warmup_epochs"], value["distill_alpha"], value["distill_temperature"]) != (48, 240, 5, .25, 1.):
        raise ValueError("The fixed48/240 recipe changed")
    value.update(seed=seed, alignment=ROLES[role])
    if pilot2048:
        value["pilot_samples"] = 2048
    return value


def identity(paths):
    base = legacy.input_identity(paths)  # accepted Teacher42/data/ImageNet checks
    return {"kind": "portable_alignment240_v1", "source_sha256": sources(),
            "legacy_Source12_sha256": legacy_sources(), "data": base["data"],
            "teacher_identity": base["teacher_identity"],
            "imagenet_initialization_sha256": base["imagenet_initialization_sha256"],
            "recipe": read(PACKAGE / "config.json"),
            "runtime": {"torch": torch.__version__, "numpy": np.__version__},
            "training_core_delegated_unchanged": True}


def identity_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_paths(paths):
    for source in (paths.data, paths.cutmix, paths.transfer, paths.imagenet, REPO, PACKAGE):
        if paths.output == source or source.is_relative_to(paths.output):
            raise ValueError("Output must not contain data, weights or source files")
    if paths.output.is_relative_to(paths.data) or paths.output.is_relative_to(REPO) or paths.output.is_relative_to(PACKAGE):
        raise ValueError("Use a separate output directory outside data and both source packages")


def prepare(paths):
    validate_paths(paths); value = identity(paths)
    marker = paths.output / "alignment240_identity.json"
    if marker.exists():
        if read(marker) != value:
            raise ValueError("Output belongs to different sources, recipe, runtime or inputs")
    elif paths.output.exists() and any(paths.output.iterdir()):
        raise ValueError("Unowned nonempty output directory")
    else:
        paths.output.mkdir(parents=True, exist_ok=True)
        write(marker, value)
        write(paths.output / "source_manifest.json", {"source_sha256": value["source_sha256"],
              "legacy_Source12_sha256": value["legacy_Source12_sha256"],
              "new_portable_identity": True})
        write(paths.output / "teacher_identity.json", value["teacher_identity"])
    return value


@contextmanager
def training_scope(paths):
    """Reuse portable Teacher/data routing; extend the Source12 wrapper paths."""
    saved = [(legacy, "sources", legacy.sources), (legacy.core, "source_hashes", legacy.core.source_hashes)]
    saved += [(obj, key, getattr(obj, key)) for obj in (horizon, horizon.capacity) for key in ("OUT", "DIRECTORY")]
    saved += [(horizon.capacity, "write_json", horizon.capacity.write_json)]
    original_write = horizon.capacity.write_json
    def capacity_write(path, value):
        path = Path(path).resolve()
        if not path.is_relative_to(paths.output):
            raise ValueError("Capacity wrapper attempted a write outside owned output")
        original_write(path, value)
    try:
        legacy.sources = sources
        legacy.core.source_hashes = sources
        for obj in (horizon, horizon.capacity):
            obj.OUT, obj.DIRECTORY = paths.output, paths.output / "runs"
        horizon.capacity.write_json = capacity_write
        with legacy.training_scope(paths):
            yield
    finally:
        for obj, key, value in reversed(saved):
            setattr(obj, key, value)


def history(folder, epochs=None):
    config_path = Path(folder) / "config.json"
    actual_config = read(config_path) if config_path.exists() else read(Path(folder) / "result.json")["config"]
    role = next((r for r, alignment in ROLES.items() if alignment == actual_config.get("alignment")), None)
    pilot = actual_config.get("pilot_samples")
    if role is None or pilot not in (None, 2048) or actual_config != config(actual_config.get("seed"), role, pilot == 2048):
        raise ValueError("History is not the fixed formal or registered2048 pilot recipe")
    train_samples, validation_samples = (2048, 1000) if pilot == 2048 else (45000, 5000)
    with (Path(folder) / "history.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [{k: int(v) if k in ("epoch", "train_samples", "validation_samples") else float(v)
                 for k, v in row.items()} for row in csv.DictReader(stream)]
    if not rows or [r["epoch"] for r in rows] != list(range(1, len(rows) + 1)) or (epochs is not None and len(rows) != epochs):
        raise ValueError("Incomplete or noncontiguous history")
    for i, row in enumerate(rows):
        factor = (i + 1) / 5 if i < 5 else .5 * (1 + math.cos(math.pi * min(i - 5, 235) / 235))
        if (row["train_samples"] != train_samples or row["validation_samples"] != validation_samples
                or abs(row["learning_rate"] - .1 * factor) > 1e-14
                or not all(math.isfinite(v) for v in row.values())):
            raise ValueError("Full population, true240 schedule or finite metrics differ")
    return rows


def independent_runs(actual, reference):
    actual, reference = Path(actual).resolve(), Path(reference).resolve()
    if (actual == reference or actual.is_relative_to(reference) or reference.is_relative_to(actual)
            or (actual.exists() and reference.exists() and actual.samefile(reference))):
        raise ValueError("Independent directories are required; self-comparison or directory aliases cannot certify a proof")
    for left in (actual / "last.pt", actual / "best.pt"):
        for right in (reference / "last.pt", reference / "best.pt"):
            if left.exists() and right.exists() and left.samefile(right):
                raise ValueError("Independent checkpoint files are required; samefile aliases cannot certify a proof")
    return actual, reference


def compare_runs(actual, reference, epochs):
    if epochs not in (3, 8, 240):
        raise ValueError("Only an explicit3/8-epoch short proof or full240 reproduction is defined")
    actual, reference = independent_runs(actual, reference)
    xrows, yrows = history(actual, epochs), history(reference, epochs)
    without_time = lambda rows: [{k: v for k, v in row.items() if k != "seconds"} for row in rows]
    equal(without_time(xrows), without_time(yrows), "non_time_history")
    proofs = {}
    for name in ("last.pt", "best.pt"):
        x = torch.load(actual / name, map_location="cpu", weights_only=False)
        y = torch.load(reference / name, map_location="cpu", weights_only=False)
        cfg = x["config"]; role = next((r for r, alignment in ROLES.items() if alignment == cfg.get("alignment")), None)
        if (role is None or cfg != config(cfg.get("seed"), role, cfg.get("pilot_samples") == 2048)
                or y["config"] != cfg or (epochs == 240 and cfg.get("pilot_samples"))):
            raise ValueError("Comparison does not use the fixed true48/240 recipe")
        for key in ("epoch", "config", "model", "stats"):
            equal(x[key], y[key], name + "." + key)
        if name == "last.pt":
            for key in ("optimizer", "scheduler", "rng", "best_accuracy", "best_ce"):
                equal(x[key], y[key], name + "." + key)
            if not x["rng"]["cuda"] or not y["rng"]["cuda"]:
                raise ValueError("A CPU-only synthetic checkpoint cannot certify GPU training")
        proofs[name] = {"actual_sha256": sha(actual / name), "reference_sha256": sha(reference / name),
                        "numeric_state_exact": True, "source_identity_equal": x["source_sha256"] == y["source_sha256"]}
    return {"passed": True, "epochs": epochs, "full240_reproduction": epochs == 240,
            "non_time_history_exact": True, "checkpoints": proofs,
            "source_metadata_may_differ": True, "checkpoint_byte_equality_claimed": False}
