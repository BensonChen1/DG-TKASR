"""Frozen-model score cache required by stagewise SSTF / HardSmooth.

This module only collects normal scores and causal teacher persistence for test
frames. It does not implement or train the retired adaptive reliability gate.
Existing checkpoints, calibrations, evaluations and matching completed cache
files are never rewritten. Missing cache videos are rebuilt independently.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

SCENES = (
    ("Bike Roundabout", "bike"),
    ("Crossroads", "crossroads"),
    ("Highway", "highway"),
    ("Railway Inspection", "railway"),
    ("Vehicle Roundabout", "vehicle_roundabout"),
    ("Solar Panel Inspection", "solar_panel"),
    ("Farmland Inspection", "farmland"),

    # UCSD Ped2
    #("UCSDped2_madvit", "ped2"),
    ("UCSDped2", "ped2"),
    ("avenue", "avenue"),
    ("UIT-ADrone","uit"),
)
SCENE_NAME = {slug: name for name, slug in SCENES}
MODES = {"joint": "tsd_joint", "frozen": "tsd_frozen"}
NORMAL_FIELDS = ("spatial", "patch", "global", "patch_persistence", "global_persistence", "valid")
PERSIST_FIELDS = ("patch_persistence", "global_persistence", "valid")

def read_json(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def save_npz(path: Path, **values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_selection(spec: str, choices: set[str], label: str) -> list[str]:
    if spec.strip().lower() == "all":
        return sorted(choices, key=lambda x: list(choices).index(x))
    selected = list(dict.fromkeys(x.strip().lower() for x in spec.split(",") if x.strip()))
    if not selected or set(selected) - choices:
        raise ValueError(f"Invalid {label}: {spec}; allowed: all or {sorted(choices)}")
    return selected


def select_scenes(spec: str) -> list[str]:
    if spec.strip().lower() == "all":
        return [
            slug for _, slug in SCENES
            if slug not in ("ped2", "avenue","uit")
        ]

    selected = parse_selection(
        spec, set(SCENE_NAME), "scenes"
    )

    return [
        slug for _, slug in SCENES
        if slug in selected
    ]


def select_models(spec: str) -> list[str]:
    selected = parse_selection(spec, set(MODES), "models")
    return [mode for mode in MODES if mode in selected]


def load_npz(path: Path, fields: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        missing = set(fields) - set(z.files)
        if missing:
            raise ValueError(f"{path}: missing keys {sorted(missing)}")
        a = {k: np.asarray(z[k]).reshape(-1).copy() for k in fields}
    if not a or len(set(len(v) for v in a.values())) != 1:
        raise ValueError(f"{path}: inconsistent vector sizes")
    return a


def validate_normal_score_parity(normal_files: list[Path], normal_cal: dict) -> None:
    """Check independently replayed normal scores match saved Faithful scales.

    This catches mismatched training frames, transforms or model versions.
    Allow small differences between CPU/CUDA inference runtimes.
    """
    scales = normal_cal["scales"]
    for branch in ("spatial", "patch", "global"):
        if branch not in scales:
            continue
        all_values = []
        for path in normal_files:
            values = load_npz(path, (branch,))
            a = values[branch].astype(np.float64)
            all_values.append(a[np.isfinite(a)])
        x = np.concatenate(all_values)
        if not len(x):
            raise ValueError(f"No finite normal scores for {branch}")
        median = float(np.median(x))
        iqr = float(np.percentile(x, 75) - np.percentile(x, 25))
        scale = max(iqr / 1.349, 0.1 * float(np.std(x)), 1e-8)
        reference = scales[branch]
        ref_scale = float(reference["scale"])
        ref_median = float(reference["median"])
        if int(reference.get("n", len(x))) != len(x):
            raise ValueError(f"Normal calibration count differs for {branch}: "
                             f"saved={reference.get('n')} replayed={len(x)}")
        median_diff = abs(median - ref_median) / max(ref_scale, 1e-8)
        scale_diff = abs(scale - ref_scale) / max(ref_scale, 1e-8)
        if median_diff > 0.05 or scale_diff > 0.05:
            raise ValueError(f"Normal score parity failed for {branch}: "
                             f"median discrepancy={median_diff:.2%} normal-scale units, "
                             f"scale discrepancy={scale_diff:.2%}")


def validate_origin(model_dir: Path, normal_name: str, tag: str) -> tuple[dict, Path, Path]:
    cal_file = model_dir / "calibration" / (normal_name + ".json")
    summary_file = model_dir / "evaluation" / tag / "summary.json"
    if not cal_file.is_file() or not summary_file.is_file():
        raise FileNotFoundError(f"Expected complete Faithful v2 calibration/evaluation: {cal_file}, {summary_file}")
    cal = read_json(cal_file)
    summ = read_json(summary_file)
    if cal.get("checkpoint_sha256") != sha256(model_dir / "last.pt"):
        raise ValueError(f"{model_dir}: checkpoint changed since calibration")
    if summ.get("calibration", {}).get("checkpoint_sha256") != cal.get("checkpoint_sha256"):
        raise ValueError(f"{model_dir}: evaluation and calibration checkpoint disagree")
    if summ.get("calibration", {}).get("weights") != cal.get("weights"):
        raise ValueError(f"{model_dir}: evaluation and calibration fusion weights disagree")
    return cal, cal_file, summary_file


def source_record(scene: str, model: str, model_dir: Path, cal_file: Path, tag: str) -> dict:
    return {
        "scene": scene, "model": model,
        "model_dir": str(model_dir.resolve()),
        "checkpoint_sha256": sha256(model_dir / "last.pt"),
        "normal_calibration_sha256": sha256(cal_file),
        "tag": tag,
        "protocol": "normal training data only for gate fitting; test labels for evaluation only",
    }


def score_normal_training_video(ctx, scorer, folder: Path, mean, std, progress: bool) -> dict:
    """Replay original frame dataset with existing StreamingScorer, unmodified."""
    import torch
    from .reporting import official_video_dataset
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda it, **kw: it
    ds = official_video_dataset(ctx, folder, mean, std)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    scorer.reset(folder.name)
    outputs = {k: [] for k in NORMAL_FIELDS}
    for idx, batch in enumerate(tqdm(dl, desc=f"normal {folder.name}", disable=not progress)):
        frame = batch["standard"][:, 0].to(ctx.device).float()
        record = scorer.step(frame, folder.name, idx)
        for key in NORMAL_FIELDS:
            outputs[key].append(record[key])
    return {k: np.asarray(v, dtype=bool if k == "valid" else np.float64) for k, v in outputs.items()}


def score_test_teacher_persistence(ctx, teacher, folder: Path, mean, std, orig_valid: np.ndarray,
                                   *, shift: int, topk_fraction: float, progress: bool) -> dict:
    """Recompute ONLY teacher feature persistence for the exact test frames.

    No Student or ST-RWKV forward pass is needed on TEST because their
    prediction/spatial scores already exist in Faithful v2's original .npz.
    Teacher uses only frames <= the frame currently being scored (causal).
    """
    import torch
    from .reporting import official_video_dataset
    from .source_bridge import FeatureCapture, target_features
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda it, **kw: it
    if shift < 1:
        raise ValueError("Checkpoint shift must be >=1")
    ds = official_video_dataset(ctx, folder, mean, std)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    queue = deque(maxlen=shift + 1)
    output = {"patch_persistence": [], "global_persistence": [], "valid": []}
    tc = FeatureCapture(teacher)
    try:
        teacher.eval()
        with torch.no_grad():
            for idx, batch in enumerate(tqdm(dl, desc=f"teacher {folder.name}", disable=not progress)):
                frame = batch["standard"][:, 0].to(ctx.device).float()
                current = target_features(tc(frame))
                queue.append(current)
                expected_valid = bool(orig_valid[idx]) if idx < len(orig_valid) else False
                out_p = out_g = float("nan")
                if expected_valid:
                    if len(queue) != shift + 1:
                        raise ValueError(f"{folder.name}: temporal valid mask earlier than shift")
                    previous = queue[0]
                    err_p = (previous["patch"] - current["patch"]).square().mean(-1)
                    count = max(1, math.ceil(err_p.shape[-1] * topk_fraction))
                    out_p = float(err_p.topk(count, dim=-1).values.mean())
                    out_g = float((previous["global"] - current["global"]).square().mean(-1).mean())
                output["valid"].append(expected_valid)
                output["patch_persistence"].append(out_p)
                output["global_persistence"].append(out_g)
    finally:
        tc.close()
    if len(output["valid"]) != len(orig_valid):
        raise ValueError(f"Test video frame-count mismatch: {folder.name}: {len(output['valid'])} != {len(orig_valid)}")
    return {k: np.asarray(v, dtype=bool if k == "valid" else np.float64) for k, v in output.items()}


def _cache_root(args) -> Path:
    value = getattr(args, "cache_root", None)
    if value is None:
        value = getattr(args, "output_dir", None)
    if value is None:
        raise ValueError("A cache_root is required for score-cache preparation")
    return Path(value).resolve()


def _validate_roots(input_root: Path, cache_root: Path) -> None:
    if input_root == cache_root or input_root in cache_root.parents or cache_root in input_root.parents:
        raise ValueError("Score cache must be separate from model/checkpoint directories")
    project = Path.cwd().resolve()
    forbidden = ("code", "weights", "experiments", "dataset_madvit", "madvit_stagewise", "madvit_faithful", ".git")
    if cache_root == project or any(cache_root == project / name or project / name in cache_root.parents for name in forbidden):
        raise ValueError("Score cache cannot overwrite the project root, source, weights, or dataset")


def ensure_source(dst: Path, expected: dict, resume: bool) -> None:
    """Keep the legacy adaptive collector's source.json schema unchanged."""
    path = dst / "source.json"
    if path.is_file():
        if read_json(path) != expected:
            raise ValueError(f"Source/config changed; refusing to mix score caches: {path}")
        if not resume:
            raise FileExistsError(f"Score cache exists: {dst}; pass --resume to reuse and repair missing files")
        return
    if dst.exists() and any(dst.iterdir()):
        raise RuntimeError(f"Nonempty score cache has no source.json: {dst}; use a new cache root")
    dst.mkdir(parents=True, exist_ok=True)
    write_json(path, expected)


def _video_name(value: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"Unsafe video name in normal calibration: {value!r}")
    return value


def _validate_arrays(path: Path, fields: tuple[str, ...], expected_valid=None) -> dict:
    cached = load_npz(path, fields)
    if not len(cached["valid"]):
        raise ValueError(f"Empty score cache: {path}")
    if not np.isin(cached["valid"], [False, True]).all():
        raise ValueError(f"Invalid validity mask in {path}")
    valid = cached["valid"].astype(bool)
    if expected_valid is not None and not np.array_equal(valid, np.asarray(expected_valid, bool).reshape(-1)):
        raise ValueError(f"Cached test validity differs from the existing model evaluation: {path}")
    for key in fields:
        if key == "valid":
            continue
        values = np.asarray(cached[key], dtype=np.float64)
        selected = values if key == "spatial" else values[valid]
        if not np.isfinite(selected).all():
            raise ValueError(f"Nonfinite valid {key} values in {path}")
        if key != "spatial" and np.any(selected < -1e-10):
            raise ValueError(f"Negative prediction/persistence errors in {path}")
    return cached


def prepare_one(args, scene: str, model: str) -> dict:
    """Build only missing cache videos; complete caches never load models.

    The old normal-cache and test-persistence file formats are preserved. A
    corrupt or conflicting completed cache raises instead of being overwritten.
    ``only`` may be normal, test, or both; no anomaly labels are loaded here.
    """
    if scene not in SCENE_NAME or model not in MODES:
        raise ValueError(f"Unknown scene/model: {scene}/{model}")
    input_root, cache_root = Path(args.input_root).resolve(), _cache_root(args)
    _validate_roots(input_root, cache_root)
    only = getattr(args, "only", "both")
    if only not in {"normal", "test", "both"}:
        raise ValueError("only must be normal, test, or both")
    need_normal, need_test = only != "test", only != "normal"
    model_dir = input_root / scene / MODES[model]
    dst = cache_root / scene / model
    normal_cal, normal_file, _ = validate_origin(model_dir, args.calibration, args.tag)
    expected = source_record(scene, model, model_dir, normal_file, args.tag)
    ensure_source(dst, expected, bool(getattr(args, "resume", False)))

    normal_names = [_video_name(name) for name in normal_cal.get("normal_training_videos_used_for_scale", [])]
    if need_normal and (not normal_names or len(set(normal_names)) != len(normal_names)):
        raise ValueError("Normal calibration must record its unique normal_training_videos_used_for_scale")
    normal_cache = dst / "normal_scores"
    normal_targets = {name: normal_cache / f"{name}.npz" for name in normal_names}
    missing_normal = []
    if need_normal:
        existing = {path.stem for path in normal_cache.glob("*.npz") if not path.name.endswith(".writing.npz")}
        unexpected = existing - set(normal_names)
        if unexpected:
            raise ValueError(f"Normal cache contains videos absent from calibration: {sorted(unexpected)}")
        for name, target in normal_targets.items():
            if target.is_file():
                _validate_arrays(target, NORMAL_FIELDS)
            else:
                missing_normal.append(name)

    original_files = sorted((model_dir / "evaluation" / args.tag).glob("*.npz")) if need_test else []
    if need_test and not original_files:
        raise FileNotFoundError(f"No original per-video test evaluations under {model_dir / 'evaluation' / args.tag}")
    persistence_dir = dst / "test_persistence"
    missing_test = []
    for original in original_files:
        mask = load_npz(original, ("valid",))["valid"].astype(bool)
        target = persistence_dir / original.name
        if target.is_file():
            _validate_arrays(target, PERSIST_FIELDS, mask)
        else:
            missing_test.append((original, mask))

    if not missing_normal and not missing_test:
        if need_normal:
            validate_normal_score_parity(list(normal_targets.values()), normal_cal)
        print(f"[CACHE READY] {scene}/{model}: existing {only} cache verified; no model inference", flush=True)
        return {"normal_created": 0, "test_created": 0, "source": expected}

    # Imports and large checkpoint loading are delayed until a cache is missing.
    import torch
    from .temporal_run import load_temporal
    from .streaming import StreamingScorer
    device = str(getattr(args, "device", "cpu"))
    workers = int(getattr(args, "workers", 0))
    if workers < 0:
        raise ValueError("workers must be nonnegative")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Missing score caches need inference, but CUDA is unavailable. Pass --device cpu to rebuild them.")
    ctx, _, _, teacher, student, predictor, mean, std, ckpt = load_temporal(model_dir, device, workers)
    progress = bool(getattr(args, "progress", True))
    with torch.inference_mode():
        if missing_normal:
            train_root = ctx.data_root / "train" / "frames"
            actual_names = sorted(path.name for path in train_root.iterdir() if path.is_dir())
            if set(actual_names) != set(normal_names):
                raise ValueError("Current normal training video names differ from saved normal calibration")
            scorer = StreamingScorer(SimpleNamespace(**ctx.namespace), teacher, student, predictor,
                                     ckpt["settings"], float(normal_cal["topk_fraction"]))
            try:
                for name in missing_normal:
                    values = score_normal_training_video(ctx, scorer, train_root / name, mean, std, progress)
                    save_npz(normal_targets[name], **values)
                    _validate_arrays(normal_targets[name], NORMAL_FIELDS)
                    print(f"[CACHE SAVED] normal {scene}/{model}/{name}: {len(values['valid'])} frames", flush=True)
            finally:
                scorer.close()
            validate_normal_score_parity(list(normal_targets.values()), normal_cal)

        for original, mask in missing_test:
            folder = ctx.data_root / "test" / "frames" / original.stem
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing original test video frames: {folder}")
            values = score_test_teacher_persistence(
                ctx, teacher, folder, mean, std, mask,
                shift=int(ckpt["settings"]["shift"]),
                topk_fraction=float(normal_cal["topk_fraction"]), progress=progress)
            target = persistence_dir / original.name
            save_npz(target, **values)
            _validate_arrays(target, PERSIST_FIELDS, mask)
            print(f"[CACHE SAVED] test persistence {scene}/{model}/{original.stem}: {len(values['valid'])} frames", flush=True)
    return {"normal_created": len(missing_normal), "test_created": len(missing_test), "source": expected}


def ensure_score_cache(args, scene: str, model: str, *, need_normal: bool = True, need_test: bool = True) -> dict:
    """Idempotent missing-cache repair used by fusion and HardSmooth stages."""
    if not need_normal and not need_test:
        return {"normal_created": 0, "test_created": 0}
    prepared = SimpleNamespace(
        input_root=Path(args.input_root), cache_root=Path(args.cache_root),
        calibration=args.calibration, tag=args.tag,
        device=getattr(args, "device", "cpu"), workers=getattr(args, "workers", 0),
        progress=getattr(args, "progress", True), resume=True,
        only="both" if need_normal and need_test else ("normal" if need_normal else "test"),
    )
    return prepare_one(prepared, scene, model)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Generate missing normal scores and causal test teacher persistence")
    prepare.add_argument("--input-root", type=Path, default=Path("runs/madvit_stagewise/models"))
    prepare.add_argument("--cache-root", "--output-dir", dest="cache_root", type=Path, default=Path("runs/madvit_stagewise/score_cache"))
    prepare.add_argument("--scenes", default="all")
    prepare.add_argument("--models", default="joint")
    prepare.add_argument("--tag", default="test")
    prepare.add_argument("--calibration", default="normal")
    prepare.add_argument("--device", default="cpu", help="Used only to infer missing cache videos")
    prepare.add_argument("--workers", type=int, default=0)
    prepare.add_argument("--only", choices=("normal", "test", "both"), default="both")
    prepare.add_argument("--resume", action="store_true", help="Verify existing cache files and rebuild missing ones")
    prepare.add_argument("--no-progress", dest="progress", action="store_false")
    prepare.set_defaults(progress=True)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    for name in ("tag", "calibration"):
        value = getattr(args, name)
        if not value.replace("_", "").replace("-", "").isalnum():
            parser.error(f"Unsafe {name}")
    for scene in select_scenes(args.scenes):
        for model in select_models(args.models):
            prepare_one(args, scene, model)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, FileNotFoundError, KeyError, OSError) as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
