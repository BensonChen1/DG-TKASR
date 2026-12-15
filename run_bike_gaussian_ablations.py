#!/usr/bin/env python3
"""Two Bike Roundabout ablations: Baseline+Gaussian and JointFixed+Gaussian.

Use exactly the existing baseline/joint checkpoints, per-video TEST scores,
normal-training-only splits, and Gaussian RankV2 objective. HardSmooth weights,
outputs, and the full-model learned sigma are NEVER loaded.

    python -u run_bike_gaussian_ablations.py run --variant both --resume
    python -u run_bike_gaussian_ablations.py run --variant both \
        --experiment-root runs/YOUR_COMPLETE_BIKE_RUN --resume

This file must be placed in the MAD-ViT repository root beside
run_madvit_stagewise.py. No original source files are modified.
"""
from __future__ import annotations

import csv
import gc
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from madvit_stagewise import gaussian_rankv2 as gr
from madvit_stagewise import fusion as fu
from madvit_stagewise.original import load_baseline, test_identity
from madvit_stagewise.reporting import score_video
from madvit_stagewise.streaming import StreamingScorer
from madvit_stagewise.common import sha256

VERSION = "bike_baseline_and_joint_fixed_gaussian_ablation_v1"
TRACKS = ("baseline", "joint_fixed")


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    temp.replace(path)


def write_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".writing.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def detect_root(optional: Path | None) -> Path:
    if optional is not None:
        root = optional.expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Experiment root not found: {root}")
        return root
    candidates = sorted(set(
        p.parents[3].resolve()
        for p in Path("runs").glob("*/models/bike/baseline/baseline_meta.json")
        if (p.parents[1] / "tsd_joint" / "last.pt").is_file()
    ))
    if len(candidates) == 1:
        print(f"[AUTO] Using Bike experiment root: {candidates[0]}", flush=True)
        return candidates[0]
    print("[ROOT] Found candidate completed Bike runs:", flush=True)
    for p in candidates:
        print("   ", p, flush=True)
    if not candidates:
        print("[HINT] find runs -path '*/models/bike/baseline/baseline_meta.json'", flush=True)
    raise RuntimeError("Pass --experiment-root runs/<YOUR_COMPLETED_RUN> to select the right model weights")


def track_dir(args, track: str) -> Path:
    return args.output_root / track / args.mode


def paths_for(root: Path, tag: str, calibration: str) -> dict:
    base = root / "models/bike/baseline"
    joint = root / "models/bike/tsd_joint"
    cache = root / "score_cache/bike/joint"
    prep = root / "fusion_pairs/bike/joint/prepare.json"
    needed = (
        base / "baseline_meta.json", base / "checkpoints/best_t.pth",
        base / "teacher_full.pt", base / "evaluation" / tag / "summary.json",
        joint / "last.pt", joint / "evaluation" / tag / "summary.json",
        joint / "calibration" / (calibration + ".json"),
        cache / "source.json", prep,
    )
    for path in needed:
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete source run; missing {path}")
    bm = read_json(base / "baseline_meta.json")
    if bm.get("type") != "official_main" or not bm.get("complete"):
        raise RuntimeError("Baseline metadata does not describe a complete original MAD-ViT baseline")
    if sha256(base / "checkpoints/best_t.pth") != bm["student_sha256"]:
        raise RuntimeError("Baseline Student checkpoint changed")
    if sha256(base / "teacher_full.pt") != bm["teacher_sha256"]:
        raise RuntimeError("Baseline Teacher checkpoint changed")
    bs = read_json(base / "evaluation" / tag / "summary.json")
    js = read_json(joint / "evaluation" / tag / "summary.json")
    if bs["baseline_sha256"] != bm["student_sha256"]:
        raise RuntimeError("Baseline evaluation Student checkpoint mismatch")
    if js["baseline_sha256"] != bm["student_sha256"]:
        raise RuntimeError("Joint evaluation belongs to another baseline Student")
    if bs["test_identity"] != js["test_identity"]:
        raise RuntimeError("Baseline and Joint evaluate different test frames/labels")
    cal = read_json(joint / "calibration" / (calibration + ".json"))
    if cal["checkpoint_sha256"] != sha256(joint / "last.pt"):
        raise RuntimeError("Joint calibration belongs to another Joint checkpoint")
    if not all(k in cal["scales"] for k in ("spatial", "patch", "global")):
        raise RuntimeError("Normal calibration must contain all three score branches")
    cache_meta = read_json(cache / "source.json")
    if cache_meta.get("checkpoint_sha256") != sha256(joint / "last.pt"):
        raise RuntimeError("Normal score cache checkpoint mismatch")
    if cache_meta.get("normal_calibration_sha256") != sha256(joint / "calibration" / (calibration + ".json")):
        raise RuntimeError("Normal score cache calibration mismatch")
    prep_doc = read_json(prep)
    split = prep_doc.get("prepare", {}).get("split")
    if not isinstance(split, dict) or split.get("type") not in (
        "hold_out_last_normal_video", "nonoverlapping_temporal_blocks_with_gap"
    ):
        raise RuntimeError("No compatible normal-only train/val split in fusion_pairs/prepare.json")
    data = Path(bm["data_root"]).resolve()
    if not (data / "train/frames").is_dir() or not (data / "test/test_frame_mask").is_dir():
        raise FileNotFoundError(f"Baseline dataset root not found: {data}")
    return dict(root=root, base=base, joint=joint, cache=cache, prep=prep,
                data=data, bm=bm, bs=bs, js=js, cal=cal, split=split)


def source_signature(p: dict, track: str) -> dict:
    sign = {
        "version": VERSION, "track": track, "experiment_root": str(p["root"]),
        "baseline_student": p["bm"]["student_sha256"],
        "prepared_split_sha256": sha256(p["prep"]),
        "test_identity": p["bs"]["test_identity"],
        "tag": "test",
    }
    if track == "baseline":
        sign["baseline_teacher"] = p["bm"]["teacher_sha256"]
    else:
        sign.update(joint_checkpoint=sha256(p["joint"] / "last.pt"),
                    calibration=sha256(p["joint"] / "calibration/normal.json"),
                    cache_source=sha256(p["cache"] / "source.json"))
    return sign


def normal_files(args, p: dict, track: str) -> list[Path]:
    folders = sorted(d for d in (p["data"] / "train/frames").iterdir() if d.is_dir())
    if not folders:
        raise RuntimeError("No normal training video folders")
    if track == "joint_fixed":
        root = p["cache"] / "normal_scores"
        names = {d.name for d in folders}
        files = sorted(root.glob("*.npz"))
        if {f.stem for f in files} != names:
            raise RuntimeError(f"Joint normal score cache incomplete: expected {len(names)} videos; "
                               f"found {len(files)} in {root}. Finish score_cache stage first.")
        recorded = p["cal"].get("normal_training_videos_used_for_scale", [])
        if set(recorded) != names:
            raise RuntimeError("Cached training video set differs from the original normal calibration")
        return files

    cache = track_dir(args, track) / "normal_spatial_scores"
    metadata = cache / "source.json"
    expected = source_signature(p, track)
    if metadata.is_file():
        if read_json(metadata) != expected:
            raise RuntimeError("Baseline normal cache comes from different weights/split")
    else:
        if cache.is_dir() and any(cache.iterdir()):
            raise RuntimeError("Partial/foreign cache directory without source.json: " + str(cache))
        cache.mkdir(parents=True, exist_ok=True)
        write_json(metadata, expected)
    missing = [d for d in folders if not (cache / (d.name + ".npz")).is_file()]
    if missing:
        print(f"[BASELINE] Creating normal spatial scores for {len(missing)} missing videos; "
              "NO model training", flush=True)
        ctx, meta, ckpt, teacher, student, mean, std = load_baseline(p["base"], args.device, args.workers)
        del ckpt
        gc.collect()
        scorer = StreamingScorer(SimpleNamespace(**ctx.namespace), teacher, student,
                                 None, {"history": 1, "stride": 1, "shift": 1}, 0.1)
        try:
            for i, folder in enumerate(folders, 1):
                dst = cache / (folder.name + ".npz")
                if dst.is_file():
                    continue
                with torch.inference_mode():
                    result = score_video(ctx, scorer, folder, mean, std)
                spatial = np.asarray(result["spatial"], dtype=np.float64).reshape(-1)
                if not len(spatial) or not np.isfinite(spatial).all():
                    raise RuntimeError("Invalid Baseline normal score video: " + folder.name)
                write_npz(dst, spatial=spatial, valid=np.ones(len(spatial), dtype=bool))
                del result, spatial
                print(f"[BASELINE CACHE] {i}/{len(folders)} {folder.name}", flush=True)
        finally:
            scorer.close()
            del scorer, ctx, teacher, student
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    files = [cache / (folder.name + ".npz") for folder in folders]
    return files


def load_normal_tracks(args, p: dict, track: str, files: list[Path]) -> list[dict]:
    out = []
    for path in files:
        if track == "baseline":
            raw = fu.load_npz(path, ("spatial", "valid"))
            x = raw["spatial"].astype(np.float64)
            valid = np.ones(len(x), dtype=bool)
        else:
            raw = fu.load_npz(path, ("spatial", "patch", "global", "valid"))
            valid = raw["valid"].astype(bool)
            z = fu.scaled_scores(raw, p["cal"])
            bp, bg = (float(p["cal"]["weights"][k]) for k in ("patch", "global"))
            x = fu.fixed_fusion(np.column_stack((z["spatial"], z["patch"], z["global"])),
                                bp, bg, valid)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError(f"Invalid normal score sequence: {path}")
        out.append({"video": path.stem, "scores": x, "valid": valid})
    return out


def sigma_config(args, sign: dict, files: list[Path]) -> dict:
    keys = ("mode", "min_sigma", "max_sigma", "init_sigma", "noise_std",
            "event_min", "event_max", "event_amp_min", "event_amp_max",
            "max_spikes", "max_spike_width", "spike_amp_min", "spike_amp_max",
            "rank_weight", "rank_temp", "margin", "hard_neg_k",
            "spike_weight", "retain_weight", "retain_fraction",
            "denoise_weight", "sigma_prior", "window", "stride",
            "max_windows", "max_val_windows", "epochs", "patience", "batch_size",
            "lr", "seed")
    return {"version": VERSION, "source": sign,
            "normal_score_files": {f.name: sha256(f) for f in files},
            "parameters": {k: getattr(args, k) for k in keys}}


def windows_for_train(args, tracks: list[dict], split: dict):
    tr_run = gr.max_valid_run_length(tracks, split, "train")
    va_run = gr.max_valid_run_length(tracks, split, "val")
    win = min(args.window, tr_run, va_run)
    if win < 16:
        raise RuntimeError(f"Normal-only train/validation windows too short: {tr_run=} {va_run=}")
    tr = gr.collect_windows(tracks, split, "train", win, args.stride, args.max_windows, args.seed + 11)
    va = gr.collect_windows(tracks, split, "val", win, args.stride,
                            args.max_val_windows, args.seed + 23)
    flat = tr.reshape(-1)
    center = float(np.median(flat))
    q25, q75 = np.quantile(flat, [0.25, 0.75])
    scale = max(float((q75 - q25) / 1.349), 0.1 * float(np.std(flat)), 1e-4)
    tr = np.clip((tr - center) / scale, -10., 10.)
    va = np.clip((va - center) / scale, -10., 10.)
    return torch.from_numpy(tr), torch.from_numpy(va), {
        "train_windows": len(tr), "val_windows": len(va), "window": win,
        "train_max_run": tr_run, "val_max_run": va_run,
        "score_center": center, "score_scale": scale,
    }


def train_sigma(args, p: dict, track: str, sign: dict):
    out = track_dir(args, track)
    out.mkdir(parents=True, exist_ok=True)
    paths = normal_files(args, p, track)
    conf = sigma_config(args, sign, paths)
    report_path, sigma_path = out / "train_report.json", out / "sigma.json"
    if report_path.is_file() and sigma_path.is_file():
        if not args.resume:
            raise FileExistsError("Existing Gaussian training output: " + str(out))
        if read_json(report_path)["config"] != conf:
            raise ValueError("Gaussian training config/source changed: " + str(out))
        if read_json(sigma_path).get("training_config_sha256") != gr.hash_config(conf):
            raise ValueError("Gaussian sigma digest mismatch: " + str(out))
        print(f"[REUSE] {track}: sigma={read_json(sigma_path)['sigma']:.5f}", flush=True)
        return
    if report_path.exists() or sigma_path.exists():
        raise RuntimeError("Incomplete Gaussian training artifacts; backup/remove only affected track: " + str(out))

    tracks = load_normal_tracks(args, p, track, paths)
    train, val, stats = windows_for_train(args, tracks, p["split"])
    torch.manual_seed(args.seed)
    g = gr.LearnableGaussian(args.min_sigma, args.max_sigma, args.init_sigma, args.mode)
    optimizer = torch.optim.Adam([g.theta], lr=args.lr)
    rng = np.random.default_rng(args.seed)
    with torch.no_grad():
        val_loss, _ = gr.loss_terms(g, val, seed=args.seed + 9947, args=args)
        best_loss = float(val_loss)
    best_sigma, best_epoch, stale = float(args.init_sigma), 0, 0
    history = []
    print(f"[TRAIN] {track}: train_windows={len(train)} val_windows={len(val)} "
          f"length={stats['window']} (same RankV2 objective)", flush=True)
    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(len(train))
        total = 0.0
        for step, idx in enumerate(np.array_split(perm, max(1, math.ceil(len(perm) / args.batch_size)))):
            loss, _ = gr.loss_terms(g, train[idx],
                                    seed=args.seed + epoch * 100003 + step * 101, args=args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        with torch.no_grad():
            now_val, terms = gr.loss_terms(g, val, seed=args.seed + 9947, args=args)
            now = float(now_val)
            sigma = float(g.sigma())
        history.append({"epoch": epoch, "train_loss": total / len(train),
                        "val_loss": now, "sigma": sigma, **terms})
        if now < best_loss - 1e-8:
            best_loss, best_sigma, best_epoch, stale = now, sigma, epoch, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale == 0:
            print(f"  [EPOCH {epoch:03d}] sigma={sigma:.5f} val={now:.6f} best={best_loss:.6f}", flush=True)
        if stale >= args.patience:
            break
    write_json(sigma_path, {"version": VERSION, "variant": track, "mode": args.mode,
                            "sigma": best_sigma, "radius": g.radius,
                            "best_epoch": best_epoch,
                            "training_config_sha256": gr.hash_config(conf),
                            "normal_only": True})
    write_json(report_path, {"config": conf, "best_val_loss": best_loss,
                             "best_epoch": best_epoch, "initial_val_loss": float(val_loss),
                             "training_data": stats, "history": history})
    print(f"[TRAINED] {track}: sigma={best_sigma:.6f}, epoch={best_epoch}", flush=True)


def evaluate(args, p: dict, track: str, sign: dict):
    out = track_dir(args, track)
    sigma_path, report_path = out / "sigma.json", out / "train_report.json"
    if not sigma_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(f"No trained sigma for {track}: run first")
    files = normal_files(args, p, track)
    conf = sigma_config(args, sign, files)
    if read_json(report_path)["config"] != conf:
        raise ValueError(f"Training source/flags differ from evaluation: {track}")
    sigma_doc = read_json(sigma_path)
    if sigma_doc.get("training_config_sha256") != gr.hash_config(conf):
        raise ValueError(f"Sigma provenance mismatch for {track}")
    sigma, radius = float(sigma_doc["sigma"]), int(sigma_doc["radius"])
    dest = out / "evaluation"
    marker = dest / "summary.json"
    if marker.is_file():
        if not args.resume:
            raise FileExistsError("Evaluation complete, pass --resume: " + str(marker))
        if read_json(marker).get("training_config_sha256") == gr.hash_config(conf):
            print(f"[REUSE] {track}: AUC={read_json(marker)['smoothed_auc']:.6f}", flush=True)
            return
        raise RuntimeError("Evaluation provenance changed: " + str(marker))
    if track == "baseline":
        original = p["base"] / "evaluation" / args.tag
        records = sorted(original.glob("*.npy"))
        if not records:
            raise RuntimeError("Missing original Baseline per-video .npy scores")
        raw = {f.stem: np.asarray(np.load(f, allow_pickle=False), dtype=np.float64).reshape(-1)
               for f in records}
        labels, raw_all, test_id = test_identity(p["data"], raw)
        if test_id != p["bs"]["test_identity"]:
            raise RuntimeError("Baseline test labels/order changed")
        orig_auc = float(roc_auc_score(labels, raw_all))
        if abs(orig_auc - float(p["bs"]["pooled_auc"])) > 1e-8:
            raise RuntimeError("Original Baseline pooled AUC mismatch")
        video_inputs = []
        for f in records:
            x = raw[f.stem]
            y = np.load(p["data"] / "test/test_frame_mask" / f"{f.stem}.npy",
                        allow_pickle=True).reshape(-1)[-len(x):].astype(np.int64)
            video_inputs.append((f.stem, y, x, np.ones(len(x), dtype=bool)))
    else:
        original = p["joint"] / "evaluation" / args.tag
        records = sorted(original.glob("*.npz"))
        if not records:
            raise RuntimeError("Missing original Joint per-video .npz scores")
        video_inputs = []
        for f in records:
            raw = fu.load_npz(f, ("spatial", "patch", "global", "valid", "labels", "final"))
            z = fu.scaled_scores(raw, p["cal"])
            valid = raw["valid"].astype(bool)
            bp, bg = (float(p["cal"]["weights"][k]) for k in ("patch", "global"))
            fixed = fu.fixed_fusion(np.column_stack((z["spatial"], z["patch"], z["global"])),
                                    bp, bg, valid)
            if float(np.max(np.abs(fixed - raw["final"]))) > 1e-5:
                raise RuntimeError(f"Fixed joint fusion differs from saved joint evaluation: {f}")
            video_inputs.append((f.stem, raw["labels"].astype(np.int64), fixed, valid))
        labels = np.concatenate([v[1] for v in video_inputs])
        raw_all = np.concatenate([v[2] for v in video_inputs])
        orig_auc = float(roc_auc_score(labels, raw_all))
        if abs(orig_auc - float(p["js"]["final_auc"])) > 2e-7:
            raise RuntimeError("Original Joint pooled AUC mismatch")
        check_score = {v[0]: np.asarray(np.load(p["base"] / "evaluation" / args.tag / (v[0] + ".npy")),
                        dtype=np.float64).reshape(-1) for v in video_inputs}
        base_labels, _, test_id = test_identity(p["data"], check_score)
        if test_id != p["bs"]["test_identity"] or not np.array_equal(base_labels, labels):
            raise RuntimeError("Joint frames/labels differ from Baseline")

    result_labels, result_values, rows = [], [], []
    for name, y, raw, valid in video_inputs:
        smooth = gr.gaussian_by_video(raw, valid, sigma, args.mode,
                                      radius, args.smooth_invalid)
        if not np.isfinite(smooth).all():
            raise RuntimeError(f"Gaussian returned nonfinite score for video {name}")
        out_file = dest / "scores" / (name + ".npz")
        write_npz(out_file, labels=y, valid=valid, original=raw, smoothed=smooth)
        single_auc, _ = gr.gs.auc_eer(y, smooth)
        rows.append({"video": name, "frames": len(y), "smoothed_auc": single_auc})
        result_labels.append(y)
        result_values.append(smooth)
    y = np.concatenate(result_labels)
    x = np.concatenate(result_values)
    auc = float(roc_auc_score(y, x))
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "per_video.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"version": VERSION, "track": track,
              "baseline_or_joint_auc": orig_auc, "smoothed_auc": auc,
              "delta_auc_pp": 100 * (auc - orig_auc),
              "sigma": sigma, "frames": len(y), "videos": len(rows),
              "mode": args.mode,
              "training_config_sha256": gr.hash_config(conf),
              "test_identity": p["bs"]["test_identity"],
              "note": "Sigma fitted on held-out NORMAL TRAIN data with synthetic rank objective; "
                      "TEST labels used for evaluation only; no HardSmooth in either ablation"}
    write_json(marker, report)
    print(f"[RESULT] {track}: original={orig_auc:.6f} "
          f"Gaussian={auc:.6f} delta={100 * (auc-orig_auc):+.4f} pp sigma={sigma:.4f}", flush=True)


def main():
    parser = gr.parser()
    parser.add_argument("--experiment-root", type=Path, default=None,
                        help="Completed Bike Stagewise run containing models/bike and caches")
    parser.add_argument("--variant", choices=("baseline", "joint_fixed", "both"), default="both")
    parser.add_argument("--device", default="cuda:0", help="Only needed to score Baseline normal TRAIN frames")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate Bike checkpoints and caches without running inference or training")
    parser.set_defaults(output_root=None)
    args = parser.parse_args()
    if args.command == "selftest":
        gr.selftest()
        return
    if args.scenes != "bike" or args.models != "joint":
        parser.error("This ablation is for --scenes bike --models joint only")
    if args.workers < 0:
        parser.error("--workers must be >= 0")
    root = detect_root(args.experiment_root)
    args.output_root = (args.output_root or root / "ablations" / "bike_gaussian_no_hardsmooth").resolve()
    args.experiment_root = root
    if args.output_root == root or args.output_root in (root / "models", root / "score_cache"):
        parser.error("Never use original experiment source root as output-root")
    args.tag = "test" if args.tag == "test" else args.tag
    p = paths_for(root, args.tag, args.calibration)
    if args.tag != "test" or args.calibration != "normal":
        parser.error("Please keep --tag test --calibration normal to compare against the existing Bike run")
    chosen = TRACKS if args.variant == "both" else (args.variant,)
    print(f"[SOURCE] {root}", flush=True)
    print(f"[OUTPUT] {args.output_root}", flush=True)
    print(f"[BASELINE] {p['bs']['pooled_auc']:.6f}", flush=True)
    print(f"[JOINT FIXED FUSION] {p['js']['final_auc']:.6f}", flush=True)
    if args.dry_run:
        for track in chosen:
            if track == "baseline":
                folder = track_dir(args, track) / "normal_spatial_scores"
            else:
                folder = p["cache"] / "normal_scores"
            n = len(list(folder.glob("*.npz"))) if folder.is_dir() else 0
            print(f"[CHECK] {track}: existing normal score cache files={n} in {folder}")
        print("[DRY RUN] No model inference, optimization, or output writes.")
        return
    for track in chosen:
        print(f"\n==== {track} + Gaussian RankV2 ({args.mode}) ====", flush=True)
        sign = source_signature(p, track)
        if args.command in ("train", "run"):
            train_sigma(args, p, track, sign)
        if args.command in ("evaluate", "run"):
            evaluate(args, p, track, sign)
    if args.command in ("run", "evaluate") and len(chosen) == 2:
        entries = []
        for track, name in (("baseline", "MAD-ViT + Gaussian RankV2"),
                            ("joint_fixed", "MAD-ViT + ST-RWKV + Gaussian RankV2")):
            sm = read_json(track_dir(args, track) / "evaluation/summary.json")
            entries.append({"method": name, "bike_auc": sm["smoothed_auc"],
                            "without_gaussian_auc": sm["baseline_or_joint_auc"],
                            "sigma": sm["sigma"], "mode": args.mode})
        table = args.output_root / "comparison_bike.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        with table.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(entries[0]))
            w.writeheader()
            w.writerows(entries)
        print("[COMPARISON] " + str(table), flush=True)
    print("\n[ALL DONE] Bike ablations use the same normal-only RankV2 objective; "
          "no Baseline/Joint/HardSmooth retraining.", flush=True)


if __name__ == "__main__":
    main()
