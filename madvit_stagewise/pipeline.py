"""Run the preserved stagewise algorithms, one complete scene at a time.

This module contains orchestration only. It neither implements nor distributes
the official MAD-ViT model. Subprocesses isolate model/GPU lifetimes and import
all add-on dependencies from this package, not from old project-root scripts.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback

FORMAT = "madvit-stagewise-pipeline-v1"
SCENES = {
    "bike": "Bike Roundabout", "crossroads": "Crossroads", "highway": "Highway",
    "railway": "Railway Inspection", "vehicle_roundabout": "Vehicle Roundabout",
    "solar_panel": "Solar Panel Inspection", "farmland": "Farmland Inspection",
    #"ped2":"UCSDped2_madvit",
    "ped2":"UCSDped2",
    "avenue":"avenue",
    "uit":"UIT-ADrone",
}

#
DEFAULT_SCENES = tuple(
    scene for scene in SCENES
    if scene not in ("ped2", "avenue","uit")
)

# Only runtime selections (device, workers, scenes) may vary on resume.
CONFIG_KEYS = (
    "repo_root", "data_root", "teacher_weights", "reuse_model_root", "seed",
    "baseline_epochs", "baseline_batch_size", "baseline_lr", "baseline_weight_decay",
    "joint_epochs", "joint_batch_size", "micro_batch", "freeze_epochs", "history",
    "stride", "shift", "sample_step", "hidden_dim", "depth", "window", "mask_ratio",
    "temporal_lr", "backbone_lr", "temporal_weight", "global_loss_weight",
    "joint_weight_decay", "augment", "amp", "topk_fraction", "patch_weight", "global_weight",
    "tag", "calibration", "valid_video", "valid_map", "train_pairs", "val_pairs",
    "extra_valid", "changed_frames", "split_gap", "gate_epochs", "gate_patience",
    "gate_hidden", "gate_batch_size", "gate_lr", "hard_strength", "smooth_strength",
    "mode", "gaussian_epochs", "gaussian_patience", "gaussian_window",
    "gaussian_max_windows", "gaussian_max_val_windows", "gaussian_lr",
    "sigma_min", "sigma_max", "init_sigma",
)
PATH_KEYS = {"repo_root", "data_root", "teacher_weights", "reuse_model_root", "valid_map"}


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(temp, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes(repo):
    files = sorted((Path(repo) / "code").rglob("*.py"))
    if not files:
        raise FileNotFoundError(f"Official Python sources missing: {repo}/code")
    return {p.relative_to(repo).as_posix(): sha256(p) for p in files}


def selections(value):
    values = (
        list(DEFAULT_SCENES)
        if value == "all"
        else [s.strip() for s in value.split(",") if s.strip()]
    )

    if (
        not values
        or len(values) != len(set(values))
        or any(s not in SCENES for s in values)
    ):
        raise ValueError(
            "--scenes must be all or a comma-separated subset of "
            + ",".join(SCENES)
        )

    return values


def configuration(a):
    return {k: str(getattr(a, k)) if isinstance(getattr(a, k), Path) else getattr(a, k)
            for k in CONFIG_KEYS}


def resolve_path(path, repo):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (repo / p).resolve()


def parser():
    p = argparse.ArgumentParser(
        description="Official MAD-ViT -> Joint ST-RWKV -> HardSmooth -> Learnable Gaussian RankV2")
    p.add_argument("command", choices=("run", "evaluate", "summary", "doctor", "selftest"))
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--data-root", type=Path, default=Path("dataset_madvit/Drone-Anomaly"))
    p.add_argument("--teacher-weights", type=Path, default=Path("weights/pytorch_model.bin"))
    p.add_argument("--output-root", type=Path, default=Path("runs/madvit_stagewise"))
    p.add_argument("--reuse-model-root", type=Path,
                   help="Reuse COMPLETE legacy <root>/<scene>/{baseline,tsd_joint}; no backbone training")
    p.add_argument("--scenes", default="all")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 8)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42,
                   help="Joint/gate/Gaussian seed; official baseline keeps its source-defined seed")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print validated commands without writing/training")
    p.add_argument("--tag", default="test")
    p.add_argument("--calibration", default="normal")
    p.add_argument("--valid-video", help="Override official baseline validation video for selected scenes")
    p.add_argument("--valid-map", type=Path, help="JSON: scene slug or folder name -> validation video")
    p.add_argument("--baseline-epochs", type=int, default=15)
    p.add_argument("--baseline-batch-size", type=int, default=64)
    p.add_argument("--baseline-lr", type=float, default=5e-4)
    p.add_argument("--baseline-weight-decay", type=float, default=0.05)
    p.add_argument("--joint-epochs", type=int, default=20)
    p.add_argument("--joint-batch-size", type=int, default=2)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--freeze-epochs", type=int, default=3)
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--shift", type=int, default=1)
    p.add_argument("--sample-step", type=int, default=4)
    p.add_argument("--hidden-dim", type=int, default=96)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--window", type=int, default=2)
    p.add_argument("--mask-ratio", type=float, default=0.3)
    p.add_argument("--temporal-lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--temporal-weight", type=float, default=0.1)
    p.add_argument("--global-loss-weight", type=float, default=1.0)
    p.add_argument("--joint-weight-decay", type=float, default=0.01)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--topk-fraction", type=float, default=0.1)
    p.add_argument("--patch-weight", type=float, default=0.1)
    p.add_argument("--global-weight", type=float, default=0.1)
    p.add_argument("--train-pairs", type=int, default=160)
    p.add_argument("--val-pairs", type=int, default=48)
    p.add_argument("--extra-valid", type=int, default=4)
    p.add_argument("--changed-frames", type=int, default=3)
    p.add_argument("--split-gap", type=int, default=20)
    p.add_argument("--gate-epochs", type=int, default=80)
    p.add_argument("--gate-patience", type=int, default=12)
    p.add_argument("--gate-hidden", type=int, default=32)
    p.add_argument("--gate-batch-size", type=int, default=64)
    p.add_argument("--gate-lr", type=float, default=0.002)
    p.add_argument("--hard-strength", type=float, default=1.0)
    p.add_argument("--smooth-strength", type=float, default=0.5)
    p.add_argument("--mode", choices=("centered", "causal"), default="centered")
    p.add_argument("--gaussian-epochs", type=int, default=80)
    p.add_argument("--gaussian-patience", type=int, default=15)
    p.add_argument("--gaussian-window", type=int, default=128)
    p.add_argument("--gaussian-max-windows", type=int, default=320)
    p.add_argument("--gaussian-max-val-windows", type=int, default=120)
    p.add_argument("--gaussian-lr", type=float, default=0.04)
    p.add_argument("--sigma-min", type=float, default=0.5)
    p.add_argument("--sigma-max", type=float, default=12.0)
    p.add_argument("--init-sigma", type=float, default=4.0)
    return p


class Runner:
    def __init__(self, args):
        self.a = args
        args.repo_root = args.repo_root.resolve()
        args.output_root = resolve_path(args.output_root, args.repo_root)
        self.output = args.output_root
        self.manifest_path = self.output / "pipeline_manifest.json"
        # Evaluation restores fit settings, never silently uses parser defaults.
        if args.command in ("evaluate", "summary"):
            if not self.manifest_path.is_file():
                raise FileNotFoundError(f"Pipeline manifest not found: {self.manifest_path}. First run this package's run command.")
            manifest = read_json(self.manifest_path)
            if manifest.get("format") != FORMAT:
                raise ValueError("Unsupported pipeline manifest")
            for key, value in manifest["configuration"].items():
                setattr(args, key, Path(value) if key in PATH_KEYS and value is not None else value)
        for key in PATH_KEYS - {"repo_root"}:
            value = getattr(args, key)
            if value is not None:
                setattr(args, key, resolve_path(value, args.repo_root))
        self.repo = args.repo_root
        self.scenes = selections(args.scenes)
        self.models = args.reuse_model_root or self.output / "models"
        self.cache = self.output / "score_cache"
        self.pairs = self.output / "fusion_pairs"
        self.gates = self.output / "hardsmooth"
        self.gaussian = self.output / "gaussian_rankv2"
        self.scene = "setup"
        self.stage = "setup"
        self.log_path = None
        self.state = None
        self.state_path = None
        self.expected_source = None
        self.package_parent = Path(__file__).resolve().parents[1]
        self.env = os.environ.copy()
        self.env["PYTHONPATH"] = str(self.package_parent) + os.pathsep + self.env.get("PYTHONPATH", "")
        self.env["PYTHONUNBUFFERED"] = "1"
        self.env["OMP_NUM_THREADS"] = str(args.cpu_threads)
        self.env["MKL_NUM_THREADS"] = str(args.cpu_threads)
        self.env["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)
        self.env.setdefault("MPLBACKEND", "Agg")

    def say(self, message):
        print(message, flush=True)
        if self.log_path is not None and not self.a.dry_run:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(message + "\n")

    def command(self, label, module, *args):
        self.stage = label
        command = [sys.executable, "-u", "-m", "madvit_stagewise." + module, *map(str, args)]
        self.say(f"[STEP] {self.scene}: {label}")
        self.say("[CMD] " + shlex.join(command))
        if self.a.dry_run:
            return
        started = time.time()
        if self.state is not None:
            self.state["current_stage"] = label
            self.state["stages"][label] = {"status": "running", "started_unix": started}
            write_json(self.state_path, self.state)
        proc = subprocess.Popen(command, cwd=self.repo, env=self.env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self.say(line.rstrip("\r\n"))
            code = proc.wait()
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
        if code:
            if self.state is not None:
                self.state["stages"][label].update(status="failed", exit_code=code)
                write_json(self.state_path, self.state)
            raise RuntimeError(f"{self.scene}/{label} failed (exit {code}); see {self.log_path}")
        if self.state is not None:
            self.state["stages"][label].update(status="complete", seconds=round(time.time()-started, 3))
            write_json(self.state_path, self.state)

    def archive_partial(self, path, label):
        path = Path(path)
        if not path.exists() or not any(path.iterdir()):
            return
        if not self.a.resume:
            raise FileExistsError(f"Incomplete {label}: {path}; use --resume to archive and restart this stage")
        # Never move the user's reused model tree or anything outside this new run.
        if self.output not in path.parents:
            raise RuntimeError(f"Incomplete reused artifact {path}; repair it separately or use a new training run")
        destination = self.output / "interrupted_stages" / self.scene / (label + "_" + str(time.time_ns()))
        self.say(f"[RESTART STAGE] {label}: preserving incomplete files at {destination}")
        if not self.a.dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destination))

    def check_args(self):
        a = self.a
        positive = ("cpu_threads", "baseline_epochs", "baseline_batch_size", "joint_epochs",
                    "joint_batch_size", "micro_batch", "history", "stride", "shift", "sample_step",
                    "hidden_dim", "depth", "window", "train_pairs", "val_pairs", "gate_epochs",
                    "gate_patience", "gate_hidden", "gate_batch_size", "gaussian_epochs",
                    "gaussian_patience", "gaussian_max_windows", "gaussian_max_val_windows")
        if any(getattr(a, k) < 1 for k in positive) or a.workers < 0 or a.freeze_epochs < 0:
            raise ValueError("Invalid positive count, worker count, or freeze epoch setting")
        if not 0 < a.topk_fraction <= 1 or not 0 <= a.mask_ratio < 1:
            raise ValueError("Invalid topk fraction or mask ratio")
        if not 0 < a.sigma_min < a.init_sigma < a.sigma_max or a.gaussian_window < 16:
            raise ValueError("Require 0 < sigma_min < init_sigma < sigma_max and Gaussian window >=16")
        if a.patch_weight <= 0 or a.global_weight <= 0:
            raise ValueError("HardSmooth four-expert fusion requires positive base temporal weights")
        for key in ("tag", "calibration"):
            value = getattr(a, key)
            if not value or not value.replace("_", "").replace("-", "").isalnum():
                raise ValueError(f"Invalid {key}")
        protected = (self.repo / "code", self.repo / "weights", self.repo / "experiments", self.repo / ".git",
                     self.package_parent / "madvit_stagewise", self.package_parent / "tests_stagewise", a.data_root)
        if self.output == self.repo or any(self.output == p or p in self.output.parents or self.output in p.parents for p in protected):
            raise ValueError("Output must be separate from official code, weights, experiments, and dataset")
        if a.reuse_model_root and (a.reuse_model_root == self.output or self.output in a.reuse_model_root.parents or a.reuse_model_root in self.output.parents):
            raise ValueError("--reuse-model-root and --output-root must be separate directory trees")

    def prepare(self):
        a = self.a
        self.check_args()
        for name in ("train_val_VIT_Distillation.py", "data_utils_norm.py"):
            path = self.repo / "code" / name
            if not path.is_file():
                raise FileNotFoundError(f"Official MAD-ViT file missing: {path}")
        if not a.teacher_weights.is_file():
            raise FileNotFoundError(f"Local pretrained Teacher weights missing: {a.teacher_weights}")
        self.expected_source = source_hashes(self.repo)
        overrides = read_json(a.valid_map) if a.valid_map else {}
        if not isinstance(overrides, dict):
            raise ValueError("--valid-map must contain a JSON object")
        chosen = {}
        for scene in self.scenes:
            root = a.data_root / SCENES[scene]
            for rel in ("train/frames", "test/frames", "test/test_frame_mask"):
                if not (root / rel).is_dir():
                    raise FileNotFoundError(f"Missing dataset folder: {root / rel}")
            train_videos = [p for p in (root / "train/frames").iterdir() if p.is_dir()]
            tests = sorted(p.name for p in (root / "test/frames").iterdir() if p.is_dir())
            if not train_videos or not tests:
                raise ValueError(f"No train/test video folders in {root}")
            for name in tests:
                if not (root / "test/test_frame_mask" / (name + ".npy")).is_file():
                    raise FileNotFoundError(f"Missing test mask: {scene}/{name}.npy")
            valid = a.valid_video or overrides.get(scene, overrides.get(SCENES[scene]))
            if valid is None:
                valid = "b_s1_te_01" if "b_s1_te_01" in tests else tests[0]
            if valid not in tests:
                raise ValueError(f"Validation video {valid!r} missing in {scene}")
            chosen[scene] = valid
            self.say(f"[DATA OK] {scene}: normal_videos={len(train_videos)} test_videos={len(tests)} official_valid={valid}")
        current = {"format": FORMAT, "configuration": configuration(a),
                   "official_source_hashes": self.expected_source,
                   "teacher_weights_sha256": sha256(a.teacher_weights), "valid_videos": chosen,
                   "protocol": "Official baseline, Joint ST-RWKV, normal calibration, HardSmooth, RankV2; separate scene models"}
        if self.manifest_path.exists():
            previous = read_json(self.manifest_path)
            for key in ("format", "configuration", "official_source_hashes", "teacher_weights_sha256"):
                if previous.get(key) != current[key]:
                    if key == "configuration":
                        old = previous.get(key, {})
                        changed = [k for k in CONFIG_KEYS if old.get(k) != current[key].get(k)]
                        raise ValueError(f"Run configuration changed: {changed}. Use original settings with --resume, or a new output-root.")
                    raise ValueError(f"Existing pipeline {key} mismatch")
            for scene, name in chosen.items():
                if scene in previous["valid_videos"] and previous["valid_videos"][scene] != name:
                    raise ValueError(f"Validation video changed for {scene}")
            if a.command == "run" and not a.resume and not a.dry_run:
                raise FileExistsError(f"Existing run {self.output}; add --resume or choose another output-root")
            current["valid_videos"] = {**previous["valid_videos"], **chosen}
        elif self.output.exists() and any(self.output.iterdir()) and a.command == "run":
            raise FileExistsError(f"Nonempty output has no matching pipeline manifest: {self.output}")
        self.manifest = current
        if not a.dry_run and a.command != "doctor":
            self.output.mkdir(parents=True, exist_ok=True)
            write_json(self.manifest_path, current)
        return chosen

    def begin_scene(self, scene):
        self.scene = scene
        self.log_path = self.output / "logs" / (scene + ".log")
        self.state_path = self.output / "state" / (scene + ".json")
        self.state = read_json(self.state_path) if self.state_path.exists() else {"scene": scene, "stages": {}}
        self.say(f"[SCENE] {scene} ({SCENES[scene]})")

    def check_baseline(self, base, scene):
        required = [base / "baseline_meta.json", base / "teacher_full.pt", base / "checkpoints/best_t.pth"]
        if not all(p.is_file() for p in required):
            return False
        meta = read_json(required[0])
        expected = {"type": "official_main", "complete": True, "repo_root": str(self.repo),
                    "data_root": str(self.a.data_root / SCENES[scene]), "epochs": self.a.baseline_epochs,
                    "batch_size": self.a.baseline_batch_size, "lr": self.a.baseline_lr,
                    "weight_decay": self.a.baseline_weight_decay,
                    "source_hashes": self.expected_source,
                    "valid_video": self.manifest["valid_videos"][scene]}
        changed = [k for k, v in expected.items() if meta.get(k) != v]
        if changed:
            raise ValueError(f"{scene}: baseline metadata differs in {changed}; do not mix experiments")
        if sha256(required[1]) != meta["teacher_sha256"] or sha256(required[2]) != meta["student_sha256"]:
            raise ValueError(f"{scene}: baseline checkpoint hash mismatch")
        return True

    def joint_settings(self):
        a = self.a
        return dict(epochs=a.joint_epochs, batch_size=a.joint_batch_size, micro_batch=a.micro_batch,
                    history=a.history, stride=a.stride, shift=a.shift, sample_step=a.sample_step,
                    hidden_dim=a.hidden_dim, depth=a.depth, window=a.window, branches="both",
                    mask_ratio=a.mask_ratio, backbone="joint", freeze_epochs=a.freeze_epochs,
                    temporal_weight=a.temporal_weight, global_loss_weight=a.global_loss_weight,
                    lr=a.temporal_lr, backbone_lr=a.backbone_lr, weight_decay=a.joint_weight_decay,
                    augment=a.augment, amp=a.amp, seed=a.seed, accumulation=1, clip_grad=5.0)

    def check_joint(self, joint, base):
        checkpoint = joint / "last.pt"
        if not checkpoint.is_file():
            return False
        import torch
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        meta = read_json(base / "baseline_meta.json")
        if ckpt.get("type") != "madvit-faithful-temporal-v2" or ckpt.get("model") != "temporal":
            raise ValueError("Expected legacy-compatible stagewise Joint checkpoint, not an end-to-end checkpoint")
        if Path(ckpt["baseline_out"]).resolve() != base.resolve() or ckpt["baseline_sha256"] != meta["student_sha256"]:
            raise ValueError("Joint checkpoint uses a different baseline")
        if ckpt["source_hashes"] != self.expected_source or ckpt["settings"] != self.joint_settings():
            changed = [k for k, v in self.joint_settings().items() if ckpt.get("settings", {}).get(k) != v]
            raise ValueError(f"Joint source/settings changed: {changed}; use matching settings")
        complete = ckpt["epoch"] + 1 == self.a.joint_epochs
        if ckpt["epoch"] + 1 > self.a.joint_epochs:
            raise ValueError("Joint checkpoint exceeds requested training budget")
        return complete

    def fit_backbone(self, scene):
        a = self.a
        base = self.models / scene / "baseline"
        joint = self.models / scene / "tsd_joint"
        if self.check_baseline(base, scene):
            self.say(f"[REUSE] complete official baseline: {base}")
        elif a.reuse_model_root:
            raise FileNotFoundError(f"--reuse-model-root requires a COMPLETE baseline: {base}")
        else:
            self.archive_partial(base, "baseline")
            self.command("baseline_train", "cli", "train", "--model", "original", "--repo-root", self.repo,
                         "--data-root", a.data_root / SCENES[scene], "--out", base,
                         "--teacher-weights", a.teacher_weights, "--valid-video", self.manifest["valid_videos"][scene],
                         "--epochs", a.baseline_epochs, "--batch-size", a.baseline_batch_size,
                         "--lr", a.baseline_lr, "--weight-decay", a.baseline_weight_decay,
                         "--workers", a.workers, "--device", a.device)
        if self.check_joint(joint, base):
            self.say(f"[REUSE] complete Joint checkpoint: {joint / 'last.pt'}")
        elif a.reuse_model_root:
            raise FileNotFoundError(f"--reuse-model-root requires a COMPLETE Joint checkpoint: {joint}")
        else:
            more = []
            if (joint / "last.pt").exists():
                if not a.resume:
                    raise FileExistsError(f"Joint checkpoint exists; use --resume: {joint}")
                more.append("--resume")
            else:
                self.archive_partial(joint, "joint")
            args = ["train", "--model", "tsd_rwkv", "--baseline-out", base, "--out", joint,
                    "--workers", a.workers, "--device", a.device]
            for key, value in self.joint_settings().items():
                flag = "--" + key.replace("_", "-")
                if isinstance(value, bool):
                    if value:
                        args.append(flag)
                else:
                    args.extend((flag, value))
            self.command("joint_train", "cli", *args, *more)
        return base, joint

    def prepare_scores(self, scene, base, joint):
        a = self.a
        baseline_eval = base / "evaluation" / a.tag
        baseline_summary = baseline_eval / "summary.json"
        good = baseline_summary.is_file()
        if good and not a.dry_run:
            info = read_json(baseline_summary)
            meta = read_json(base / "baseline_meta.json")
            if info.get("baseline_sha256") != meta["student_sha256"]:
                raise ValueError("Stale baseline evaluation")
            names = sorted(p.name for p in (a.data_root / SCENES[scene] / "test/frames").iterdir() if p.is_dir())
            good = all((baseline_eval / (name + ".npy")).is_file() for name in names)
        if not good or a.dry_run:
            self.archive_partial(baseline_eval, "baseline_evaluation")
            self.command("baseline_evaluate", "cli", "evaluate", "--model", "original",
                         "--baseline-out", base, "--tag", a.tag, "--workers", a.workers, "--device", a.device)
        else:
            self.say(f"[REUSE] baseline AUC: {read_json(baseline_summary).get('pooled_auc')}")
        cal = joint / "calibration" / (a.calibration + ".json")
        if cal.exists() and not a.dry_run:
            rec = read_json(cal)
            if (rec.get("checkpoint_sha256") != sha256(joint / "last.pt") or
                    rec.get("weights") != {"patch": a.patch_weight, "global": a.global_weight} or
                    rec.get("topk_fraction") != a.topk_fraction):
                raise ValueError("Existing normal calibration does not match current Joint/settings")
            self.say("[REUSE] normal score calibration")
        else:
            self.command("normal_calibrate", "cli", "calibrate", "--out", joint, "--name", a.calibration,
                         "--topk-fraction", a.topk_fraction, "--patch-weight", a.patch_weight,
                         "--global-weight", a.global_weight, "--workers", a.workers, "--device", a.device)
        temporal_eval = joint / "evaluation" / a.tag
        temporal_summary = temporal_eval / "summary.json"
        good = temporal_summary.is_file()
        if good and not a.dry_run:
            rec = read_json(temporal_summary)
            if rec.get("calibration", {}).get("checkpoint_sha256") != sha256(joint / "last.pt"):
                raise ValueError("Stale Joint evaluation checkpoint")
            baseline_record = read_json(baseline_summary)
            if (rec.get("test_identity") != baseline_record.get("test_identity") or
                    rec.get("baseline_sha256") != baseline_record.get("baseline_sha256")):
                raise ValueError("Existing baseline/Joint evaluations use different test frames or weights")
            good = all((temporal_eval / (p.name + ".npz")).is_file()
                       for p in (a.data_root / SCENES[scene] / "test/frames").iterdir() if p.is_dir())
        if not good or a.dry_run:
            self.archive_partial(temporal_eval, "joint_evaluation")
            self.command("joint_evaluate", "cli", "evaluate", "--model", "tsd_rwkv", "--out", joint,
                         "--calibration", a.calibration, "--tag", a.tag, "--workers", a.workers, "--device", a.device)
        else:
            self.say(f"[REUSE] Joint fixed AUC: {read_json(temporal_summary).get('final_auc')}")

    def score_args(self, scene):
        a = self.a
        return ["--input-root", self.models, "--cache-root", self.cache, "--scenes", scene,
                "--models", "joint", "--tag", a.tag, "--calibration", a.calibration,
                "--device", a.device, "--workers", a.workers, "--resume"]

    def gate_args(self, scene):
        a = self.a
        return [*self.score_args(scene), "--prepared-root", self.pairs, "--output-dir", self.gates,
                "--hidden", a.gate_hidden, "--epochs", a.gate_epochs, "--patience", a.gate_patience,
                "--batch-size", a.gate_batch_size, "--lr", a.gate_lr,
                "--hard-strength", a.hard_strength, "--smooth-strength", a.smooth_strength,
                "--seed", a.seed, "--cpu-threads", a.cpu_threads]

    def gaussian_args(self, scene):
        a = self.a
        return ["--input-root", self.models, "--cache-root", self.cache, "--prepared-root", self.pairs,
                "--gate-root", self.gates, "--output-root", self.gaussian, "--scenes", scene,
                "--models", "joint", "--tag", a.tag, "--calibration", a.calibration,
                "--mode", a.mode, "--epochs", a.gaussian_epochs, "--patience", a.gaussian_patience,
                "--window", a.gaussian_window, "--max-windows", a.gaussian_max_windows,
                "--max-val-windows", a.gaussian_max_val_windows, "--lr", a.gaussian_lr,
                "--min-sigma", a.sigma_min, "--max-sigma", a.sigma_max, "--init-sigma", a.init_sigma,
                "--seed", a.seed, "--resume"]

    def fit_postprocessors(self, scene):
        a = self.a
        self.command("score_cache", "score_cache", "prepare", *self.score_args(scene))
        pair = self.pairs / scene / "joint"
        if pair.exists() and not all((pair / p).is_file() for p in ("prepare.json", "pairs/train.npz", "pairs/val.npz", "source.json")):
            self.archive_partial(pair, "fusion_pairs")
        # Fusion preparation has no workers flag: it evaluates short paired clips directly.
        pair_args = ["--input-root", self.models, "--cache-root", self.cache, "--output-dir", self.pairs,
                     "--scenes", scene, "--models", "joint", "--tag", a.tag, "--calibration", a.calibration,
                     "--device", a.device, "--train-pairs", a.train_pairs, "--val-pairs", a.val_pairs,
                     "--extra-valid", a.extra_valid, "--changed-frames", a.changed_frames,
                     "--split-gap", a.split_gap, "--seed", a.seed, "--resume"]
        self.command("fusion_pairs", "fusion", "prepare", *pair_args)
        gate = self.gates / scene / "joint"
        if gate.exists() and not all((gate / p).is_file() for p in ("gate.npz", "normalizer.json", "train_report.json", "source.json")):
            self.archive_partial(gate, "hardsmooth")
        self.command("hardsmooth_train", "hardsmooth", "train", *self.gate_args(scene))
        self.command("hardsmooth_evaluate", "hardsmooth", "evaluate", *self.gate_args(scene))
        gaussian = self.gaussian / scene / "joint" / a.mode
        if gaussian.exists() and not all((gaussian / p).is_file() for p in ("sigma.json", "train_report.json")):
            self.archive_partial(gaussian, "gaussian_rankv2")
        self.command("gaussian_train", "gaussian_rankv2", "train", *self.gaussian_args(scene))
        self.command("gaussian_evaluate", "gaussian_rankv2", "evaluate", *self.gaussian_args(scene))

    def evaluate_scene(self, scene):
        base, joint = self.models / scene / "baseline", self.models / scene / "tsd_joint"
        if not self.check_baseline(base, scene) or not self.check_joint(joint, base):
            raise FileNotFoundError(f"{scene}: complete trained baseline/Joint required")
        for path in (self.gates / scene / "joint/gate.npz", self.gaussian / scene / "joint" / self.a.mode / "sigma.json"):
            if not path.is_file():
                raise FileNotFoundError(f"Trained postprocessor missing: {path}. evaluate never trains missing modules.")
        self.prepare_scores(scene, base, joint)
        self.command("score_cache", "score_cache", "prepare", *self.score_args(scene))
        self.command("hardsmooth_evaluate", "hardsmooth", "evaluate", *self.gate_args(scene))
        self.command("gaussian_evaluate", "gaussian_rankv2", "evaluate", *self.gaussian_args(scene))

    def summaries(self):
        rows, wide = [], []
        for scene, name in SCENES.items():
            base_summary = self.models / scene / "baseline/evaluation" / self.a.tag / "summary.json"
            final_csv = self.gaussian / scene / "joint" / self.a.mode / "evaluation/comparison.csv"
            if not base_summary.is_file() or not final_csv.is_file():
                continue
            baseline = read_json(base_summary)
            joint_summary = self.models / scene / "tsd_joint/evaluation" / self.a.tag / "summary.json"
            joint_record = read_json(joint_summary)
            if (baseline.get("test_identity") != joint_record.get("test_identity") or
                    baseline.get("baseline_sha256") != joint_record.get("baseline_sha256")):
                raise ValueError(f"{scene}: baseline/Joint frame identity or checkpoint mismatch")
            with final_csv.open(encoding="utf-8-sig", newline="") as f:
                final_rows = list(csv.DictReader(f))
            if not final_rows:
                continue
            base_auc = baseline.get("pooled_auc")
            base_eer = self.baseline_eer(scene, base_summary.parent, baseline)
            rows.append({"scene": name, "scene_slug": scene, "method": "baseline", "auc": base_auc,
                         "eer": base_eer, "sigma_frames": None, "mode": self.a.mode,
                         "n_frames": baseline["n_frames"], "delta_auc_vs_baseline_pp": 0.0})
            record = {"scene": name, "scene_slug": scene, "baseline_auc": base_auc, "baseline_eer": base_eer}
            for r in final_rows:
                if int(r["n_frames"]) != int(baseline["n_frames"]):
                    raise ValueError(f"{scene}: baseline/final frame-count mismatch")
                val = None if r["auc"] in ("", "None") else float(r["auc"])
                eer = None if r["eer"] in ("", "None") else float(r["eer"])
                if any(v is not None and (not math.isfinite(v) or not 0 <= v <= 1) for v in (val, eer)):
                    raise ValueError(f"{scene}: invalid metric in {final_csv}")
                rows.append({"scene": name, "scene_slug": scene, "method": r["method"], "auc": val,
                             "eer": eer, "sigma_frames": float(r["sigma_frames"]), "mode": r["mode"],
                             "n_frames": int(r["n_frames"]),
                             "delta_auc_vs_baseline_pp": None if val is None or base_auc is None else 100*(val-base_auc)})
                if r["method"] in ("spatial", "fixed", "four_expert_hardsmooth", "learned_gaussian"):
                    record[r["method"] + "_auc"] = val
                    record[r["method"] + "_eer"] = eer
                if r["method"] == "learned_gaussian":
                    record["learned_sigma"] = float(r["sigma_frames"])
                    record["delta_auc_pp"] = None if val is None or base_auc is None else 100*(val-base_auc)
            wide.append(record)
        if not rows:
            self.say("[SUMMARY] No fully evaluated scenes yet")
            return []
        means = []
        for method in sorted({r["method"] for r in rows}):
            selected = [r for r in rows if r["method"] == method]
            auc = [r["auc"] for r in selected if r["auc"] is not None]
            eer = [r["eer"] for r in selected if r["eer"] is not None]
            means.append({"method": method, "n_scenes": len(selected), "n_defined_auc": len(auc),
                          "macro_scene_auc": sum(auc)/len(auc) if auc else None,
                          "macro_scene_eer": sum(eer)/len(eer) if eer else None})
        if not self.a.dry_run:
            write_csv(self.output / "summary_all.csv", rows)
            write_csv(self.output / "summary_7scenes.csv", wide)
            write_csv(self.output / "mean_metrics.csv", means)
        for r in wide:
            final = r.get("learned_gaussian_auc")
            self.say(f"[RESULT] {r['scene_slug']}: baseline={r['baseline_auc']} full_model={final} delta_pp={r.get('delta_auc_pp')}")
        self.say(f"[SUMMARY] {self.output / 'summary_all.csv'}")
        return rows

    def baseline_eer(self, scene, eval_folder, metadata):
        import numpy as np
        from sklearn.metrics import roc_auc_score, roc_curve
        labels, scores = [], []
        identity = hashlib.sha256()
        root = self.a.data_root / SCENES[scene]
        for video in sorted(p for p in (root / "test/frames").iterdir() if p.is_dir()):
            x = np.load(eval_folder / (video.name + ".npy"), allow_pickle=False).reshape(-1)
            y = np.load(root / "test/test_frame_mask" / (video.name + ".npy"), allow_pickle=True).reshape(-1)
            if len(x) == 0 or len(y) < len(x) or not np.isfinite(x).all():
                raise ValueError(f"Invalid baseline score/label arrays: {video.name}")
            # Preserve official evaluator's existing tail alignment.
            y = y[-len(x):].astype(np.int64)
            if not np.isin(y, (0, 1)).all():
                raise ValueError("Test masks must contain 0/1 labels")
            identity.update(video.name.encode())
            identity.update(y.astype("<i8").tobytes())
            labels.append(y)
            scores.append(x)
        if identity.hexdigest() != metadata["test_identity"]:
            raise ValueError(f"{scene}: current test labels differ from saved evaluation identity")
        y, x = np.concatenate(labels), np.concatenate(scores)
        if len(np.unique(y)) < 2:
            return None
        if abs(float(roc_auc_score(y, x)) - float(metadata["pooled_auc"])) > 1e-8:
            raise ValueError(f"{scene}: baseline AUC no longer matches saved per-video scores")
        fpr, tpr, _ = roc_curve(y, x)
        return float(np.interp(0.0, fpr + tpr - 1.0, fpr))

    def run(self):
        if self.a.command == "summary":
            self.summaries()
            return 0
        self.prepare()
        if self.a.command == "doctor":
            self.command("doctor", "cli", "doctor", "--repo-root", self.repo, "--device", self.a.device)
            self.say("[DOCTOR OK] Source/data paths and official teacher/student interface are available")
            return 0
        for scene in self.scenes:
            self.begin_scene(scene)
            if self.a.command == "run":
                base, joint = self.fit_backbone(scene)
                self.prepare_scores(scene, base, joint)
                self.fit_postprocessors(scene)
            else:
                self.evaluate_scene(scene)
            if not self.a.dry_run:
                if source_hashes(self.repo) != self.expected_source:
                    raise RuntimeError("Official code/ changed during execution")
                self.state["status"] = "complete"
                write_json(self.state_path, self.state)
                self.summaries()
            if self.a.dry_run:
                self.say(f"[PLAN COMPLETE] {scene}: no training, evaluation, or output writes executed")
            else:
                self.say(f"[SCENE COMPLETE] {scene}: final AUC evaluation finished before the next scene")
        return 0


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def selftest(args):
    # Selftests need no pretrained weights, dataset, or official source checkout.
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(args.cpu_threads)
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    for module in ("fusion", "hardsmooth", "gaussian_rankv2"):
        result = subprocess.run([sys.executable, "-u", "-m", "madvit_stagewise." + module, "selftest"], cwd=root, env=env)
        if result.returncode:
            return result.returncode
    print("[SELFTEST OK] Four-expert math, HardSmooth, differentiable RankV2 Gaussian", flush=True)
    return 0


def main(argv=None):
    a = parser().parse_args(argv)
    if a.command == "selftest":
        return selftest(a)
    runner = None
    try:
        runner = Runner(a)
        return runner.run()
    except KeyboardInterrupt:
        if runner:
            runner.say(f"[INTERRUPTED] {runner.scene}/{runner.stage}; resume uses the last complete Joint epoch")
        return 130
    except Exception as exc:
        if runner:
            runner.say(f"[FAILED] {runner.scene}/{runner.stage}: {exc}")
        else:
            print(f"[FAILED] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
