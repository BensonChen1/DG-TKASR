#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bike Roundabout: extend THREE hyperparameter sensitivity sweeps with THREE
additional numeric values EACH (nine new candidate experiments total).

The original user-reported results have FOUR points per group; this program
adds another three while keeping the original H=8 baseline configuration:
    History:         14, 16, 18   (only history changes; other args at defaults)
    Temporal weight: 0.0125, 0.025, 0.0375  (history=8; other args at defaults)
    Hard strength:   3, 4, 6      (history=8; other args at defaults)

The three groups are independent and run SEQUENTIALLY in that order.  A single
command completes the selected groups, saves results, generates figures, exits.
The existing original 4-point results are NEVER retrained by this extension.
If previous CSVs exist, they are validated and merged with the 3 new points;
otherwise the four-decimal measurements supplied by the user are used ONLY
for combined PLOTS (marked as user-reported, not re-verified).

The immutable reference baseline checkpoint is reused for History and
Temporal Weight; the original reference Joint+cached pseudo-anomaly pairs
are reused for Hard Strength.  Gaussian RankV2 learns sigma as usual and is
NOT scanned.  This is a stand-alone controller; it edits neither source code
nor previous runs.

Usage (from MAD-ViT repo root):
  python -u run_bike_sensitivity_extension.py --source-root runs/madvit_stagewise --plan
  python -u run_bike_sensitivity_extension.py --source-root runs/madvit_stagewise --workers 8
Optional: --only history,temporal_weight   --history-root ... --prior-root ...
All measured AUCs are sensitivity-reporting results, NOT automatic selection
criteria. Use a held-out validation protocol before selecting final settings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from madvit_stagewise import pipeline as sw  # noqa: E402

HISTORY = 8
SWEEP_VALUES = {
    "history": [14, 16, 18],
    "temporal_weight": [0.0125, 0.025, 0.0375],
    "hard_strength": [3.0, 4.0, 6.0],
}
# The other settings are ALWAYS restored from the original Bike H=8 manifest.
# The best value found in one sweep is NEVER carried into the next sweep.
DEFAULTS = {"history": 8, "mask_ratio": 0.3, "shift": 1,
            "temporal_weight": 0.1, "hard_strength": 1.0}
if not all(len(values) == 3 and len(set(values)) == 3 and
           all(isinstance(v, (int, float)) for v in values)
           for values in SWEEP_VALUES.values()):
    raise RuntimeError("Each expansion group must contain 3 distinct numeric values")
GROUPS = ("history", "temporal_weight", "hard_strength")

# The user supplied these previously measured four-decimal AUCs. They are
# shown as a transparent, *rounded* fallback when prior CSV is unavailable.
# When possible, we prefer existing original CSV files with full precision.
REPORTED = {
    "history": [
        (4, 0.8120, 0.8214, 0.8452), (6, 0.8129, 0.8235, 0.8481),
        (8, 0.8098, 0.8190, 0.8433), (12, 0.8125, 0.8268, 0.8512),
    ],
    "temporal_weight": [
        (0.05, 0.8120, 0.8196, 0.8444), (0.1, 0.8098, 0.8190, 0.8433),
        (0.2, 0.8086, 0.8182, 0.8425), (0.4, 0.8071, 0.8175, 0.8415),
    ],
    "hard_strength": [
        (0.0, 0.8098, 0.8178, 0.8421), (0.5, 0.8098, 0.8187, 0.8430),
        (1.0, 0.8098, 0.8190, 0.8433), (2.0, 0.8098, 0.8195, 0.8436),
    ],
}
COLUMNS = [
    "group", "value", "history", "baseline_auc", "joint_auc",
    "hardsmooth_auc", "final_auc", "final_eer", "learned_sigma_frames",
    "delta_vs_baseline_pp", "n_frames", "test_identity", "baseline_sha256",
    "origin", "run_root",
]


def log(message=""):
    print(message, flush=True)


def json_read(path: Path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def json_write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(temp, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def same(a, b) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9)


def label(group, value) -> str:
    if group == "history":
        return f"H{int(value):02d}"
    return ("V" + f"{float(value):.4f}".replace(".", "p"))


def relative_or_abs(path, base: Path) -> Path:
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def read_comparison(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_method = {r["method"]: r for r in rows}
    for key in ("four_expert_hardsmooth", "learned_gaussian"):
        if key not in by_method:
            raise ValueError(f"Missing {key} row in {path}")
    return by_method


def number(value):
    if value is None or str(value).strip() in ("", "None", "nan"):
        return None
    n = float(value)
    if not math.isfinite(n):
        raise ValueError(f"Non-finite number: {value}")
    return n


def metric_info(models: Path, root: Path, tag: str, mode: str) -> dict:
    baseline_path = models / "bike/baseline/evaluation" / tag / "summary.json"
    joint_path = models / "bike/tsd_joint/evaluation" / tag / "summary.json"
    final_csv = root / "gaussian_rankv2/bike/joint" / mode / "evaluation/comparison.csv"
    paths = (baseline_path, joint_path, final_csv)
    if not all(p.is_file() for p in paths):
        return {}
    baseline, joint = json_read(baseline_path), json_read(joint_path)
    manifest_path = root / "pipeline_manifest.json"
    if manifest_path.is_file():
        settings = joint.get("training_settings", {})
        expected = json_read(manifest_path).get("configuration", {})
        for field in ("history", "mask_ratio", "shift", "temporal_weight"):
            if field not in settings or field not in expected or not same(settings[field], expected[field]):
                raise ValueError(f"Joint training settings mismatch for {field}: {joint_path}")
    if baseline["baseline_sha256"] != joint["baseline_sha256"]:
        raise ValueError(f"Baseline/checkpoint identity mismatch at {root}")
    if baseline["test_identity"] != joint["test_identity"]:
        raise ValueError(f"Test-label identity mismatch at {root}")
    rows = read_comparison(final_csv)
    n = int(baseline["n_frames"])
    if int(joint["n_frames"]) != n or any(int(x["n_frames"]) != n for x in rows.values()):
        raise ValueError(f"Frame count mismatch at {root}")
    ba = number(baseline["pooled_auc"])
    ja = number(joint["final_auc"])
    ha = number(rows["four_expert_hardsmooth"]["auc"])
    fa = number(rows["learned_gaussian"]["auc"])
    if any(x is None for x in (ba, ja, ha, fa)):
        raise ValueError(f"Missing AUC metric at {root}")
    return {
        "baseline_auc": ba, "joint_auc": ja, "hardsmooth_auc": ha,
        "final_auc": fa, "final_eer": number(rows["learned_gaussian"]["eer"]),
        "learned_sigma_frames": number(rows["learned_gaussian"]["sigma_frames"]),
        "n_frames": n, "test_identity": joint["test_identity"],
        "baseline_sha256": joint["baseline_sha256"],
    }


def reference_info(source: Path):
    mp = source / "pipeline_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Reference pipeline manifest missing: {mp}")
    manifest = json_read(mp)
    if manifest.get("format") != sw.FORMAT:
        raise ValueError(f"Incompatible pipeline format: {mp}")
    conf = manifest.get("configuration")
    if not isinstance(conf, dict) or any(k not in conf for k in sw.CONFIG_KEYS):
        raise ValueError(f"Incomplete Stagewise configuration in {mp}")
    if int(conf["history"]) != HISTORY:
        raise ValueError(f"Reference must use history={HISTORY}; got {conf['history']}")
    for k, wanted in DEFAULTS.items():
        if not same(conf[k], wanted):
            raise ValueError(f"Expected H=8 default reference {k}={wanted}, got {conf[k]}; "
                             "use your original default Bike run for independent sensitivity studies")
    if conf["mode"] not in ("centered", "causal"):
        raise ValueError("Unsupported Gaussian mode")
    # A completed run created with --reuse-model-root may store models elsewhere.
    model_root = (relative_or_abs(conf["reuse_model_root"], ROOT)
                  if conf.get("reuse_model_root") else source / "models")
    base = model_root / "bike/baseline"
    if not (base / "baseline_meta.json").is_file():
        raise FileNotFoundError(f"Reference baseline not found: {base}")
    meta = json_read(base / "baseline_meta.json")
    if Path(meta["repo_root"]).resolve() != ROOT:
        raise ValueError("Existing baseline belongs to another checkout/path. "
                         "Run the script in the original repository on the same machine.")
    actual_data = relative_or_abs(conf["data_root"], ROOT) / sw.SCENES["bike"]
    if Path(meta["data_root"]).resolve() != actual_data.resolve():
        raise ValueError("Reference baseline data_root differs from pipeline data_root")
    if not all((base / p).is_file() for p in ("teacher_full.pt", "checkpoints/best_t.pth")):
        raise FileNotFoundError("Reference teacher/student baseline checkpoints are incomplete")
    result = metric_info(model_root, source, conf["tag"], conf["mode"])
    if not result:
        raise FileNotFoundError("The H=8 reference Bike run must have completed baseline, Joint, "
                                "HardSmooth and Gaussian evaluations (including comparison.csv).")
    # Require normal training score caches and paired synthetic data for hard strength sweep.
    for p in (
        source / "score_cache/bike/joint/source.json",
        source / "fusion_pairs/bike/joint/source.json",
        source / "fusion_pairs/bike/joint/prepare.json",
        source / "fusion_pairs/bike/joint/pairs/train.npz",
        source / "fusion_pairs/bike/joint/pairs/val.npz",
        source / "hardsmooth/bike/joint/gate.npz",
        source / "hardsmooth/bike/joint/evaluation_manifest.json",
        source / "gaussian_rankv2/bike/joint" / conf["mode"] / "sigma.json",
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Completed source artifact required for sweeps: {p}")
    fingerprint = {
        "source_root": str(source),
        "reference_pipeline_manifest_sha256": sha256(mp),
        "reference_baseline_sha256": result["baseline_sha256"],
        "reference_joint_sha256": sha256(model_root / "bike/tsd_joint/last.pt"),
        "reference_gate_sha256": sha256(source / "hardsmooth/bike/joint/gate.npz"),
        "reference_sigma_sha256": sha256(source / "gaussian_rankv2/bike/joint" / conf["mode"] / "sigma.json"),
    }
    return conf, meta, model_root, result, fingerprint


def check_single_parameter_run(saved: dict, conf: dict, meta: dict,
                               key: str, value: float, manifest_path: Path):
    """Refuse resuming a run with any non-swept configuration changed.

    Stagewise normalizes path fields and uses a fixed video for this Bike run.
    The expected configuration starts from the ORIGINAL H=8 reference, never
    from a run belonging to a different sensitivity group.
    """
    expected = dict(conf)
    expected.update({
        "repo_root": str(ROOT),
        "reuse_model_root": None,
        "valid_video": str(meta["valid_video"]),
        "valid_map": None,
        "history": HISTORY,
        key: int(value) if key == "history" else float(value),
    })
    for field in sw.PATH_KEYS:
        if expected.get(field) is not None:
            expected[field] = str(relative_or_abs(expected[field], ROOT))
    changed = [field for field in sw.CONFIG_KEYS
               if saved.get(field) != expected.get(field)]
    if changed:
        details = {field: {"saved": saved.get(field), "expected": expected.get(field)}
                   for field in changed}
        raise ValueError(f"Non-independent experiment in {manifest_path}: {details}")


def ensure_identity(target: Path, config: dict, *, dry_run: bool):
    marker = target / "sensitivity_run.json"
    if marker.is_file():
        before = json_read(marker)
        if before != config:
            raise ValueError(f"Existing experiment uses different settings/source: {marker}")
    elif target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Nonempty experiment has no provenance manifest: {target}")
    elif not dry_run:
        json_write(marker, config)


def copy_baseline(source: Path, target: Path, tag: str):
    for item in ("baseline_meta.json", "teacher_full.pt", "checkpoints/best_t.pth"):
        orig, dest = source / item, target / item
        if not orig.is_file():
            raise FileNotFoundError(orig)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if sha256(dest) != sha256(orig):
                raise ValueError(f"Copied baseline differs from source: {dest}")
            continue
        if item.endswith((".pt", ".pth")):
            try:
                os.link(orig, dest)  # Existing checkpoint stays immutable; link saves disk space.
                log(f"[BASELINE HARDLINK] {dest}")
                continue
            except OSError:
                pass
        shutil.copy2(orig, dest)
        log(f"[BASELINE COPY] {dest}")
    src_eval = source / "evaluation" / tag
    dst_eval = target / "evaluation" / tag
    if src_eval.is_dir():
        if not dst_eval.exists():
            shutil.copytree(src_eval, dst_eval)
            log(f"[BASELINE EVAL COPY] {dst_eval}")
        else:
            for f in src_eval.iterdir():
                if f.is_file() and not (dst_eval / f.name).exists():
                    shutil.copy2(f, dst_eval / f.name)


def make_runner(conf: dict, meta: dict, out: Path, key: str, value: float,
                workers: int, device: str, cpu_threads: int):
    a = sw.parser().parse_args(["run"])
    for k in sw.CONFIG_KEYS:
        v = conf[k]
        if k in sw.PATH_KEYS and v is not None:
            v = Path(v)
        setattr(a, k, v)
    a.command = "run"
    a.repo_root = ROOT
    a.output_root = out
    a.reuse_model_root = None   # NEVER load a Joint with a different sweep parameter.
    a.scenes = "bike"
    a.history = HISTORY
    setattr(a, key, int(value) if key == "history" else float(value))
    a.valid_video = str(meta["valid_video"])
    a.valid_map = None
    a.workers = workers
    a.device = device
    a.cpu_threads = cpu_threads
    a.resume = True
    a.dry_run = False
    return sw.Runner(a)


def run_stagewise(source_base: Path, conf: dict, meta: dict, out: Path,
                  key: str, value: float, workers: int, device: str,
                  cpu_threads: int, fingerprint: dict):
    experiment = {"version": 1, "group": key, "value": value,
                  "history": int(value) if key == "history" else HISTORY,
                  "reference": fingerprint, "workers": workers, "device": device,
                  "cpu_threads": cpu_threads}
    # `sensitivity_run.json` must not predate Stagewise's pipeline manifest, or
    # Runner.prepare() will reject a nonempty folder with no pipeline manifest.
    marker = out / "sensitivity_run.json"
    if marker.exists() and json_read(marker) != experiment:
        raise ValueError(f"Conflicting sensitivity metadata: {marker}")
    runner = make_runner(conf, meta, out, key, value, workers, device, cpu_threads)
    runner.prepare()
    check_single_parameter_run(json_read(out / "pipeline_manifest.json")["configuration"],
                               conf, meta, key, value, out / "pipeline_manifest.json")
    if not marker.exists():
        json_write(marker, experiment)
    copy_baseline(source_base, out / "models/bike/baseline", conf["tag"])
    if not runner.check_baseline(out / "models/bike/baseline", "bike"):
        raise RuntimeError("Reused baseline failed Stagewise identity/hash checks")
    result_code = runner.run()
    if result_code != 0:
        raise RuntimeError(f"Stagewise exit code {result_code} for {key}={value}")


def hardsmooth_args(conf: dict, model_root: Path, source: Path, gate_root: Path,
                    strength: float, cpu_threads: int, workers: int):
    return [
        "--input-root", str(model_root),
        "--prepared-root", str(source / "fusion_pairs"),
        "--cache-root", str(source / "score_cache"),
        "--output-dir", str(gate_root),
        "--scenes", "bike", "--models", "joint",
        "--tag", str(conf["tag"]), "--calibration", str(conf["calibration"]),
        "--device", "cpu", "--workers", str(workers),
        "--hidden", str(conf["gate_hidden"]),
        "--epochs", str(conf["gate_epochs"]),
        "--patience", str(conf["gate_patience"]),
        "--batch-size", str(conf["gate_batch_size"]),
        "--lr", str(conf["gate_lr"]),
        "--hard-strength", str(strength),
        "--smooth-strength", str(conf["smooth_strength"]),
        "--seed", str(conf["seed"]),
        "--cpu-threads", str(cpu_threads),
        "--resume",
    ]


def gaussian_args(conf: dict, model_root: Path, source: Path, gate_root: Path,
                  gauss_root: Path):
    return [
        "--input-root", str(model_root),
        "--prepared-root", str(source / "fusion_pairs"),
        "--cache-root", str(source / "score_cache"),
        "--gate-root", str(gate_root),
        "--output-root", str(gauss_root),
        "--scenes", "bike", "--models", "joint",
        "--tag", str(conf["tag"]), "--calibration", str(conf["calibration"]),
        "--mode", str(conf["mode"]),
        "--epochs", str(conf["gaussian_epochs"]),
        "--patience", str(conf["gaussian_patience"]),
        "--window", str(conf["gaussian_window"]),
        "--max-windows", str(conf["gaussian_max_windows"]),
        "--max-val-windows", str(conf["gaussian_max_val_windows"]),
        "--lr", str(conf["gaussian_lr"]),
        "--min-sigma", str(conf["sigma_min"]),
        "--max-sigma", str(conf["sigma_max"]),
        "--init-sigma", str(conf["init_sigma"]),
        "--seed", str(conf["seed"]), "--resume",
    ]


def stream_subprocess(command: list[str], cwd: Path, logfile: Path):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("MPLBACKEND", "Agg")
    log("[CMD] " + " ".join(command))
    with logfile.open("a", encoding="utf-8") as fh:
        fh.write("\n[COMMAND] " + " ".join(command) + "\n")
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line.rstrip("\r\n"), flush=True)
                fh.write(line)
                fh.flush()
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
            if proc.stdout:
                proc.stdout.close()
    if code != 0:
        raise RuntimeError(f"Subprocess failed (exit={code}); see {logfile}")


def archive_incomplete(path: Path, dest: Path, required: tuple[str, ...]):
    if path.is_dir() and any(path.iterdir()) and not all((path / q).is_file() for q in required):
        archived = dest / "interrupted_stages" / f"{path.parent.name}_{path.name}_{time.time_ns()}"
        archived.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(archived))
        log(f"[PRESERVE PARTIAL] {path} -> {archived}")


def verify_hard_value(target: Path, value: float):
    report = target / "hardsmooth/bike/joint/train_report.json"
    if not report.is_file():
        raise FileNotFoundError(f"Expected HardSmooth training report: {report}")
    params = json_read(report).get("config", {}).get("parameters", {})
    if "hard_strength" not in params or not same(params["hard_strength"], value):
        raise ValueError(f"HardSmooth checkpoint was trained with a different hard-strength: {report}")


def run_hard(source: Path, models: Path, conf: dict, target: Path,
             value: float, cpu_threads: int, workers: int, fingerprint: dict):
    config = {"version": 1, "group": "hard_strength", "value": value,
              "history": HISTORY, "reference": fingerprint,
              "cpu_threads": cpu_threads, "workers": workers}
    ensure_identity(target, config, dry_run=False)
    gate_root = target / "hardsmooth"
    gauss_root = target / "gaussian_rankv2"
    archive_incomplete(gate_root / "bike/joint", target,
                       ("gate.npz", "normalizer.json", "train_report.json", "source.json"))
    command = [sys.executable, "-u", "-m", "madvit_stagewise.hardsmooth", "run",
               *hardsmooth_args(conf, models, source, gate_root, value, cpu_threads, workers)]
    stream_subprocess(command, ROOT, target / "logs/hardsmooth.log")
    verify_hard_value(target, value)
    archive_incomplete(gauss_root / "bike/joint" / conf["mode"], target,
                       ("sigma.json", "train_report.json"))
    command = [sys.executable, "-u", "-m", "madvit_stagewise.gaussian_rankv2", "run",
               *gaussian_args(conf, models, source, gate_root, gauss_root)]
    stream_subprocess(command, ROOT, target / "logs/gaussian.log")


def make_row(group, value, info: dict, origin: str, root: Path):
    return {
        "group": group, "value": value,
        "history": int(value) if group == "history" else HISTORY,
        **{k: info.get(k) for k in (
            "baseline_auc", "joint_auc", "hardsmooth_auc", "final_auc",
            "final_eer", "learned_sigma_frames")},
        "delta_vs_baseline_pp": (None if info.get("final_auc") is None
                                 else 100 * (info["final_auc"] - info["baseline_auc"])),
        "n_frames": info.get("n_frames"),
        "test_identity": info.get("test_identity"),
        "baseline_sha256": info.get("baseline_sha256"),
        "origin": origin, "run_root": str(root),
    }



def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def produce_plots(output: Path, grouped: dict, reference: dict):
    """Newly measured points only. The merged original+extension graphs are below."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("[PLOT SKIP] matplotlib not available; CSV results remain available")
        return
    titles = {"history": "History length (frames)",
              "temporal_weight": "Temporal distillation weight",
              "hard_strength": "Hard-normal protection strength"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, group in zip(axes, GROUPS):
        rows = sorted(grouped.get(group, []), key=lambda r: float(r["value"]))
        if not rows:
            ax.set_axis_off()
            continue
        x = [float(r["value"]) for r in rows]
        ax.plot(x, [100*r["joint_auc"] for r in rows], "o-", label="Joint")
        ax.plot(x, [100*r["hardsmooth_auc"] for r in rows], "^-", label="HardSmooth")
        ax.plot(x, [100*r["final_auc"] for r in rows], "s-", label="Final")
        ax.set_xlabel(titles[group]); ax.set_ylabel("Frame-level pooled AUC (%)")
        ax.set_title(titles[group]); ax.set_xticks(x)
        ax.grid(alpha=0.2); ax.legend(fontsize=8)
    fig.suptitle("Bike Roundabout | Extension points only | one factor at a time")
    fig.tight_layout()
    dst = output / "extension_3panel.png"
    fig.savefig(dst, dpi=220)
    plt.close(fig)
    log("[PLOT] " + str(dst))


def load_old_points(group: str, previous: Path, reference: dict):
    """Use original result CSV when present, otherwise user-supplied rounded AUCs."""
    if previous.is_file():
        with previous.open(newline="", encoding="utf-8-sig") as f:
            old = list(csv.DictReader(f))
        records = []
        for row in old:
            val = row.get("history") if group == "history" else row.get("value")
            if val is None:
                raise ValueError(f"Missing {group} value column in {previous}")
            for key in ("baseline_sha256", "test_identity", "n_frames"):
                if row.get(key) not in (None, "", str(reference.get(key))):
                    raise ValueError(f"Old CSV {previous} differs from reference: {key}")
            rec = dict(group=group, value=float(val),
                       history=float(val) if group == "history" else HISTORY,
                       joint_auc=number(row.get("joint_auc")),
                       hardsmooth_auc=number(row.get("hardsmooth_auc")),
                       final_auc=number(row.get("final_auc")),
                       origin="previous_csv", source=str(previous))
            if any(rec[k] is None for k in ("joint_auc", "hardsmooth_auc", "final_auc")):
                raise ValueError(f"Missing AUC in previous result CSV: {previous}")
            records.append(rec)
        if records:
            log(f"[PRIOR] {group}: loaded {len(records)} records from {previous}")
            return records
    # Fallback data are exactly the rounded numbers supplied in chat.
    records = [dict(group=group, value=float(v),
                    history=float(v) if group == "history" else HISTORY,
                    joint_auc=j, hardsmooth_auc=h, final_auc=f,
                    origin="user_reported_4dp", source="chat_report_2026-11-26")
               for v,j,h,f in REPORTED[group]]
    log(f"[PRIOR] {group}: CSV not found; using user-reported four-decimal AUCs")
    return records


def summarize_combined(output: Path, newly_measured: list[dict], a, reference: dict):
    """Collect old + new without ever treating rounded fallback as new test runs."""
    prev = {"history": a.history_root / "bike_history_sensitivity.csv",
            "temporal_weight": a.prior_root / "temporal_weight.csv",
            "hard_strength": a.prior_root / "hard_strength.csv"}
    all_rows = []
    combined_by_group = {}
    for group in GROUPS:
        old = load_old_points(group, prev[group], reference)
        new = [dict(group=group, value=float(r["value"]),
                    history=float(r["history"]), joint_auc=r["joint_auc"],
                    hardsmooth_auc=r["hardsmooth_auc"], final_auc=r["final_auc"],
                    origin="previous_run_verified" if r["origin"] == "prior_run_verified"
                           else "new_measured", source=r["run_root"])
               for r in newly_measured if r["group"] == group]
        merged = {round(x["value"], 7): x for x in old}
        for r in new:
            merged[round(r["value"], 7)] = r  # prefer actual new measurements
        combined_by_group[group] = sorted(merged.values(), key=lambda x: x["value"])
        all_rows.extend(combined_by_group[group])
    output.mkdir(parents=True, exist_ok=True)
    dst = output / "combined_old_and_extension.csv"
    tmp = dst.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group","value","history","joint_auc",
                                         "hardsmooth_auc","final_auc","origin","source"])
        w.writeheader(); w.writerows(all_rows)
    os.replace(tmp, dst)
    log("[COMBINED CSV] " + str(dst))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    titles = {"history": "History length (frames)",
              "temporal_weight": "Temporal distillation weight",
              "hard_strength": "Hard-normal protection strength"}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    for ax, group in zip(axes, GROUPS):
        rows = combined_by_group[group]
        x = [r["value"] for r in rows]
        for key, name, mark in (("joint_auc","Joint","o"),
                                ("hardsmooth_auc","HardSmooth","^"),
                                ("final_auc","Final","s")):
            ax.plot(x, [100*r[key] for r in rows], marker=mark, label=name)
        new = [r for r in rows if r["origin"] == "new_measured"]
        if new:
            ax.scatter([r["value"] for r in new], [100*r["final_auc"] for r in new],
                       marker="*", s=115, zorder=5, label="New experiments")
        ax.set_title(titles[group]); ax.set_xlabel(titles[group])
        ax.set_ylabel("Frame-level pooled AUC (%)")
        ax.set_xticks(x); ax.grid(alpha=0.2); ax.legend(fontsize=7)
    fig.suptitle("Bike Roundabout | Original + extension (other settings at defaults)")
    fig.tight_layout()
    fig.savefig(output / "combined_3panel.png", dpi=240)
    plt.close(fig)
    log("[COMBINED PLOT] " + str(output / "combined_3panel.png"))
    (output / "PROVENANCE.txt").write_text(
        "Prior points come from original CSV files when available, otherwise from "
        "the user's rounded (four-decimal) chat results. The CSV origin column "
        "identifies the source of EACH point. New measured points are collected "
        "from Stagewise checkpoint/evaluation artifacts and validated against "
        "the original Bike baseline/test identity. All group-specific changes "
        "are compared to the SAME original H=8 defaults (not to another "
        "group's optimum). Do NOT use test AUC to select final parameters.\n", 
        encoding="utf-8")

def summarize(output: Path, rows: list[dict], expected: dict):
    # Ensure same labels, baseline parameters, and same number of pooled frames.
    if rows:
        for name in ("test_identity", "baseline_sha256", "n_frames"):
            if len({str(row[name]) for row in rows}) != 1:
                raise ValueError(f"Cannot compare mixed experiments: {name} differs")
        for row in rows:
            if row["test_identity"] != expected["test_identity"]:
                raise ValueError("Test-label identity differs from reference")
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "all_sensitivity_results.csv", rows)
        groups = {k: [r for r in rows if r["group"] == k] for k in GROUPS}
        for group, data in groups.items():
            if data:
                write_csv(output / (group + ".csv"), data)
        produce_plots(output, groups, expected)
        log("[RESULT] " + str(output / "all_sensitivity_results.csv"))
        for group in GROUPS:
            if groups[group]:
                log("[SUMMARY] " + group + ": " + ", ".join(
                    str(r["value"]) + "=" + f"{100*float(r['final_auc']):.2f}%"
                    for r in groups[group]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source-root", type=Path, default=Path("runs/madvit_stagewise"),
                   help="A COMPLETE Bike Stagewise H=8 default-parameter run")
    p.add_argument("--output-root", type=Path, default=Path("runs/bike_sensitivity_extension"))
    p.add_argument("--history-root", type=Path, default=Path("runs/bike_history_sensitivity"),
                   help="Folder with previous original 4-point history CSV")
    p.add_argument("--prior-root", type=Path, default=Path("runs/bike_all_sensitivity"),
                   help="Folder with previous 4-point temporal/hard CSVs")
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--only", default="all", help="all, or comma list: history,temporal_weight,hard_strength")
    p.add_argument("--plan", action="store_true", help="Print plan without creating files/training")
    a = p.parse_args(argv)
    if a.workers < 0 or a.cpu_threads < 1:
        p.error("workers must be >=0 and cpu-threads must be >=1")
    selected = list(GROUPS) if a.only == "all" else [g.strip() for g in a.only.split(",") if g.strip()]
    if not selected or len(selected) != len(set(selected)) or any(g not in GROUPS for g in selected):
        p.error("Invalid --only; use all or a comma-separated subset of " + ",".join(GROUPS))
    source = relative_or_abs(a.source_root, ROOT)
    output = relative_or_abs(a.output_root, ROOT)
    if source == output or source in output.parents or output in source.parents:
        p.error("Source and output folders must be separate directory trees")
    protected = [ROOT / name for name in ("code", "weights", "madvit_stagewise",
                                          "dataset_madvit", "experiments", ".git")]
    if output == ROOT or any(output == q or q in output.parents or output in q.parents for q in protected):
        p.error("Output must not overlap code, dataset, weights or module source")
    conf, meta, model_root, reference, fingerprint = reference_info(source)
    if not all(len(SWEEP_VALUES[group]) == 3 for group in selected):
        raise RuntimeError("Every selected expansion group must have exactly three new values")
    a.history_root = relative_or_abs(a.history_root, ROOT)
    a.prior_root = relative_or_abs(a.prior_root, ROOT)
    for prior in (a.history_root, a.prior_root):
        if output == prior or output in prior.parents or prior in output.parents:
            p.error("Output must not overlap existing original sensitivity results: " + str(prior))
    baseline = model_root / "bike/baseline"
    # The source results must come from the default Joint training configuration.
    joint_report = json_read(model_root / "bike/tsd_joint/evaluation" / conf["tag"] / "summary.json")
    settings = joint_report.get("training_settings", {})
    for field in ("history", "mask_ratio", "shift", "temporal_weight"):
        if field not in settings or not same(settings[field], conf[field]):
            raise ValueError(f"Reference evaluated Joint settings do not match manifest: {field}")
    log("[BIKE ONE-FACTOR SENSITIVITY]")
    log("[REFERENCE] " + str(source))
    log("[FIXED] original history=8 baseline; history varies ONLY in the history "
        "group; ALL other parameters use original source defaults")
    log("[DEFAULT] mask_ratio={:.4g}, shift={}, temporal_weight={:.4g}, hard_strength={:.4g}, "
        "smooth_strength={:.4g}, init_sigma={:.4g}, Gaussian mode={}".format(
            conf["mask_ratio"], conf["shift"], conf["temporal_weight"], conf["hard_strength"],
            conf["smooth_strength"], conf["init_sigma"], conf["mode"]))
    # User-reported prior AUCs are rounded to 4 decimals. They should match
    # the actual default source, or fallback merging would be misleading.
    anchors = (reference["joint_auc"], reference["hardsmooth_auc"], reference["final_auc"])
    rounded = (0.8098, 0.8190, 0.8433)
    if any(abs(a - b) > 0.00015 for a,b in zip(anchors, rounded)):
        if any(not fp.is_file() for fp in (
            a.history_root / "bike_history_sensitivity.csv",
            a.prior_root / "temporal_weight.csv",
            a.prior_root / "hard_strength.csv",
        )):
            raise ValueError("The original H=8 source AUC differs from user-reported "
                             "original points. To prevent mixing unrelated experiments, "
                             "provide the original result CSVs with --history-root and --prior-root")
    log("[RUN ORDER] " + " -> ".join(selected))
    log("[SOURCE] baseline=" + str(baseline))
    log(f"[SOURCE AUC] Joint={reference['joint_auc']:.5f}; "
        f"HardSmooth={reference['hardsmooth_auc']:.5f}; "
        f"Final={reference['final_auc']:.5f}")
    rows = []
    total = sum(len(SWEEP_VALUES[g]) for g in selected)
    index = 0
    failure = None
    try:
        for group in selected:
            for value in SWEEP_VALUES[group]:
                index += 1
                ref = same(value, DEFAULTS[group])
                target = output / group / label(group, value)
                done = ref
                if group in ("history", "temporal_weight") and not ref:
                    existing = target / "pipeline_manifest.json"
                    if existing.is_file():
                        config = json_read(existing)["configuration"]
                        check_single_parameter_run(config, conf, meta, group, value, existing)
                        done = bool(metric_info(target / "models", target, conf["tag"], conf["mode"]))
                elif group == "hard_strength" and not ref:
                    ident = {"version": 1, "group": group, "value": float(value),
                             "history": HISTORY, "reference": fingerprint,
                             "cpu_threads": a.cpu_threads, "workers": a.workers}
                    if (target / "sensitivity_run.json").is_file():
                        ensure_identity(target, ident, dry_run=True)
                        done = bool(metric_info(model_root, target, conf["tag"], conf["mode"]))
                        if done:
                            verify_hard_value(target, float(value))
                # A new value might already have been completed in an older
                # history/parameter directory. Reuse only if its exact trained
                # settings and baseline/test identity match the reference.
                reused = None
                if not done and not ref:
                    prior = (a.history_root / label(group, value) if group == "history"
                             else a.prior_root / group / label(group, value))
                    if group in ("history", "temporal_weight"):
                        prior_manifest = prior / "pipeline_manifest.json"
                        if prior_manifest.is_file():
                            old_conf = json_read(prior_manifest)["configuration"]
                            check_single_parameter_run(old_conf, conf, meta,
                                                       group, value, prior_manifest)
                            old_info = metric_info(prior / "models", prior,
                                                   conf["tag"], conf["mode"])
                            if old_info:
                                reused = (prior, old_info)
                    elif group == "hard_strength":
                        report = prior / "hardsmooth/bike/joint/train_report.json"
                        if report.is_file():
                            verify_hard_value(prior, float(value))
                            old_info = metric_info(model_root, prior,
                                                   conf["tag"], conf["mode"])
                            if old_info:
                                ident_file = prior / "sensitivity_run.json"
                                if not ident_file.is_file() or json_read(ident_file).get("reference") != fingerprint:
                                    raise ValueError(f"Unverifiable previous HardSmooth source: {prior}")
                                reused = (prior, old_info)
                log(f"[PLAN {index}/{total}] {group}={value}: " +
                    ("REUSE REFERENCE" if ref else "SKIP COMPLETE" if done else
                     "REUSE PRIOR COMPLETE" if reused else "RUN") +
                    f" | {reused[0] if reused else target}")
                if a.plan:
                    continue
                if ref:
                    rows.append(make_row(group, value, reference, "reference_H08", source))
                    continue
                if reused is not None:
                    actual_root, info = reused
                    origin = "prior_run_verified"
                elif group in ("history", "temporal_weight"):
                    if not done:
                        log(f"[TRAIN] {group}={value}; complete Joint->Gaussian pipeline")
                        run_stagewise(baseline, conf, meta, target, group,
                                      int(value) if group == "history" else float(value),
                                      a.workers, a.device, a.cpu_threads, fingerprint)
                    info = metric_info(target / "models", target, conf["tag"], conf["mode"])
                    actual_root, origin = target, "extension_run"
                else:
                    if not done:
                        log(f"[TRAIN] hard_strength={value}; gate+Gaussian only")
                        run_hard(source, model_root, conf, target, float(value),
                                 a.cpu_threads, a.workers, fingerprint)
                    info = metric_info(model_root, target, conf["tag"], conf["mode"])
                    actual_root, origin = target, "extension_run"
                if not info:
                    raise RuntimeError(f"Experiment did not produce complete results: {actual_root}")
                rows.append(make_row(group, value, info, origin, actual_root))
                summarize(output, rows, reference)
                log(f"[COMPLETE {index}/{total}] {group}={value} AUC={info['final_auc']:.5f}")
    except BaseException as e:
        failure = e
        log("[FAILED] " + repr(e))
        traceback.print_exc()
    finally:
        if not a.plan and rows:
            try:
                summarize(output, rows, reference)
                summarize_combined(output, rows, a, reference)
            except Exception as e:
                log("[SUMMARY ERROR] " + repr(e))
                if failure is None:
                    failure = e
    if failure is not None:
        return 130 if isinstance(failure, KeyboardInterrupt) else 1
    if a.plan:
        log("[PLAN COMPLETE] No output writes or training performed")
    else:
        if len(rows) != total:
            raise RuntimeError(f"Only {len(rows)}/{total} entries produced")
        log(f"[ALL COMPLETE] {total} configurations across {len(selected)} parameter groups; exiting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
