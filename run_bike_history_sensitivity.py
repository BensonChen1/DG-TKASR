#!/usr/bin/env python3
"""Bike Roundabout history-length sensitivity study for MAD-ViT Stagewise.

Place beside run_madvit_stagewise.py. Reuse an existing, complete Bike baseline
through hardlinks to immutable checkpoints (or copies if hardlinks unavailable),
then train a separate Joint ST-RWKV and all downstream stages for each history.
Does NOT modify code/, madvit_stagewise/, or the source experiment directory.

The Stagewise --reuse-model-root flag cannot be used for this sweep: it checks
that the reused Joint checkpoint has *identical* history and other settings.

Example:
  python -u run_bike_history_sensitivity.py --source-root runs/madvit_stagewise \
      --histories 4 6 8 12 16 --workers 8
  python -u run_bike_history_sensitivity.py --source-root runs/madvit_stagewise \
      --histories 4 6 8 12 16 --workers 8 --plan
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from madvit_stagewise import pipeline as stagewise  # noqa: E402


def jread(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def short_history(h: int) -> str:
    return f"H{h:02d}"


def compatible_copy(src: Path, dst: Path, *, link: bool = False) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Missing baseline artifact: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if stagewise.sha256(src) != stagewise.sha256(dst):
            raise ValueError(f"Existing baseline artifact differs: {dst}")
        return
    if link:
        try:
            os.link(src, dst)
            print(f"[BASELINE HARDLINK] {dst}", flush=True)
            return
        except OSError as exc:
            print(f"[BASELINE COPY FALLBACK] {exc}: {src.name}", flush=True)
    shutil.copy2(src, dst)


def stage_baseline(reference: Path, target: Path, tag: str) -> None:
    """Independently stage immutable baseline weights, metadata, and cached scores.

    Files are hardlinked only when possible; this does not share the baseline
    output directory and thus cannot redirect new evaluation outputs into it.
    """
    required = ["baseline_meta.json", "teacher_full.pt", "checkpoints/best_t.pth"]
    if not all((reference / rel).is_file() for rel in required):
        raise FileNotFoundError(f"Complete reference baseline missing: {reference}")
    for rel in required:
        compatible_copy(reference / rel, target / rel,
                        link=rel.endswith(".pt") or rel.endswith(".pth"))
    original_eval = reference / "evaluation" / tag
    copied_eval = target / "evaluation" / tag
    if (original_eval / "summary.json").is_file() and not copied_eval.exists():
        shutil.copytree(original_eval, copied_eval)
        print(f"[BASELINE EVAL COPY] {copied_eval}", flush=True)


def make_runner(source_configuration: dict, reference_meta: dict,
                output: Path, history: int, workers: int) -> stagewise.Runner:
    a = stagewise.parser().parse_args(["run"])
    for key in stagewise.CONFIG_KEYS:
        if key not in source_configuration:
            raise ValueError(f"Reference manifest has no config field: {key}")
        val = source_configuration[key]
        if key in stagewise.PATH_KEYS and val is not None:
            val = Path(val)
        setattr(a, key, val)

    # Inherit every modeling setting from the reference. Change ONLY history.
    # Scene is restricted to Bike and outputs must be isolated by history.
    a.command = "run"
    a.repo_root = PROJECT_ROOT
    a.output_root = output
    a.reuse_model_root = None
    a.scenes = "bike"
    a.history = history
    a.valid_video = reference_meta["valid_video"]
    a.workers = workers
    a.resume = True
    a.dry_run = False
    return stagewise.Runner(a)


def first_row(path: Path, scene: str = "bike") -> dict:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row.get("scene_slug") == scene:
            return row
    raise ValueError(f"No {scene!r} record in {path}")


def as_number(value):
    if value is None or value == "" or value == "None":
        return None
    return float(value)


def metrics(run_root: Path, history: int, origin: str) -> dict | None:
    base_file = run_root / "models/bike/baseline/evaluation/test/summary.json"
    joint_file = run_root / "models/bike/tsd_joint/evaluation/test/summary.json"
    wide_file = run_root / "summary_7scenes.csv"
    final_file = run_root / "gaussian_rankv2/bike/joint/centered/evaluation/comparison.csv"
    # Allow the original run's configured tag/mode, but these are normally test/centered.
    manifest = run_root / "pipeline_manifest.json"
    if manifest.is_file():
        conf = jread(manifest).get("configuration", {})
        tag = conf.get("tag", "test")
        mode = conf.get("mode", "centered")
        base_file = run_root / f"models/bike/baseline/evaluation/{tag}/summary.json"
        joint_file = run_root / f"models/bike/tsd_joint/evaluation/{tag}/summary.json"
        final_file = run_root / f"gaussian_rankv2/bike/joint/{mode}/evaluation/comparison.csv"
    if not all(p.is_file() for p in (base_file, joint_file, wide_file, final_file)):
        return None
    base, joint = jread(base_file), jread(joint_file)
    row = first_row(wide_file)
    if int(joint["training_settings"]["history"]) != history:
        raise ValueError(f"History mismatch in Joint evaluation: {run_root}")
    if joint["baseline_sha256"] != base["baseline_sha256"] or joint["test_identity"] != base["test_identity"]:
        raise ValueError(f"Baseline/Joint identity mismatch in {run_root}")
    auc0 = as_number(base["pooled_auc"])
    auc1 = as_number(joint["final_auc"])
    auc2 = as_number(row.get("four_expert_hardsmooth_auc"))
    auc3 = as_number(row.get("learned_gaussian_auc"))
    return {
        "history": history, "baseline_auc": auc0,
        "joint_auc": auc1, "hardsmooth_auc": auc2,
        "final_auc": auc3,
        "delta_final_vs_baseline_pp": round(100 * (auc3 - auc0), 5) if auc3 is not None and auc0 is not None else None,
        "temporal_valid_fraction": joint.get("temporal_valid_fraction"),
        "n_frames": joint.get("n_frames"),
        "learned_sigma_frames": as_number(row.get("learned_sigma")),
        "test_identity": joint["test_identity"],
        "baseline_sha256": joint["baseline_sha256"],
        "origin": origin,
        "run_root": str(run_root),
    }


def add_common_valid_metrics(records: list[dict]) -> None:
    """Evaluate every history on the identical temporal-valid test frames.

    Longer history lengths have longer warm-up periods. Official pooled AUC
    uses all test frames (including spatial-only warm-up). This supplemental
    matched-mask metric removes that coverage confound without model changes.
    """
    if len(records) < 2:
        return
    try:
        import numpy as np
        from sklearn.metrics import roc_auc_score
    except ImportError:
        print("[NOTE] numpy/sklearn missing: no common-valid analysis")
        return
    locations = []
    for r in records:
        root = Path(r["run_root"])
        config = jread(root / "pipeline_manifest.json")["configuration"]
        tag, mode = config.get("tag", "test"), config.get("mode", "centered")
        score_dir = root / f"gaussian_rankv2/bike/joint/{mode}/evaluation/scores"
        joint_dir = root / f"models/bike/tsd_joint/evaluation/{tag}"
        if not score_dir.is_dir() or not joint_dir.is_dir():
            print(f"[NOTE] Missing per-video scores for common-valid analysis: {root}")
            return
        locations.append((score_dir, joint_dir))
    video_lists = [sorted(p.stem for p in d.glob("*.npz")) for d, _ in locations]
    if not video_lists[0] or any(names != video_lists[0] for names in video_lists[1:]):
        raise ValueError("Different video lists across history experiments")
    scores = {r["history"]: {"joint": [], "final": []} for r in records}
    all_labels = []
    total = 0
    for video in video_lists[0]:
        views = []
        for score_dir, joint_dir in locations:
            with np.load(score_dir / f"{video}.npz", allow_pickle=False) as final_data, \
                    np.load(joint_dir / f"{video}.npz", allow_pickle=False) as joint_data:
                labels = np.asarray(final_data["labels"], dtype=np.int64).reshape(-1)
                if not np.array_equal(labels, np.asarray(joint_data["labels"]).reshape(-1)):
                    raise ValueError(f"Score/label mismatch in video {video}")
                views.append((labels, np.asarray(final_data["valid"], bool).reshape(-1),
                              np.asarray(final_data["learned_gaussian"], float).reshape(-1),
                              np.asarray(joint_data["final"], float).reshape(-1)))
        label = views[0][0]
        if any(not np.array_equal(label, v[0]) for v in views[1:]):
            raise ValueError(f"Label mismatch across experiments for video {video}")
        common = np.logical_and.reduce([v[1] for v in views])
        total += len(common)
        if common.any():
            all_labels.append(label[common])
            for r, v in zip(records, views):
                scores[r["history"]]["joint"].append(v[3][common])
                scores[r["history"]]["final"].append(v[2][common])
    if not all_labels:
        raise ValueError("No common temporal-valid test frames")
    all_y = np.concatenate(all_labels)
    if np.unique(all_y).size != 2:
        print("[NOTE] Common-valid subset lacks one class, so AUC is undefined")
        return
    for r in records:
        values = scores[r["history"]]
        r["joint_auc_common_valid"] = float(roc_auc_score(all_y, np.concatenate(values["joint"])))
        r["final_auc_common_valid"] = float(roc_auc_score(all_y, np.concatenate(values["final"])))
        r["common_valid_n_frames"] = int(len(all_y))
        r["common_valid_fraction"] = float(len(all_y) / total)


def collect_results(root: Path, source_root: Path, histories: list[int],
                    include_reference: bool) -> None:
    records = []
    for h in histories:
        path = source_root if (h == 8 and include_reference) else root / short_history(h)
        result = metrics(path, h, "reference" if path == source_root else "sweep")
        if result is not None:
            records.append(result)
    if not records:
        print("[RESULT] No completed experiments yet", flush=True)
        return
    records.sort(key=lambda x: x["history"])
    for key in ("baseline_sha256", "test_identity", "n_frames"):
        distinct = {str(r[key]) for r in records}
        if len(distinct) != 1:
            raise ValueError(f"Different {key} across histories: {distinct}")
    add_common_valid_metrics(records)
    root.mkdir(parents=True, exist_ok=True)
    csv_file = root / "bike_history_sensitivity.csv"
    fields = list(dict.fromkeys(key for r in records for key in r))
    with csv_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"[RESULT CSV] {csv_file}", flush=True)
    for r in records:
        print(f"  H={r['history']:>2} baseline={r['baseline_auc']:.5f} "
              f"joint={r['joint_auc']:.5f} final={r['final_auc']}", flush=True)
    if len(records) >= 2:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 5))
            x = [r["history"] for r in records]
            ax.plot(x, [r["joint_auc"] for r in records], marker="o", label="Joint ST-RWKV")
            if all(r["final_auc"] is not None for r in records):
                ax.plot(x, [r["final_auc"] for r in records], marker="s", label="Full model")
            ax.axhline(records[0]["baseline_auc"], linestyle="--", label="MAD-ViT baseline")
            ax.set_xlabel("History length (frames)")
            ax.set_ylabel("Frame-level pooled AUROC")
            ax.set_xticks(x)
            ax.grid(True, alpha=0.2)
            ax.legend()
            fig.tight_layout()
            png_file = root / "bike_history_sensitivity.png"
            fig.savefig(png_file, dpi=240)
            plt.close(fig)
            print(f"[RESULT PLOT] {png_file}", flush=True)
            if all("joint_auc_common_valid" in r for r in records):
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.plot(x, [r["joint_auc_common_valid"] for r in records],
                        marker="o", label="Joint (common valid frames)")
                ax.plot(x, [r["final_auc_common_valid"] for r in records],
                        marker="s", label="Full (common valid frames)")
                ax.set_xlabel("History length (frames)")
                ax.set_ylabel("Matched-frame AUROC")
                ax.set_xticks(x)
                ax.grid(True, alpha=0.2)
                ax.legend()
                fig.tight_layout()
                common_plot = root / "bike_history_common_valid.png"
                fig.savefig(common_plot, dpi=240)
                plt.close(fig)
                print(f"[COMMON-VALID PLOT] {common_plot}", flush=True)
        except ImportError:
            print("[NOTE] matplotlib unavailable; CSV was saved", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", default="runs/madvit_stagewise",
                   help="Existing full Stagewise run containing models/bike/baseline")
    p.add_argument("--output-root", default="runs/bike_history_sensitivity")
    p.add_argument("--histories", nargs="+", type=int, default=[4, 6, 8, 12, 16])
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 8)
    p.add_argument("--rerun-h8", action="store_true",
                   help="Train H=8 again instead of using the completed source H=8 run")
    p.add_argument("--plan", action="store_true", help="Show experiment plan without writing files")
    p.add_argument("--prepare-only", action="store_true", help="Stage baseline without fitting")
    a = p.parse_args()
    if not a.histories or len(set(a.histories)) != len(a.histories) or min(a.histories) < 2:
        p.error("Histories must be distinct integers >= 2")
    if a.workers < 0:
        p.error("--workers must be >= 0")
    src = Path(a.source_root).expanduser().resolve()
    out = Path(a.output_root).expanduser().resolve()
    if src == out or src in out.parents or out in src.parents:
        p.error("Source and output must be separate directory trees")
    manifest_path = src / "pipeline_manifest.json"
    baseline_src = src / "models/bike/baseline"
    if not manifest_path.is_file():
        p.error(f"Source pipeline manifest missing: {manifest_path}")
    if not (baseline_src / "baseline_meta.json").is_file():
        p.error(f"Source Bike baseline missing: {baseline_src}")
    reference_manifest = jread(manifest_path)
    reference_meta = jread(baseline_src / "baseline_meta.json")
    configuration = reference_manifest["configuration"]
    if Path(reference_meta["repo_root"]).resolve() != PROJECT_ROOT:
        p.error("The reference baseline was trained in a different repository path/machine")
    if Path(configuration["data_root"]).resolve() != Path(reference_meta["data_root"]).resolve().parent:
        p.error("Reference pipeline data_root differs from Bike baseline data_root")
    ref_history = int(configuration["history"])
    use_h8 = (8 in a.histories and not a.rerun_h8 and ref_history == 8 and
              metrics(src, 8, "reference") is not None)
    print(f"[SOURCE] {src}")
    print(f"[BASELINE] {baseline_src}")
    print(f"[DATASET] {reference_meta['data_root']}")
    print(f"[HISTORIES] {a.histories}")
    print(f"[SOURCE HISTORY] {ref_history}; use H8 source result: {use_h8}")
    if a.plan:
        for h in a.histories:
            target = src if (h == 8 and use_h8) else out / short_history(h)
            print(f"[PLAN] history={h:>2} -> {target}")
        return 0
    error = None
    try:
        for h in a.histories:
            if h == 8 and use_h8:
                print("[REFERENCE] H=8 completed result reused without retraining", flush=True)
                continue
            target = out / short_history(h)
            runner = make_runner(configuration, reference_meta, target, h, a.workers)
            # This creates and validates the experiment manifest BEFORE staging
            # files. Stagewise otherwise rejects pre-existing nonempty output.
            runner.prepare()
            baseline_target = target / "models/bike/baseline"
            stage_baseline(baseline_src, baseline_target, configuration.get("tag", "test"))
            runner.check_baseline(baseline_target, "bike")
            if a.prepare_only:
                print(f"[PREPARED] H={h}: {target}", flush=True)
                continue
            print(f"[START] H={h}: {target}", flush=True)
            result = runner.run()
            if result != 0:
                raise RuntimeError(f"History {h} failed with code {result}")
            print(f"[COMPLETE] H={h}", flush=True)
    except Exception as exc:
        error = exc
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
    finally:
        if not a.prepare_only:
            try:
                collect_results(out, src, a.histories, use_h8)
            except Exception as exc:
                print(f"[COLLECT ERROR] {exc}", file=sys.stderr, flush=True)
                if error is None:
                    error = exc
    if error is not None:
        raise error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
