#!/usr/bin/env python3
"""Run all seven Drone-Anomaly scenes with the Bike-selected settings.

Place beside run_madvit_stagewise.py, then:
    python -u run_best_7scenes.py --plan
    python -u run_best_7scenes.py
    python -u run_best_7scenes.py --summary

Uses the existing madvit_stagewise pipeline, which runs scenes sequentially
and resumes completed stages. This wrapper never changes project source code.
The selected values came from separate Bike sweeps, not a joint tuning run.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
from pathlib import Path
import signal
import subprocess
import sys


SCENES = (
    "bike",
    "crossroads",
    "highway",
    "railway",
    "vehicle_roundabout",
    "solar_panel",
    "farmland",
)
DEFAULT_OUTPUT_ROOT = "runs/madvit_stagewise_bike_selected_H12_R01_TW005_HS2"


def cli_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sequential seven-scene Stagewise training, using Bike-selected hyperparameters"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Validate data and preview without training")
    mode.add_argument("--summary", action="store_true", help="Regenerate CSV summaries; do not train")
    p.add_argument("--data-root", default="dataset_madvit/Drone-Anomaly")
    p.add_argument("--teacher-weights", default="weights/pytorch_model.bin")
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu-threads", type=int, default=4)
    return p.parse_args()


def pipeline_args(a: argparse.Namespace, mode: str) -> list[str]:
    args = [
        sys.executable, "-u", "run_madvit_stagewise.py", mode,
        "--scenes", ",".join(SCENES),
        "--output-root", a.output_root,
    ]
    if mode == "summary":
        return args
    args.extend([
        "--data-root", a.data_root,
        "--teacher-weights", a.teacher_weights,
        "--device", a.device,
        "--workers", str(a.workers),
        "--cpu-threads", str(a.cpu_threads),
        "--seed", str(a.seed),
        "--history", "12",
        "--stride", "1",
        "--shift", "1",
        "--sample-step", "4",
        "--hidden-dim", "96",
        "--depth", "2",
        "--window", "2",
        "--mask-ratio", "0.1",
        "--temporal-weight", "0.05",
        "--global-loss-weight", "1.0",
        "--freeze-epochs", "3",
        "--joint-epochs", "20",
        "--topk-fraction", "0.1",
        "--patch-weight", "0.1",
        "--global-weight", "0.1",
        "--hard-strength", "2.0",
        "--smooth-strength", "0.5",
        "--mode", "centered",
        "--init-sigma", "4.0",
        "--resume",
    ])
    if a.plan:
        args.append("--dry-run")
    return args


def execute(command: list[str], repo: Path, log_file: Path, env: dict[str, str]) -> int:
    """Stream subprocess stdout/stderr to terminal and a timestamped log."""
    with log_file.open("a", encoding="utf-8") as log:
        log.write("\n[CMD] " + subprocess.list2cmdline(command) + "\n")
        log.flush()
        proc = subprocess.Popen(
            command,
            cwd=repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return proc.wait()
        except KeyboardInterrupt:
            print("\n[INTERRUPTED] Ending current run; re-run the same command to resume.", flush=True)
            # Stagewise has its own resume handler. Give it a chance to exit.
            if proc.poll() is None:
                if os.name == "nt":
                    proc.terminate()
                else:
                    proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=15)
            return 130
        finally:
            if proc.stdout is not None:
                proc.stdout.close()


def check_reports(out: Path, *, require_all: bool) -> bool:
    files = ("summary_7scenes.csv", "mean_metrics.csv", "summary_all.csv")
    absent = [name for name in files if not (out / name).is_file()]
    if absent:
        print(f"[ERROR] Missing report(s): {', '.join(absent)}", file=sys.stderr)
        return False
    with (out / "summary_7scenes.csv").open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    present = {r.get("scene_slug") for r in rows}
    missing = set(SCENES) - present
    if missing:
        msg = "[ERROR]" if require_all else "[WARNING]"
        print(f"{msg} Scenes not present in summary: {', '.join(s for s in SCENES if s in missing)}")
        if require_all:
            return False
    print("\n[RESULTS]", flush=True)
    for row in rows:
        if row.get("scene_slug") in SCENES:
            print(f"  {row.get('scene_slug'):20s}  "
                  f"baseline={row.get('baseline_auc', '')}  "
                  f"final={row.get('learned_gaussian_auc', '')}")
    for name in files:
        print(f"[FILE] {out / name}")
    return True


def main() -> int:
    a = cli_args()
    repo = Path(__file__).resolve().parent
    for expected in (repo / "run_madvit_stagewise.py", repo / "madvit_stagewise" / "pipeline.py"):
        if not expected.is_file():
            print(f"[ERROR] Place this file in the MAD-ViT root; missing: {expected}", file=sys.stderr)
            return 2
    if a.workers < 0 or a.cpu_threads < 1:
        print("[ERROR] --workers must be >=0 and --cpu-threads must be >=1", file=sys.stderr)
        return 2

    mode = "summary" if a.summary else "run"
    out = (repo / a.output_root).resolve()
    if out == repo or repo not in out.parents:
        print("[ERROR] --output-root must be a directory inside the repository, not its root", file=sys.stderr)
        return 2

    log_dir = repo / "runs" / "_stagewise_launch_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    log_file = log_dir / f"bike_selected_7scenes_{stamp}.log"

    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(a.cpu_threads)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("MPLBACKEND", "Agg")

    print("[CONFIG] Scenes: " + ", ".join(SCENES))
    print("[CONFIG] history=12 mask_ratio=0.1 temporal_weight=0.05 hard_strength=2.0")
    print(f"[CONFIG] mode={'plan' if a.plan else mode} device={a.device} workers={a.workers}")
    print(f"[CONFIG] output={out}")
    print(f"[LOG] {log_file}", flush=True)

    exit_code = execute(pipeline_args(a, mode), repo, log_file, env)
    if exit_code != 0:
        print(f"[FAILED] Stagewise returned {exit_code}. Log: {log_file}", file=sys.stderr)
        return exit_code
    if a.plan:
        print("[PLAN COMPLETE] No training or run outputs created. Remove --plan to start.")
        return 0
    if not a.summary:
        # Stagewise already updates the summary after each scene; run once more
        # so the reports are easy to locate at the end of a successful batch.
        print("\n[SUMMARY] Rebuilding seven-scene CSV reports...", flush=True)
        exit_code = execute(pipeline_args(a, "summary"), repo, log_file, env)
        if exit_code != 0:
            print(f"[FAILED] Summary returned {exit_code}. Log: {log_file}", file=sys.stderr)
            return exit_code
    if not check_reports(out, require_all=not a.summary):
        return 1
    print("[FINISHED] Seven-scene run completed. All logs and reports saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
