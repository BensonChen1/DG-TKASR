"""Out-of-core, exact-quantile normal-score calibration for large videos.

Activate with MADVIT_DISK_CALIB=1 after running enable_calibration_disk.py.

Only the temporary storage/statistics backend changes. Frame order, official
frame dataset, StreamingScorer, weights, Top-K and calibration formula remain
unchanged. Original source files below code/ are never edited.
"""
from __future__ import annotations

from contextlib import ExitStack
import gc
import math
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from .common import safe_name, sha256, write_json
from .streaming import StreamingScorer
from .temporal_run import load_temporal


BRANCHES = ('spatial', 'patch', 'global')
PACKER = struct.Struct('<d')
CHUNK = 1_000_000


def _disk_robust_scale(path: Path) -> dict:
    """Same median/IQR/std formula as reporting.robust_scale, using disk storage.

    Exact float64 order statistics (NumPy default linear percentile); std is
    evaluated in two finite float64 passes to bound peak memory. The latter
    may differ from numpy.std in final rounding bits but not in definition.
    """
    size = path.stat().st_size
    if size % PACKER.size:
        raise RuntimeError(f'Corrupted calibration score file: {path}')
    n = size // PACKER.size
    if n == 0:
        raise ValueError('Normal scores are empty; check history length and training videos')

    values = np.memmap(path, dtype='<f8', mode='r+', shape=(n,))
    try:
        total = np.float64(0)
        for start in range(0, n, CHUNK):
            total += np.sum(values[start:start + CHUNK], dtype=np.float64)
        mean = total / n
        ss = np.float64(0)
        for start in range(0, n, CHUNK):
            diff = np.asarray(values[start:start + CHUNK]) - mean
            ss += np.sum(diff * diff, dtype=np.float64)
        std = float(np.sqrt(ss / n))

        # np.percentile(..., method='linear') uses h=(n-1)*q.
        positions = [(n - 1) * q for q in (0.25, 0.50, 0.75)]
        indices = sorted({int(math.floor(p)) for p in positions} |
                         {int(math.ceil(p)) for p in positions})
        # ndarray.partition mutates the memory map directly, without making a
        # full-sized in-memory np.partition() copy.
        values.partition(indices)
        order = {i: float(values[i]) for i in indices}
        def quantile(pos: float) -> float:
            lower, upper = int(math.floor(pos)), int(math.ceil(pos))
            frac = pos - lower
            return float(order[lower] + (order[upper] - order[lower]) * frac)
        q25, median, q75 = (quantile(pos) for pos in positions)
        return {'median': median,
                'scale': max((q75 - q25) / 1.349, 0.1 * std, 1e-8),
                'n': int(n)}
    finally:
        values.flush()
        del values


def normal_calibrate_disk(args):
    """Drop-in replacement of reporting.normal_calibrate, preserving protocol."""
    # Delayed import avoids a circular dependency with reporting.normal_calibrate.
    from .reporting import official_video_dataset

    work = Path(args.out).resolve()
    ctx, meta, baseline_checkpoint, teacher, student, predictor, mean, std, ckpt = load_temporal(
        work, args.device, args.workers)
    settings = ckpt["settings"]
    # The model state_dicts and optimizer state were already loaded into the
    # inference modules. Drop their checkpoint CPU copies for calibration.
    del baseline_checkpoint, ckpt
    gc.collect()
    cal_folder = work / 'calibration'
    cal_folder.mkdir(exist_ok=True)
    output = cal_folder / (safe_name(args.name) + '.json')
    if output.exists():
        raise FileExistsError(f'Calibration already exists: {output}')

    weights = {'patch': args.patch_weight, 'global': args.global_weight}
    for branch in weights:
        enabled = getattr(predictor, f'{branch}_head') is not None
        if not enabled and weights[branch] != 0:
            raise ValueError(f'{branch} branch disabled: its fusion weight must be 0')
        if not math.isfinite(weights[branch]) or weights[branch] < 0:
            raise ValueError('Fusion weights must be finite and non-negative')
    if not 0 < args.topk_fraction <= 1:
        raise ValueError('topk_fraction must be (0,1]')

    enabled = ['spatial'] + [b for b in ('patch', 'global')
                             if getattr(predictor, f'{b}_head') is not None]
    scorer = StreamingScorer(SimpleNamespace(**ctx.namespace), teacher, student,
                             predictor, settings, args.topk_fraction)
    names = []
    with tempfile.TemporaryDirectory(prefix='disk_calib_', dir=cal_folder) as temporary:
        raw_paths = {branch: Path(temporary) / (branch + '.f64') for branch in enabled}
        with ExitStack() as stack:
            handles = {branch: stack.enter_context(open(path, 'wb', buffering=1024*1024))
                       for branch, path in raw_paths.items()}
            try:
                for folder in sorted((ctx.data_root / 'train/frames').iterdir()):
                    if not folder.is_dir():
                        continue
                    names.append(folder.name)
                    # The same upstream Dataset and frame transformation, but
                    # never retain all per-frame scores in a Python list.
                    ds = official_video_dataset(ctx, folder, mean, std)
                    dl = torch.utils.data.DataLoader(ds, batch_size=1,
                                                     shuffle=False, num_workers=0)
                    scorer.reset(folder.name)
                    for index, batch in enumerate(tqdm(dl, desc=f'Frame scores {folder.name}')):
                        frame = batch['standard'][:, 0].to(ctx.device).float()
                        scored = scorer.step(frame, folder.name, index)
                        for branch in enabled:
                            value = scored[branch]
                            if math.isfinite(value):
                                handles[branch].write(PACKER.pack(float(value)))
                    del dl, ds
            finally:
                scorer.close()
        # All files are closed/flushed before opening as memory maps.
        scales = {branch: _disk_robust_scale(raw_paths[branch]) for branch in enabled}

    calibration = {
        'checkpoint_sha256': sha256(work / 'last.pt'),
        'baseline_sha256': meta['student_sha256'],
        'source_hashes': meta['source_hashes'],
        'scales': scales,
        'weights': weights,
        'topk_fraction': args.topk_fraction,
        'normal_training_videos_used_for_scale': names,
        'protocol': 'ALL normal train videos remain available for original MAD-ViT baseline; normal scores only'
    }
    write_json(output, calibration)
    print('CALIBRATION:', str(output))
    return calibration
