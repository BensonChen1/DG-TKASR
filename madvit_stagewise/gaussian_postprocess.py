#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone temporal Gaussian score smoothing for MAD-ViT SSTF experiments.

Post-processes saved per-video score NPZ files from either
  madvit_stagewise.fusion, or madvit_stagewise.hardsmooth.
No teacher/student model, checkpoints, persistence cache or GPU are needed.
The source files are never modified.

Examples:
  python -m madvit_stagewise.gaussian_postprocess selftest
  python -m madvit_stagewise.gaussian_postprocess run \
    --input-root runs/madvit_stagewise/hardsmooth \
    --output-root runs/madvit_stagewise/fixed_gaussian \
    --scenes crossroads,vehicle_roundabout --models joint \
    --score-key four_expert_hardsmooth --sigmas 2,4,8 --modes centered,causal

IMPORTANT: A symmetric/centered kernel uses future frames. Evaluate it only
as an OFFLINE post-processing method. For online/causal inference, use causal.
Do not select hyperparameters by repeatedly tuning on TEST labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

SCENES = (
    'bike',
    'crossroads',
    'highway',
    'railway',
    'vehicle_roundabout',
    'solar_panel',
    'farmland',

    # UCSD Ped2
    'ped2',
    'avenue',
    'uit',
)
SCORE_ORDER = ('four_expert_hardsmooth', 'four_expert', 'four_expert_original', 'fixed')


def gaussian_weights(sigma: float, causal: bool, truncate: float = 3.0) -> np.ndarray:
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f'sigma must be finite and positive, got {sigma!r}')
    radius = max(1, int(math.ceil(truncate * sigma)))
    offsets = np.arange(radius + 1, dtype=np.float64) if causal else np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    return weights / weights.sum()


def smooth_segment(values: np.ndarray, sigma: float, mode: str) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size <= 1:
        return x.copy()
    if not np.isfinite(x).all():
        raise ValueError('Scores contain NaN/Inf')
    if mode == 'centered':
        kernel = gaussian_weights(sigma, causal=False)
        radius = len(kernel) // 2
        # Reflection avoids filling missing observations with zeros at boundaries.
        padded = np.pad(x, (radius, radius), mode='symmetric')
        return np.convolve(padded, kernel, mode='valid')
    if mode == 'causal':
        kernel = gaussian_weights(sigma, causal=True)
        # Only frames <= t contribute; normalize near the video beginning.
        numerator = np.convolve(x, kernel, mode='full')[:len(x)]
        denominator = np.convolve(np.ones(len(x)), kernel, mode='full')[:len(x)]
        return numerator / denominator
    raise ValueError(f'Unknown mode: {mode}')


def smooth_video(scores: np.ndarray, valid: np.ndarray, sigma: float, mode: str,
                 smooth_invalid: bool = False) -> np.ndarray:
    """Smooth each VIDEO separately. Default: preserve invalid temporal frames.

    When valid-only, only contiguous valid runs are smoothed; invalid frames
    are unchanged and no scores leak across invalid regions.
    """
    x = np.asarray(scores, dtype=np.float64).reshape(-1)
    mask = np.asarray(valid, dtype=bool).reshape(-1)
    if x.size != mask.size:
        raise ValueError('Score/valid length mismatch')
    if not np.isfinite(x).all():
        raise ValueError('Scores contain NaN/Inf')
    if smooth_invalid:
        return smooth_segment(x, sigma, mode)
    out = x.copy()
    transitions = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    for start, end in zip(transitions[::2], transitions[1::2]):
        out[start:end] = smooth_segment(x[start:end], sigma, mode)
    return out


def auc_eer(y: np.ndarray, score: np.ndarray) -> tuple[float | None, float | None]:
    y = np.asarray(y, dtype=int).reshape(-1)
    score = np.asarray(score, dtype=float).reshape(-1)
    if len(y) != len(score) or not np.isfinite(score).all():
        raise ValueError('Invalid labels or scores')
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError('Labels must be binary 0/1')
    if np.unique(y).size < 2:
        return None, None
    auc = float(roc_auc_score(y, score))
    fpr, tpr, _ = roc_curve(y, score)
    eer = float(np.interp(0.0, fpr + tpr - 1.0, fpr))
    return auc, eer


def select(names: str, options: tuple[str, ...]) -> list[str]:
    if names == 'all':
        if options is SCENES:
            return [
                s for s in options
                if s not in ('ped2','avenue','uit')
            ]
        return list(options)

    result = [
        v.strip() for v in names.split(',')
        if v.strip()
    ]

    if (
        not result
        or len(result) != len(set(result))
        or any(v not in options for v in result)
    ):
        raise ValueError(
            f'Invalid selection {names!r}; '
            f'valid: {options!r}'
        )

    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def scan_scene_model(source: Path, scene: str, model: str) -> list[Path]:
    files = sorted((source / scene / model / 'scores').glob('*.npz'))
    if not files:
        raise FileNotFoundError(
            f'No score NPZs: {source / scene / model / "scores"}. '
            'First run the corresponding four-expert evaluate stage.')
    return files


def find_score_key(first_file: Path, requested: str) -> str:
    with np.load(first_file, allow_pickle=False) as d:
        if requested == 'auto':
            for key in SCORE_ORDER:
                if key in d.files:
                    return key
            raise ValueError(f'{first_file}: no candidate score key from {SCORE_ORDER}')
        if requested not in d.files:
            raise KeyError(f'{first_file}: {requested!r} not found; available {d.files}')
        return requested


def load_video(path: Path, key: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        for name in ('labels', 'valid', 'spatial', 'fixed', key):
            if name not in d.files:
                raise KeyError(f'{path}: missing {name}; available {d.files}')
        data = {name: np.asarray(d[name]).copy().reshape(-1)
                for name in ('labels', 'valid', 'spatial', 'fixed', key)}
    size = len(data['labels'])
    if any(len(a) != size for a in data.values()):
        raise ValueError(f'{path}: inconsistent arrays')
    if not np.isin(data['labels'], [0, 1]).all():
        raise ValueError(f'{path}: labels must be binary')
    if any(not np.isfinite(data[k]).all() for k in ('spatial', 'fixed', key)):
        raise ValueError(f'{path}: non-finite scores')
    return data


def method_outputs(data: dict, key: str, sigma: float, mode: str,
                   smooth_invalid: bool) -> dict[str, np.ndarray]:
    valid = data['valid'].astype(bool)
    return {
        'spatial': data['spatial'],
        'fixed': data['fixed'],
        'fixed_gaussian': smooth_video(data['fixed'], valid, sigma, mode, smooth_invalid),
        key: data[key],
        f'{key}_gaussian': smooth_video(data[key], valid, sigma, mode, smooth_invalid),
    }


def run_one(source: Path, target: Path, scene: str, model: str,
            score_key: str, sigma: float, mode: str,
            smooth_invalid: bool) -> list[dict]:
    files = scan_scene_model(source, scene, model)
    key = find_score_key(files[0], score_key)
    tag = f'{mode}_sigma_{sigma:g}'.replace('.', 'p')
    out_dir = target / scene / model / tag
    per_video = []
    pooled = {}
    labels_all = []
    for path in files:
        data = load_video(path, key)
        methods = method_outputs(data, key, sigma, mode, smooth_invalid)
        labels = data['labels'].astype(int)
        labels_all.append(labels)
        for method, values in methods.items():
            pooled.setdefault(method, []).append(values)
        pv = {
            'scene_slug': scene, 'model': model, 'video': path.stem,
            'sigma_frames': sigma, 'mode': mode, 'score_key': key,
            'frames': len(labels), 'valid_frames': int(data['valid'].astype(bool).sum()),
        }
        for method, values in methods.items():
            auc, eer = auc_eer(labels, values)
            pv[f'{method}_auc'] = auc
            pv[f'{method}_eer'] = eer
        per_video.append(pv)
        score_path = out_dir / 'scores' / path.name
        score_path.parent.mkdir(parents=True, exist_ok=True)
        # Separate output; never modify the original per-video NPZ files.
        np.savez_compressed(
            score_path, labels=labels, valid=data['valid'],
            spatial=data['spatial'], fixed=data['fixed'],
            fixed_gaussian=methods['fixed_gaussian'],
            original=data[key], gaussian=methods[f'{key}_gaussian'],
        )
    y = np.concatenate(labels_all)
    stats = {method: auc_eer(y, np.concatenate(pieces))
             for method, pieces in pooled.items()}
    baseline_auc, baseline_eer = stats[key]
    fixed_auc, fixed_eer = stats['fixed']
    smoothed_auc, smoothed_eer = stats[f'{key}_gaussian']
    rows = []
    for method, (auc, eer) in stats.items():
        rows.append({
            'scene_slug': scene, 'model': model, 'sigma_frames': sigma,
            'mode': mode, 'score_key': key, 'smooth_invalid': int(smooth_invalid),
            'method': method, 'auc': auc, 'eer': eer,
            'delta_auc_vs_fixed_pp': None if auc is None or fixed_auc is None else 100 * (auc - fixed_auc),
            'delta_eer_vs_fixed_pp': None if eer is None or fixed_eer is None else 100 * (eer - fixed_eer),
            'n_frames': len(y), 'n_videos': len(files),
        })
    write_csv(out_dir / 'per_video.csv', per_video)
    write_csv(out_dir / 'comparison.csv', rows)
    write_json(out_dir / 'metrics.json', {
        'source_dir': str(source / scene / model / 'scores'),
        'mode': mode, 'sigma_frames': sigma, 'score_key': key,
        'smooth_invalid': smooth_invalid,
        'metrics': {k: {'auc': a, 'eer': e} for k, (a, e) in stats.items()},
        'note': 'Gaussian scores are computed separately per video; labels are only used for metrics, not smoothing.'
    })
    print(f'[EVALUATED] {scene:21s} {model:6s} {mode:8s} sigma={sigma:g} '
          f'gate={baseline_auc:.5f} gaussian={smoothed_auc:.5f} '
          f'delta={100*(smoothed_auc-baseline_auc):+.4f} pp; '
          f'fixed={fixed_auc:.5f}; fixed_gaussian={stats["fixed_gaussian"][0]:.5f}')
    return rows


def selftest() -> None:
    x = np.ones(20)
    mask = np.ones(20, dtype=bool)
    for mode in ('centered', 'causal'):
        sm = smooth_video(x, mask, 2.0, mode)
        assert np.allclose(sm, x, atol=1e-12), (mode, sm)
    x = np.zeros(25)
    x[10] = 1
    assert smooth_video(x, valid=np.ones(25, bool), sigma=2, mode='causal')[9] == 0
    c = smooth_video(x, np.ones(25, bool), 2, 'centered')
    assert c[9] > 0 and c[11] > 0 and np.isclose(c[9], c[11])
    mask = np.r_[np.zeros(8, bool), np.ones(17, bool)]
    sm = smooth_video(x, mask, 2, 'centered')
    assert np.array_equal(sm[:8], x[:8])
    y = np.r_[np.zeros(20, dtype=int), np.ones(20, dtype=int)]
    auc, eer = auc_eer(y, np.linspace(0, 1, len(y)))
    assert np.isclose(auc, 1.0) and np.isclose(eer, 0.0)
    print('[SELFTEST OK] symmetric/causal filtering, boundaries, validity, AUC/EER')


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description='Independent Gaussian temporal smoothing on saved four-expert scores')
    parser.add_argument('command', choices=['run', 'selftest'])
    parser.add_argument('--input-root', type=Path, default=Path('runs/madvit_stagewise/hardsmooth'))
    parser.add_argument('--output-root', type=Path, default=Path('runs/madvit_stagewise/fixed_gaussian'))
    parser.add_argument('--scenes', default='all')
    parser.add_argument('--models', default='joint')
    parser.add_argument('--score-key', default='auto')
    parser.add_argument('--sigmas', default='2,4,8', help='Comma-separated Gaussian sigmas in FRAMES')
    parser.add_argument('--modes', default='centered', help='centered, causal or centered,causal')
    parser.add_argument('--smooth-invalid', action='store_true', help='Include temporal warmup/invalid frames; OFF by default')
    args = parser.parse_args(argv)
    if args.command == 'selftest':
        selftest()
        return
    source = args.input_root.resolve()
    target = args.output_root.resolve()
    if source == target or source in target.parents or target in source.parents:
        parser.error('Output must be in a separate directory, not nested inside input or vice versa')
    scenes = select(args.scenes, SCENES)
    models = select(args.models, ('joint', 'frozen'))
    modes = select(args.modes, ('centered', 'causal'))
    try:
        sigmas = [float(v.strip()) for v in args.sigmas.split(',') if v.strip()]
    except ValueError as e:
        parser.error(str(e))
    if not sigmas or any(not np.isfinite(v) or v <= 0 for v in sigmas) or len(set(sigmas)) != len(sigmas):
        parser.error('Sigmas must be unique, finite, positive numbers')
    if args.scenes == 'all':
        scenes = [s for s in scenes if any((source / s / m / 'scores').is_dir() for m in models)]
        if not scenes:
            parser.error(f'No scene folders with scores under {source}')
    all_rows = []
    for scene in scenes:
        for model in models:
            if args.models == 'all' and not (source / scene / model / 'scores').is_dir():
                continue
            for mode in modes:
                for sigma in sigmas:
                    all_rows.extend(run_one(source, target, scene, model, args.score_key,
                                            sigma, mode, args.smooth_invalid))
    write_csv(target / 'summary_all.csv', all_rows)
    groups = sorted(set((r['model'],r['mode'],r['sigma_frames'],r['method']) for r in all_rows))
    means = []
    for model, mode, sigma, method in groups:
        rows = [r for r in all_rows if (r['model'],r['mode'],r['sigma_frames'],r['method']) ==
                (model,mode,sigma,method) and r['auc'] is not None]
        means.append({
            'model':model,'mode':mode,'sigma_frames':sigma,'method':method,
            'n_scenes':len(rows),
            'macro_scene_auc':float(np.mean([r['auc'] for r in rows])),
            'macro_scene_eer':float(np.mean([r['eer'] for r in rows])),
        })
    write_csv(target / 'mean_metrics.csv', means)
    print(f'[COMPLETE] {len(all_rows)} metric rows, outputs saved at: {target}')
    print('NOTE: Treat multi-sigma TEST results as exploratory; select sigma using independent validation data.')


if __name__ == '__main__':
    main()
