#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Selective Spatio-Temporal Fusion (SSTF) for MAD-ViT Faithful v2.

Standalone, source-preserving 4-expert gate with *real image-level* synthetic
anomalies. No changes to original MAD-ViT, Faithful v2, or their checkpoints.

Stages
------
prepare  : load FROZEN joint/frozen checkpoints, create normal/pseudo pairs
           from original TRAIN videos, forward BOTH through StreamingScorer,
           and save gate-only training/holdout examples. Model inference is
           required (GPU recommended; CPU is allowed).
train    : CPU train a tiny four-expert gate on the prepared pairs. No test
           labels, no student/ST-RWKV optimization, no images or GPU needed.
evaluate : CPU evaluate the gate on existing evaluation/test/*.npz and
           score_cache/SCENE/MODEL/test_persistence/*.npz. Test labels are ONLY
           read here, after all model selection has finished.
run      : prepare -> train -> evaluate, for the requested scenes/models.
selftest : test math, source parity and gate training on a synthetic fixture.

Example:
  python -m madvit_stagewise.fusion selftest
  python -m madvit_stagewise.fusion prepare --scenes bike --models joint --device cuda:0
  python -m madvit_stagewise.fusion train --scenes bike --models joint
  python -m madvit_stagewise.fusion evaluate --scenes bike --models joint --device cpu

WARNING: Pseudo anomalies are proxy supervision, NOT real anomalies; test AUC
must NOT be used to change pseudo anomaly rules/hyperparameters and then cited
as independent validation. Prefer fresh validation data / multiple seeds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

VERSION = 'selective_st_fusion_v1.0'
SCENES = {
    'bike': 'Bike Roundabout',
    'crossroads': 'Crossroads',
    'highway': 'Highway',
    'railway': 'Railway Inspection',
    'vehicle_roundabout': 'Vehicle Roundabout',
    'solar_panel': 'Solar Panel Inspection',
    'farmland': 'Farmland Inspection',

    # UCSD Ped2
    'ped2': 'UCSDped2',
    'avenue': 'avenue',
    "uit":"UIT-ADrone",
}
MODELS = {'joint': 'tsd_joint', 'frozen': 'tsd_frozen'}
SCORE_KEYS = ('spatial', 'patch', 'global')
PERSIST_KEYS = ('patch_persistence', 'global_persistence')
PSEUDO_TYPES = ('local_appearance', 'local_temporal', 'global_jump', 'camera_jitter')
FEATURE_NAMES = (
    'z_spatial', 'z_patch', 'z_global',
    'log_patch_error', 'log_global_error',
    'log_patch_persistence', 'log_global_persistence',
    'patch_relative_quality', 'global_relative_quality',
    'patch_minus_spatial', 'global_minus_spatial', 'patch_minus_global',
    'spatial_short_trend', 'patch_short_trend', 'global_short_trend',
)


def info(msg: str) -> None:
    print(msg, flush=True)


def read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding='utf-8'))


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.partial')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(p)


def write_csv(p: Path, rows: list[dict]) -> None:
    if not rows:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for row in rows for k in row))
    tmp = p.with_name(p.name + '.partial')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def save_npz(p: Path, **arrays) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.partial.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p)


def load_npz(p: Path, required: tuple[str, ...]) -> dict[str, np.ndarray]:
    if not p.is_file():
        raise FileNotFoundError(p)
    with np.load(p, allow_pickle=False) as f:
        missing = set(required) - set(f.files)
        if missing:
            raise ValueError(f'{p}: missing {sorted(missing)}')
        out = {k: np.asarray(f[k]).copy() for k in required}
    return out


def hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(2 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def selected(s: str, options: dict) -> list[str]:
    if s.lower() == 'all':
        if options is SCENES:
            return [
                key for key in options
                if key not in ('ped2','avenue','uit')
            ]
        return list(options)

    values = [
        x.strip() for x in s.split(',')
        if x.strip()
    ]

    if (
        not values
        or len(values) != len(set(values))
        or set(values) - set(options)
    ):
        raise ValueError(
            f'Invalid selection {s}; '
            f'choices are {list(options)} or all'
        )

    return values


def pooled_auc_eer(y, scores) -> tuple[float | None, float | None]:
    y, scores = np.asarray(y, dtype=int).reshape(-1), np.asarray(scores, float).reshape(-1)
    if len(y) != len(scores) or not np.isin(y, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError('Invalid labels/score lengths or NaN/Inf')
    if len(np.unique(y)) < 2:
        return None, None
    auc = float(roc_auc_score(y, scores))
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    eer = float(np.interp(0., fpr + tpr - 1., fpr))
    return auc, eer


def robust_normalizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    median = np.median(x, axis=0)
    q25, q75 = np.percentile(x, [25, 75], axis=0)
    scale = np.maximum((q75-q25)/1.349, np.maximum(.1 * np.std(x, axis=0), 1e-4))
    return median, scale


def normalize_gate_features(x: np.ndarray, med: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.clip((x - med) / scale, -8., 8.).astype(np.float32)


def scaled_scores(raw: dict, cal: dict) -> dict[str, np.ndarray]:
    valid = np.asarray(raw['valid'], bool).reshape(-1)
    n = len(valid)
    scales = cal['scales']
    out = {}
    for k in SCORE_KEYS:
        a = np.asarray(raw[k], float).reshape(-1)
        if len(a) != n:
            raise ValueError(f'Wrong length of {k}')
        if k not in scales:
            raise ValueError(f'Missing normal calibration for {k}')
        med, scale = float(scales[k]['median']), float(scales[k]['scale'])
        if not np.isfinite(med) or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'Invalid calibration of {k}')
        good = np.isfinite(a) if k == 'spatial' else (valid & np.isfinite(a))
        if k == 'spatial' and not good.all():
            raise ValueError('Spatial score nonfinite')
        if k != 'spatial' and not np.all(np.isfinite(a[valid])):
            raise ValueError(f'Temporal {k} missing on valid frames')
        z = np.zeros(n, np.float64)
        z[good] = (a[good] - med) / scale
        out[k] = z
    return out


def build_features(raw: dict, cal: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal descriptors, using current/past only and resetting for each video."""
    z = scaled_scores(raw, cal)
    valid = np.asarray(raw['valid'], bool).reshape(-1)
    n = len(valid)
    a = {}
    for k in SCORE_KEYS + PERSIST_KEYS:
        v = np.asarray(raw[k], float).reshape(-1)
        if len(v) != n:
            raise ValueError(f'{k}: length mismatch')
        if k in PERSIST_KEYS and np.any(valid & (~np.isfinite(v) | (v < 0))):
            raise ValueError(f'{k}: invalid persistence score')
        a[k] = np.where(valid if k != 'spatial' else np.isfinite(v), v, 0.)
    logp = np.log1p(np.maximum(a['patch'], 0.))
    logg = np.log1p(np.maximum(a['global'], 0.))
    logpp = np.log1p(np.maximum(a['patch_persistence'], 0.))
    logpg = np.log1p(np.maximum(a['global_persistence'], 0.))
    # Keep the exact same fixed epsilon across normal/pseudo/test sequences.
    eps = 1e-8
    qp = np.log((a['patch_persistence'] + eps) / (a['patch'] + eps))
    qg = np.log((a['global_persistence'] + eps) / (a['global'] + eps))
    qp[~valid] = qg[~valid] = 0.
    # Short 4-valid-frame average (not an infinite-horizon EMA), causal.
    trends = []
    for key in SCORE_KEYS:
        v = z[key]
        delta = np.zeros(n, float)
        history = []
        for t in range(n):
            if not valid[t]:
                history.clear()
                continue
            history.append(float(v[t]))
            history = history[-4:]
            delta[t] = v[t] - np.mean(history)
        trends.append(delta)
    vals = np.column_stack((
        z['spatial'], z['patch'], z['global'],
        logp, logg, logpp, logpg,
        qp, qg,
        z['patch'] - z['spatial'], z['global'] - z['spatial'], z['patch'] - z['global'],
        *trends,
    ))
    vals[~valid] = 0.
    if not np.isfinite(vals).all():
        raise ValueError('Non-finite gate features')
    scores = np.column_stack((z['spatial'], z['patch'], z['global']))
    # Keep original f64 normal-score precision for strict Faithful v2 parity.
    return vals.astype(np.float32), scores.astype(np.float64), valid


def fixed_fusion(z: np.ndarray, bp: float, bg: float, valid: np.ndarray) -> np.ndarray:
    return z[:, 0] + np.asarray(valid, float) * (bp * z[:, 1] + bg * z[:, 2])


class FourExpertGate(nn.Module):
    """Experts S, S+P, S+G and S+P+G, initialized to original fixed fusion."""
    def __init__(self, d: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor, z: torch.Tensor, bp: float, bg: float):
        alpha = self.net(features).softmax(-1)
        # Uniform attention -> w_patch=bp, w_global=bg (exact fixed-score parity).
        wp = (2 * bp) * (alpha[:, 1] + alpha[:, 3])
        wg = (2 * bg) * (alpha[:, 2] + alpha[:, 3])
        score = z[:, 0] + wp * z[:, 1] + wg * z[:, 2]
        return score, alpha, wp, wg


def _translate_reflect(frame: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Small image translation with reflected borders (never wrap edges)."""
    pad = max(abs(dy), abs(dx)) + 1
    padded = F.pad(frame.unsqueeze(0), (pad, pad, pad, pad), mode='reflect')[0]
    h, w = frame.shape[-2:]
    return padded[:, pad-dy:pad-dy+h, pad-dx:pad-dx+w]


def augment_frames(original: torch.Tensor, kind: str, rng: np.random.Generator,
                   changed: int = 3) -> torch.Tensor:
    """Image-space pseudo anomaly, applied to FINAL frames of a normal clip.

    The frozen full model, not an altered anomaly SCORE, evaluates this clip.
    Inputs are already normalized images from the original official loader.
    """
    clip = original.clone()
    n, c, h, w = clip.shape
    k = min(max(1, changed), n - 1)
    begin = n - k
    ps = max(8, int(min(h, w) * rng.uniform(.09, .23)))
    ps = min(ps, h//3, w//3)
    y = int(rng.integers(0, h-ps))
    x = int(rng.integers(0, w-ps))
    if kind == 'local_appearance':
        yy = int(rng.integers(0, h-ps))
        xx = int(rng.integers(0, w-ps))
        for t in range(begin, n):
            # Swap coherent normal-region content, with modest local contrast.
            src = original[max(0, t - 2), :, yy:yy+ps, xx:xx+ps]
            clip[t, :, y:y+ps, x:x+ps] = src * float(rng.uniform(.75, 1.25))
    elif kind == 'local_temporal':
        for j, t in enumerate(range(begin, n)):
            sy = int(np.clip(y + (2 * ((-1)**j)), 0, h-ps))
            sx = int(np.clip(x + (3 * ((-1)**(j+1))), 0, w-ps))
            ref_t = max(0, begin - int(rng.integers(2, min(7, begin+1)))) if begin > 2 else 0
            clip[t, :, y:y+ps, x:x+ps] = original[ref_t, :, sy:sy+ps, sx:sx+ps]
    elif kind == 'global_jump':
        ref_t = max(0, begin - int(rng.integers(2, min(8, begin+1)))) if begin > 2 else 0
        for j, t in enumerate(range(begin, n)):
            # An abrupt splice to another normal instant; no future frames used.
            clip[t] = original[min(ref_t + j, begin-1)]
            # Mild translation avoids a no-op in nearly static aerial scenes.
            clip[t] = _translate_reflect(clip[t], 2+j, -3-j)
    elif kind == 'camera_jitter':
        for j, t in enumerate(range(begin, n)):
            dx = (2 + int(rng.integers(1, 5))) * (1 if j % 2 else -1)
            dy = (2 + int(rng.integers(1, 5))) * (-1 if j % 2 else 1)
            clip[t] = _translate_reflect(original[t], dy, dx)
    else:
        raise ValueError(f'Unknown pseudo type: {kind}')
    if torch.equal(clip, original):
        raise ValueError('Pseudo augmentation produced no pixel change')
    return clip


def score_clip(scorer, frames: torch.Tensor, device, name: str) -> dict:
    scorer.reset(name)
    records = []
    for t, frame in enumerate(frames):
        res = scorer.step(frame.unsqueeze(0).to(device=device, dtype=torch.float32), name, t)
        records.append(res)
    keys = SCORE_KEYS + PERSIST_KEYS + ('valid',)
    out = {k: np.asarray([r[k] for r in records], dtype=bool if k == 'valid' else np.float64)
           for k in keys}
    return out


def official_frames_slice(dataset, start: int, count: int) -> torch.Tensor:
    """Read index from Faithful's ORIGINAL frame dataset; no custom transforms."""
    frames = []
    for index in range(start, start + count):
        item = dataset[index]['standard']
        if not isinstance(item, torch.Tensor):
            item = torch.as_tensor(item)
        if item.ndim == 4 and item.shape[0] == 1:
            item = item[0]
        if item.ndim != 3 or item.shape[0] != 3:
            raise ValueError(f'Unexpected official dataset frame shape: {tuple(item.shape)}')
        frames.append(item.detach().float())
    return torch.stack(frames)


def split_normal_videos(folder_root: Path, length: int, gap: int) -> tuple[list, list, dict]:
    """Avoid val/train frame overlap; hold out last entire video when possible."""
    # Never inspect any TEST video here.
    folders = sorted(p for p in folder_root.iterdir() if p.is_dir())
    if not folders:
        raise ValueError(f'No normal train videos under {folder_root}')
    eligible = []
    for p in folders:
        # lightweight length check: dataset constructed by the original loader
        eligible.append(p)
    if len(eligible) >= 2:
        return eligible[:-1], [eligible[-1]], {'type': 'hold_out_last_normal_video', 'val_video': eligible[-1].name}
    return eligible, eligible, {'type': 'nonoverlapping_temporal_blocks_with_gap', 'gap_frames': gap}


def make_pair_starts(dataset, clip_len: int, fold: str, split_meta: dict, gap: int) -> np.ndarray:
    max_start = len(dataset) - clip_len
    if max_start < 0:
        return np.zeros(0, np.int64)
    if split_meta['type'] == 'hold_out_last_normal_video':
        return np.arange(max_start + 1, dtype=np.int64)
    # Separate by entire clip duration + explicit gap to prohibit overlap.
    boundary = int(len(dataset) * .8)
    if fold == 'train':
        high = boundary - gap - clip_len
        return np.arange(max(0, high + 1), dtype=np.int64)
    low = boundary + gap
    return np.arange(low, max_start + 1, dtype=np.int64)


def scene_paths(args, scene: str, model: str):
    model_dir = args.input_root / scene / MODELS[model]
    dst = args.output_dir / scene / model
    cached = args.cache_root / scene / model
    return model_dir, dst, cached


def source_details(args, scene: str, model: str) -> tuple[dict, dict]:
    model_dir, _, cached = scene_paths(args, scene, model)
    ckpt = model_dir / 'last.pt'
    normal_cal = model_dir / 'calibration' / (args.calibration + '.json')
    eval_summary = model_dir / 'evaluation' / args.tag / 'summary.json'
    for p in (ckpt, normal_cal, eval_summary):
        if not p.is_file():
            raise FileNotFoundError(p)
    cal = read_json(normal_cal)
    chk_hash, cal_hash = hash_file(ckpt), hash_file(normal_cal)
    if cal['checkpoint_sha256'] != chk_hash:
        raise ValueError(f'Checkpoint does not match calibration: {model_dir}')
    source_file = cached / 'source.json'
    if source_file.exists():
        cache_source = read_json(source_file)
        if (cache_source.get('checkpoint_sha256') != chk_hash or
                cache_source.get('normal_calibration_sha256') != cal_hash):
            raise ValueError('Persistence cache belongs to another checkpoint/calibration')
    details = {
        'version': VERSION, 'scene': scene, 'model': model,
        'model_dir': str(model_dir.resolve()),
        'checkpoint_sha256': chk_hash, 'calibration_sha256': cal_hash,
        'eval_summary_sha256': hash_file(eval_summary),
        'tag': args.tag, 'calibration': args.calibration,
    }
    if not {'spatial','patch','global'}.issubset(cal['scales']):
        raise ValueError('Four-expert gate needs all 3 score branches')
    return details, cal


def enforce_source(dst: Path, details: dict, *, resume: bool) -> None:
    target = dst / 'source.json'
    if target.exists():
        if read_json(target) != details:
            raise ValueError('Output belongs to a different checkpoint or experiment; choose new --output-dir')
        # Matching source.json is shared by prepare/train/evaluate, including
        # successive stages of a single `run` invocation. Stage-specific
        # marker checks below enforce --resume on repeated work.
    else:
        if dst.exists() and any(dst.iterdir()):
            raise RuntimeError(f'Nonempty output without source.json: {dst}')
        dst.mkdir(parents=True, exist_ok=True)
        write_json(target, details)


def prepare_one(args, scene: str, model: str) -> None:
    model_dir, dst, _ = scene_paths(args, scene, model)
    source, cal = source_details(args, scene, model)
    # Repair deleted persistence caches before preparing pairs. Matching complete
    # caches are verified without loading the large image models.
    from .score_cache import ensure_score_cache
    ensure_score_cache(args, scene, model, need_normal=True, need_test=True)
    src_file = dst / 'source.json'
    # Write provenance only AFTER validating all preparation prerequisites.
    from .temporal_run import load_temporal
    from .streaming import StreamingScorer
    from .reporting import official_video_dataset
    from types import SimpleNamespace
    ctx, _, _, teacher, student, predictor, mean, std, ckpt = load_temporal(model_dir, args.device, 0)
    if ckpt['settings']['branches'] != 'both':
        raise ValueError('This gate currently requires both temporal branches')
    span = (int(ckpt['settings']['history']) - 1) * int(ckpt['settings']['stride']) + 1
    clip_len = span + int(ckpt['settings']['shift']) + args.extra_valid - 1
    folders_train, folders_val, split_meta = split_normal_videos(ctx.data_root / 'train' / 'frames',
                                                                  clip_len, args.split_gap)
    split_meta['clip_len'] = clip_len
    split_meta['train_videos'] = [x.name for x in folders_train]
    split_meta['val_videos'] = [x.name for x in folders_val]
    meta = {**source, 'prepare': {'seed': args.seed, 'train_pairs': args.train_pairs,
                                'val_pairs': args.val_pairs, 'extra_valid': args.extra_valid,
                                'changed_frames': args.changed_frames,
                                'split_gap': args.split_gap, 'pseudo_types': list(PSEUDO_TYPES),
                                'split': split_meta}}
    prep_marker = dst / 'prepare.json'
    if prep_marker.exists():
        if read_json(prep_marker) != meta:
            raise RuntimeError('Prepare configuration changed; use a separate output directory')
        for part in ('train', 'val'):
            if not (dst / 'pairs' / f'{part}.npz').is_file():
                raise RuntimeError('Incomplete prepare output; use a new output directory')
        if args.resume:
            info(f'[SKIP PREPARE] {scene}/{model}')
            return
        raise FileExistsError(prep_marker)
    enforce_source(dst, source, resume=args.resume)
    scorer = StreamingScorer(SimpleNamespace(**ctx.namespace), teacher, student, predictor,
                             ckpt['settings'], float(cal['topk_fraction']))
    rng = np.random.default_rng(args.seed + 1000 * list(SCENES).index(scene) + (0 if model == 'joint' else 1))
    def one_fold(fold: str, folders: list[Path], n_pairs: int) -> dict:
        candidates = []
        for folder in folders:
            ds = official_video_dataset(ctx, folder, mean, std)
            starts = make_pair_starts(ds, clip_len, fold, split_meta, args.split_gap)
            if len(starts) > 0:
                candidates.append((folder.name, ds, starts))
        if not candidates:
            raise RuntimeError(f'No {fold} clips for {scene}/{model}; check scene length / split_gap')
        rows = {'X_normal': [], 'X_pseudo': [], 'z_normal': [], 'z_pseudo': [],
                'video': [], 'kind': [], 'start': []}
        for i in range(n_pairs):
            video, ds, starts = candidates[int(rng.integers(len(candidates)))]
            start = int(starts[int(rng.integers(len(starts)))])
            frames = official_frames_slice(ds, start, clip_len)
            kind = PSEUDO_TYPES[i % len(PSEUDO_TYPES)]
            synthetic = augment_frames(frames, kind, rng, args.changed_frames)
            with torch.inference_mode():
                normal = score_clip(scorer, frames, ctx.device, f'{video}-{fold}-{i}-N')
                abnormal = score_clip(scorer, synthetic, ctx.device, f'{video}-{fold}-{i}-A')
            Xn, zn, vn = build_features(normal, cal)
            Xa, za, va = build_features(abnormal, cal)
            eligible = np.flatnonzero(vn & va)
            if not len(eligible):
                raise RuntimeError('No matching valid temporal score in generated pair')
            t = int(eligible[-1])  # no future frames to label this step
            rows['X_normal'].append(Xn[t]); rows['X_pseudo'].append(Xa[t])
            rows['z_normal'].append(zn[t]); rows['z_pseudo'].append(za[t])
            rows['video'].append(video); rows['kind'].append(kind); rows['start'].append(start)
            if (i + 1) % max(1, n_pairs // 5) == 0 or i == 0:
                info(f'  [{fold} {i+1}/{n_pairs}] {scene}/{model} {video} {kind}')
        return {
            'X_normal': np.stack(rows['X_normal']).astype(np.float32),
            'X_pseudo': np.stack(rows['X_pseudo']).astype(np.float32),
            'z_normal': np.stack(rows['z_normal']).astype(np.float32),
            'z_pseudo': np.stack(rows['z_pseudo']).astype(np.float32),
            'video': np.asarray(rows['video'], dtype='U128'),
            'kind': np.asarray(rows['kind'], dtype='U32'),
            'start': np.asarray(rows['start'], dtype=np.int64),
        }
    try:
        train = one_fold('train', folders_train, args.train_pairs)
        val = one_fold('val', folders_val, args.val_pairs)
    finally:
        scorer.close()
    save_npz(dst / 'pairs' / 'train.npz', **train)
    save_npz(dst / 'pairs' / 'val.npz', **val)
    write_json(prep_marker, meta)  # completion marker LAST
    info(f'[PREPARED] {scene}/{model}: train={len(train["start"])} val={len(val["start"])}; {split_meta["type"]}')


def data_tensors(a: dict, med: np.ndarray, scale: np.ndarray):
    Xn = torch.from_numpy(normalize_gate_features(a['X_normal'], med, scale))
    Xa = torch.from_numpy(normalize_gate_features(a['X_pseudo'], med, scale))
    zn = torch.from_numpy(np.asarray(a['z_normal'], np.float32))
    za = torch.from_numpy(np.asarray(a['z_pseudo'], np.float32))
    return Xn, Xa, zn, za


def gate_loss(net, data, bp, bg, args) -> tuple[torch.Tensor, dict]:
    Xn, Xa, zn, za = data
    sn, _, wpn, wgn = net(Xn, zn, bp, bg)
    sa, _, wpa, wga = net(Xa, za, bp, bg)
    fn = zn[:, 0] + bp * zn[:, 1] + bg * zn[:, 2]
    fa = za[:, 0] + bp * za[:, 1] + bg * za[:, 2]
    rank_gap = sa - sn
    fixed_gap = fa - fn
    # (1) discriminate REAL model response to a synthetically perturbed clip;
    # (2) improve ranking margin relative to the original fixed mixture;
    # (3) avoid inflating scores on difficult NORMAL motion frames;
    # (4) avoid gratuitous score changes around the known starting solution.
    temp = args.temperature
    rank = (temp * F.softplus((args.margin - rank_gap) / temp)).mean()
    gain = (temp * F.softplus((fixed_gap - rank_gap) / temp)).mean()
    normal = F.relu(sn - fn).mean()
    anchor = (((wpn-bp)**2 + (wgn-bg)**2 +
               (wpa-bp)**2 + (wga-bg)**2) / max((bp + bg)**2, 1e-6)).mean()
    loss = rank + args.gain_strength * gain + args.normal_strength * normal + args.anchor_strength * anchor
    return loss, {'ranking': float(rank.detach()), 'gain': float(gain.detach()),
                  'normal': float(normal.detach()), 'anchor': float(anchor.detach()),
                  'fixed_margin': float(fixed_gap.mean().detach()),
                  'gate_margin': float(rank_gap.mean().detach())}


def save_net(path: Path, net: FourExpertGate) -> None:
    save_npz(path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})


def load_net(path: Path, d: int, hidden: int) -> FourExpertGate:
    net = FourExpertGate(d, hidden)
    names = tuple(net.state_dict().keys())
    weights = load_npz(path, names)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()}, strict=True)
    return net.eval()


def train_one(args, scene: str, model: str) -> None:
    _, dst, _ = scene_paths(args, scene, model)
    details, cal = source_details(args, scene, model)
    enforce_source(dst, details, resume=args.resume)
    preparation = dst / 'prepare.json'
    if not preparation.is_file():
        raise FileNotFoundError(f'Run prepare first: {preparation}')
    manifest = read_json(preparation)
    if {k: manifest[k] for k in details} != details:
        raise ValueError('Prepared pairs belong to a different source checkpoint')
    trainf, valf = dst/'pairs/train.npz', dst/'pairs/val.npz'
    fields = ('X_normal','X_pseudo','z_normal','z_pseudo','video','kind','start')
    train, val = load_npz(trainf, fields), load_npz(valf, fields)
    if len(train['start']) < 8 or len(val['start']) < 4:
        raise ValueError('Too few pairs to train/validate gate')
    train_config = {'version': VERSION, 'source': details,
                    'prepare_sha256': hash_file(preparation),
                    'pair_sha256': {'train': hash_file(trainf), 'val': hash_file(valf)},
                    'parameters': {key: getattr(args,key) for key in (
                        'hidden', 'epochs', 'patience','batch_size','lr','weight_decay',
                        'margin','temperature','gain_strength','normal_strength',
                        'anchor_strength','seed','cpu_threads')}}
    gate_file, train_file = dst/'gate.npz', dst/'train_report.json'
    if gate_file.is_file() or train_file.is_file():
        if args.resume and gate_file.is_file() and train_file.is_file() and read_json(train_file).get('config') == train_config:
            info(f'[SKIP TRAIN] {scene}/{model}')
            return
        raise FileExistsError(f'Existing gate training results at {dst}; use a new --output-dir')
    # Normalization FIT ONLY ON NORMAL TRAIN PAIRS; pseudo, validation and TEST excluded.
    med, scale = robust_normalizer(np.asarray(train['X_normal'], float))
    d = len(FEATURE_NAMES)
    if train['X_normal'].shape[1] != d:
        raise ValueError('Feature dimension mismatch')
    train_data = data_tensors(train, med, scale)
    val_data = data_tensors(val, med, scale)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    net = FourExpertGate(d, args.hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    bp, bg = float(cal['weights']['patch']), float(cal['weights']['global'])
    if bp <= 0 or bg <= 0:
        raise ValueError('Four experts need positive original patch/global weights')
    history, best_loss, best_state, best_epoch, stale = [], math.inf, None, 0, 0
    n = len(train['start'])
    for epoch in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(n)
        tally = 0.
        for idx in perm.split(args.batch_size):
            batch = tuple(t[idx] for t in train_data)
            loss, _ = gate_loss(net, batch, bp, bg, args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tally += float(loss.detach()) * len(idx)
        net.eval()
        with torch.no_grad():
            va_loss, va_parts = gate_loss(net, val_data, bp, bg, args)
        score = float(va_loss.detach())
        history.append({'epoch': epoch, 'train_loss': tally/n, 'holdout_loss': score, **va_parts})
        if score < best_loss - 1e-6:
            best_loss, best_epoch, stale = score, epoch, 0
            best_state = {k:v.detach().clone() for k,v in net.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale == 0:
            info(f'  [gate {scene}/{model}] epoch={epoch} train={tally/n:.5f} val={score:.5f} best={best_loss:.5f}')
        if stale >= args.patience:
            break
    net.load_state_dict(best_state)
    save_net(gate_file, net)
    write_json(dst/'normalizer.json', {'feature_names': list(FEATURE_NAMES),
                'median': med.tolist(), 'scale': scale.tolist()})
    with torch.no_grad():
        _, _, wp, wg = net(val_data[0], val_data[2], bp, bg)
    write_json(train_file, {'config':train_config, 'best_epoch':best_epoch,
                'best_val_loss':best_loss,'history':history,
                'val_patch_weight': float(wp.mean()), 'val_global_weight':float(wg.mean()),
                'val_pseudo_classes': dict(Counter(val['kind'].tolist())),
                'note': 'gate selected on held-out NORMAL-origin synthetic pairs; no TEST usage'})
    info(f'[TRAINED] {scene}/{model}: best_epoch={best_epoch} holdout_loss={best_loss:.6f}')


@torch.no_grad()
def predict_gate(net: FourExpertGate, X: np.ndarray, Z: np.ndarray,
                 valid: np.ndarray, med: np.ndarray, scale: np.ndarray,
                 bp: float, bg: float, batch: int = 8192):
    x = normalize_gate_features(X, med, scale)
    scores, probs, wp, wg = [], [], [], []
    for start in range(0, len(X), batch):
        stop = start + batch
        z = torch.from_numpy(Z[start:stop].astype(np.float32))
        pred, a, p, g = net(torch.from_numpy(x[start:stop]), z, bp, bg)
        scores.append(pred.numpy().astype(np.float64))
        probs.append(a.numpy().astype(np.float64))
        wp.append(p.numpy().astype(np.float64))
        wg.append(g.numpy().astype(np.float64))
    if not scores:
        raise ValueError('Empty evaluation video')
    score, alphas, wp, wg = map(np.concatenate, (scores, probs, wp, wg))
    fixed = fixed_fusion(Z, bp, bg, valid)
    score[~valid] = fixed[~valid]
    wp[~valid] = wg[~valid] = 0.
    alphas[~valid] = np.array([1.,0.,0.,0.])
    return score, alphas, wp, wg


def evaluate_one(args, scene: str, model: str) -> list[dict]:
    from .score_cache import ensure_score_cache
    ensure_score_cache(args, scene, model, need_normal=False, need_test=True)
    model_dir, dst, cache = scene_paths(args, scene, model)
    details, cal = source_details(args, scene, model)
    enforce_source(dst, details, resume=args.resume)
    gatefile = dst/'gate.npz'
    normfile = dst/'normalizer.json'
    trainfile = dst/'train_report.json'
    for p in (gatefile, normfile, trainfile):
        if not p.is_file():
            raise FileNotFoundError(f'Run train first: {p}')
    norm = read_json(normfile)
    if norm['feature_names'] != list(FEATURE_NAMES):
        raise ValueError('Gate features changed; use matching script version')
    med = np.asarray(norm['median'], float)
    scale = np.asarray(norm['scale'], float)
    trained = read_json(trainfile)
    # Evaluation may use fresh CLI args; architecture comes from the trained gate.
    net = load_net(gatefile, len(FEATURE_NAMES), int(trained['config']['parameters']['hidden']))
    bp, bg = float(cal['weights']['patch']), float(cal['weights']['global'])
    test_files = sorted((model_dir/'evaluation'/args.tag).glob('*.npz'))
    if not test_files:
        raise FileNotFoundError(f'No existing test evaluation: {model_dir}')
    score_folder = dst/'scores'
    eval_marker = dst/'evaluation_manifest.json'
    eval_manifest = {'source': details, 'gate_sha256': hash_file(gatefile),
                     'normalizer_sha256': hash_file(normfile),
                     'train_report_sha256': hash_file(trainfile),
                     'tag': args.tag}
    if eval_marker.exists():
        if read_json(eval_marker) != eval_manifest:
            raise RuntimeError('Evaluation outputs come from a different gate; use new --output-dir')
        if not args.resume:
            raise FileExistsError('Evaluation already exists: use --resume')
    elif score_folder.exists() and list(score_folder.glob('*.npz')):
        raise RuntimeError('Partial evaluation outputs detected; use new --output-dir')
    all_scores = {'spatial': [], 'fixed': [], 'four_expert': []}
    labels = []
    per_video = []
    weight_p, weight_g, allocations = [], [], []
    for file in test_files:
        orig = load_npz(file, ('spatial','patch','global','valid','labels','final'))
        pers = load_npz(cache/'test_persistence'/file.name,
                        ('patch_persistence','global_persistence','valid'))
        valid = np.asarray(orig['valid'], bool).reshape(-1)
        if not np.array_equal(valid, np.asarray(pers['valid'], bool).reshape(-1)):
            raise RuntimeError(f'Persistence validity mismatch: {file.name}')
        raw = {**orig, **{k: pers[k] for k in PERSIST_KEYS}}
        X, Z, valid = build_features(raw, cal)
        fixed = fixed_fusion(Z, bp, bg, valid)
        saved = np.asarray(orig['final'], float).reshape(-1)
        maxdiff = float(np.max(np.abs(fixed - saved)))
        if maxdiff > 1e-5:
            raise RuntimeError(f'Original fixed fusion parity failed: {file.name}; max |diff|={maxdiff}.')
        adaptive, alpha, wp, wg = predict_gate(net, X, Z, valid, med, scale, bp, bg)
        spatial = Z[:,0].astype(float)
        if not np.isfinite(adaptive).all():
            raise FloatingPointError('Non-finite gate score')
        yy = np.asarray(orig['labels'], int).reshape(-1)
        if len(yy) != len(adaptive):
            raise ValueError('Label length mismatch')
        labels.append(yy)
        vals = {'spatial':spatial, 'fixed':fixed, 'four_expert':adaptive}
        for key in all_scores:
            all_scores[key].append(vals[key])
        weight_p.append(wp[valid]);weight_g.append(wg[valid]); allocations.append(alpha[valid])
        pv = {'scene':SCENES[scene], 'model':model, 'video': file.stem,
              'frames':len(yy), 'valid_frames':int(valid.sum())}
        for k, v in vals.items():
            auc, eer = pooled_auc_eer(yy,v)
            pv[f'{k}_auc']=auc;pv[f'{k}_eer']=eer
        per_video.append(pv)
        # New gate outputs ONLY; never rewrite original evaluation NPZ.
        out = score_folder/file.name
        if not (args.resume and out.is_file()):
            save_npz(out, labels=yy, spatial=spatial, fixed=fixed, four_expert=adaptive,
                     alpha=alpha, patch_weight=wp, global_weight=wg, valid=valid)
    y = np.concatenate(labels)
    outcome = {}
    for k, pieces in all_scores.items():
        auc, eer = pooled_auc_eer(y,np.concatenate(pieces))
        outcome[k] = {'auc':auc,'eer':eer}
    official_summary = read_json(model_dir/'evaluation'/args.tag/'summary.json')
    if (official_summary.get('final_auc') is not None and
        abs(float(official_summary['final_auc']) - outcome['fixed']['auc']) > 2e-7):
        raise RuntimeError('Pooled fixed AUC disagrees with original Faithful v2 summary')
    train_manifest = read_json(trainfile)['config']
    if train_manifest['source'] != details:
        raise ValueError('Gate checkpoint source differs from evaluation source')
    allocations = np.concatenate(allocations, axis=0)
    wp, wg = np.concatenate(weight_p), np.concatenate(weight_g)
    if len(wp) == 0:
        raise ValueError('No valid temporal test frames')
    gate_summary = {'mean_patch_weight':float(wp.mean()), 'mean_global_weight':float(wg.mean()),
                    'min_patch_weight':float(wp.min()),'max_patch_weight':float(wp.max()),
                    'min_global_weight':float(wg.min()),'max_global_weight':float(wg.max()),
                    'mean_expert_attention':allocations.mean(0).tolist(),
                    'fraction_spatial_expert_wins':float(np.mean(allocations.argmax(1)==0)),
                    'fraction_patch_expert_wins':float(np.mean(allocations.argmax(1)==1)),
                    'fraction_global_expert_wins':float(np.mean(allocations.argmax(1)==2)),
                    'fraction_both_expert_wins':float(np.mean(allocations.argmax(1)==3))}
    outcome['four_expert'].update(gate_summary)
    rows = []
    for k in ('spatial','fixed','four_expert'):
        row = {'scene':SCENES[scene], 'scene_slug':scene,'model':model,'method':k,
               'auc':outcome[k]['auc'],'eer':outcome[k]['eer'],
               'delta_auc_vs_fixed':outcome[k]['auc']-outcome['fixed']['auc'],
               'delta_eer_vs_fixed':outcome[k]['eer']-outcome['fixed']['eer'],
               'n_frames':len(y),'n_videos':len(test_files)}
        if k=='four_expert':
            row.update(gate_summary)
        rows.append(row)
    write_csv(dst/'per_video.csv', per_video)
    write_csv(dst/'comparison.csv', rows)
    write_json(dst/'metrics.json', {'source':details,'metrics':outcome,
                'note':'Test labels used exclusively after training for pooled AUC/EER'})
    write_json(eval_marker, eval_manifest)  # completion marker LAST
    info(f'[EVALUATED] {SCENES[scene]:23s} {model:6s} fixed={outcome["fixed"]["auc"]:.5f} '
         f'four_expert={outcome["four_expert"]["auc"]:.5f} '
         f'delta_pp={100*(outcome["four_expert"]["auc"]-outcome["fixed"]["auc"]):+.3f}')
    return rows


def summarise(args, all_rows: list[dict]) -> None:
    if not all_rows:
        return
    write_csv(args.output_dir/'summary_all.csv', all_rows)
    means = []
    groups = sorted({(x['model'],x['method']) for x in all_rows})
    for model, method in groups:
        items = [r for r in all_rows if r['model']==model and r['method']==method and
                 r['auc'] is not None and r['eer'] is not None]
        means.append({'model':model,'method':method,'n_scenes':len(items),
                      'mean_auc':float(np.mean([r['auc'] for r in items])) if items else None,
                      'mean_eer':float(np.mean([r['eer'] for r in items])) if items else None})
    write_csv(args.output_dir/'mean_metrics.csv', means)


def selftest():
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    n=180
    valid=np.ones(n, bool);valid[:8]=False
    a={'valid': valid}
    for k in SCORE_KEYS + PERSIST_KEYS:
        v = np.abs(rng.normal(.1,.05,n))
        v[~valid] = np.nan if k!='spatial' else .1
        a[k] = v
    cal={'scales':{k:{'median':.1,'scale':.08} for k in SCORE_KEYS},
         'weights':{'patch':.1,'global':.1}}
    X,Z,v=build_features(a,cal)
    assert X.shape==(n,len(FEATURE_NAMES)) and np.isfinite(X).all()
    net=FourExpertGate(len(FEATURE_NAMES),16)
    x=torch.from_numpy(X[v]);z=torch.from_numpy(Z[v])
    with torch.no_grad():
        s,at,wp,wg=net(x,z,.1,.1)
    assert np.allclose(s.numpy(),fixed_fusion(Z[v],.1,.1,np.ones(v.sum(), bool)),atol=1e-6)
    assert torch.allclose(wp,torch.full_like(wp,.1),atol=1e-7)
    assert torch.allclose(wg,torch.full_like(wg,.1),atol=1e-7)
    frames=torch.rand(13,3,32,32)
    for name in PSEUDO_TYPES:
        modified=augment_frames(frames,name,rng,3)
        assert modified.shape==frames.shape and not torch.equal(modified,frames)
    normal=np.random.default_rng(5).normal(0,1,(48,len(FEATURE_NAMES))).astype(np.float32)
    pseudo=normal + rng.normal(.3,.1,normal.shape).astype(np.float32)
    znormal=rng.normal(0,1,(48,3)).astype(np.float32)
    zpseudo=znormal + rng.normal(.8,.3,(48,3)).astype(np.float32)
    class Args:
        margin=.5;temperature=.3;gain_strength=.3;normal_strength=.2;anchor_strength=.03
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    batch=tuple(torch.from_numpy(v) for v in (normal,pseudo,znormal,zpseudo))
    for _ in range(5):
        loss,_=gate_loss(net,batch,.1,.1,Args)
        opt.zero_grad();loss.backward();opt.step()
    assert np.isfinite(float(loss.detach()))
    score, att, wp2, wg2=predict_gate(net,X,Z,v,*robust_normalizer(X[v]),.1,.1)
    assert len(score)==n and att.shape==(n,4)
    assert np.all(wp2[v]>=0) and np.all(wp2[v]<=.2+1e-6)
    assert np.all(wg2[v]>=0) and np.all(wg2[v]<=.2+1e-6)
    y=np.r_[np.zeros(90,int),np.ones(90,int)]
    aa,ee=pooled_auc_eer(y,np.linspace(-1,1,180))
    assert aa==1. and ee==0.
    info('[SELFTEST OK] Four-expert initialization, real-frame augmentations, pair loss, predict, AUC/EER')


def build_parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('command',choices=['selftest','prepare','train','evaluate','run'])
    p.add_argument('--input-root', type=Path,default=Path('runs/madvit_stagewise/models'))
    p.add_argument('--cache-root', type=Path,default=Path('runs/madvit_stagewise/score_cache'))
    p.add_argument('--output-dir', type=Path,default=Path('runs/madvit_stagewise/fusion_pairs'))
    p.add_argument('--scenes',default='bike')
    p.add_argument('--models',default='joint')
    p.add_argument('--tag',default='test')
    p.add_argument('--calibration',default='normal')
    p.add_argument('--device',default='cuda:0',help='Model inference for pairs or missing score-cache repair')
    p.add_argument('--workers',type=int,default=0,help='Used only while rebuilding missing score caches')
    p.add_argument('--no-progress',dest='progress',action='store_false')
    p.set_defaults(progress=True)
    p.add_argument('--train-pairs',type=int,default=160)
    p.add_argument('--val-pairs',type=int,default=48)
    p.add_argument('--extra-valid',type=int,default=4)
    p.add_argument('--changed-frames',type=int,default=3)
    p.add_argument('--split-gap',type=int,default=20)
    p.add_argument('--hidden',type=int,default=32)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--patience',type=int,default=12)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--margin',type=float,default=.5)
    p.add_argument('--temperature',type=float,default=.3)
    p.add_argument('--gain-strength',type=float,default=.3)
    p.add_argument('--normal-strength',type=float,default=.2)
    p.add_argument('--anchor-strength',type=float,default=.03)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--skip-missing',action='store_true')
    return p


def main(argv=None) -> int:
    parser=build_parser()
    args=parser.parse_args(argv)
    if args.command=='selftest':
        selftest();return 0
    for param in ('tag','calibration'):
        v=getattr(args,param)
        if not v.replace('_','').replace('-','').isalnum():
            parser.error(f'Unsafe {param}')
    if not (args.train_pairs>=8 and args.val_pairs>=4 and args.extra_valid>=2 and args.changed_frames>=1 and
            args.split_gap>=0 and args.hidden>=4 and args.epochs>=1 and args.patience>=1 and
            args.batch_size>=1 and args.lr>0 and args.weight_decay>=0 and
            args.temperature>0 and args.margin>=0 and args.gain_strength>=0 and
            args.normal_strength>=0 and args.anchor_strength>=0 and args.cpu_threads>=1 and args.workers>=0):
        parser.error('Invalid training or clip parameters')
    for key in ('input_root','cache_root','output_dir'):
        setattr(args,key,getattr(args,key).resolve())
    srcdirs=[args.input_root,args.cache_root]
    for root in srcdirs:
        if root==args.output_dir or root in args.output_dir.parents or args.output_dir in root.parents:
            parser.error('Output directory must be separate from source/cache directories')
    # Never save into source/code/data/weights for any reason.
    project=Path.cwd().resolve()
    for rel in ('madvit_stagewise','madvit_faithful','weights','dataset_madvit','code','.git'):
        root=project/rel
        if args.output_dir==root or root in args.output_dir.parents:
            parser.error('Output cannot be inside original source, weights or dataset')
    if args.output_dir==project:
        parser.error('Output cannot be project root')
    if args.command in ('prepare','run') and args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('GPU unavailable. Use --device cpu to run prepare slowly, or run train/evaluate from prepared pairs')
    if not args.input_root.exists():
        parser.error(f'Missing --input-root {args.input_root}')
    torch.set_num_threads(args.cpu_threads)
    rows=[]
    for scene in selected(args.scenes,SCENES):
        for model in selected(args.models,MODELS):
            try:
                info(f'\n[SCENE] {scene}/{model} stage={args.command}')
                if args.command in ('prepare','run'):
                    prepare_one(args,scene,model)
                if args.command in ('train','run'):
                    train_one(args,scene,model)
                if args.command in ('evaluate','run'):
                    rows.extend(evaluate_one(args,scene,model))
            except (FileNotFoundError, RuntimeError, ValueError) as e:
                if args.skip_missing and isinstance(e,FileNotFoundError):
                    info(f'[SKIP MISSING] {scene}/{model}: {e}')
                    continue
                raise
    if rows:
        summarise(args,rows)
        info(f'\n[COMPLETE] {args.output_dir/"summary_all.csv"} {args.output_dir/"mean_metrics.csv"}')
    return 0


if __name__=='__main__':
    sys.exit(main())
