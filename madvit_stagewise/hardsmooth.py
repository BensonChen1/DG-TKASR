#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hard-Normal Protected, Motion-Aware Smooth Four-Expert SSTF.

This module imports the package's fusion module and preserves the original
model, prepared pairs, previous gate weights and evaluation results.

Inputs, per scene/model:
  runs/madvit_stagewise/fusion_pairs/SCENE/MODEL/pairs/{train,val}.npz
  runs/madvit_stagewise/fusion_pairs/SCENE/MODEL/prepare.json
  runs/madvit_stagewise/score_cache/SCENE/MODEL/normal_scores/*.npz
  runs/madvit_stagewise/score_cache/SCENE/MODEL/test_persistence/*.npz (evaluate)
  runs/madvit_stagewise/models/SCENE/tsd_joint/{last.pt,calibration,...}

Examples:
  python -m madvit_stagewise.hardsmooth selftest
  python -m madvit_stagewise.hardsmooth run --scenes bike --models joint
  python -m madvit_stagewise.hardsmooth evaluate --scenes bike --models joint --resume

Stages:
  selftest  Pure CPU safety/gradient/causality checks.
  inspect   Verify existing prepared and normal video caches, no test labels.
  train     Train a FRESH four-expert gate from uniform initialization (CPU).
  evaluate  Re-evaluate on unchanged test NPZ using existing caches (CPU).
  run       train + evaluate (CPU). No Student/ST-RWKV retraining.

Hard-normal protection: Select the union of high fixed-score NORMAL frames
and high teacher-feature-motion NORMAL frames. Penalize only excess gated
score above the original fixed score (with a small margin).

Temporal consistency: Use adjacent NORMAL training video frames, penalize
attention changes, reducing this regularization when teacher-feature motion
is high. Never connect two videos, nonadjacent frames, or train/val folds.

Training and selection use normal-origin paired synthetic examples + normal
training-video caches. TEST labels are accessed ONLY by evaluate().

IMPORTANT: Existing test results have already been inspected during method
development. Do not claim an unbiased test improvement without independent
validation or a fresh holdout dataset.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import fusion as base

VERSION = "sstf_hardsmooth_v1.0"
PAIR_FIELDS = ('X_normal', 'X_pseudo', 'z_normal', 'z_pseudo',
               'video', 'kind', 'start')
NORMAL_FIELDS = base.SCORE_KEYS + base.PERSIST_KEYS + ('valid',)


def log(msg: str) -> None:
    print(msg, flush=True)


def digest_text(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True,
                              ensure_ascii=True).encode('utf-8')).hexdigest()


def safe_float(x: float) -> float:
    if not math.isfinite(float(x)):
        raise ValueError('Non-finite reported metric')
    return float(x)


def require_sources(args, scene: str, model: str):
    model_dir = args.input_root / scene / base.MODELS[model]
    old = args.prepared_root / scene / model
    cache = args.cache_root / scene / model
    out = args.output_dir / scene / model
    # Uses Faithful v2 checkpoint and calibration SHA validations.
    original, cal = base.source_details(args, scene, model)
    srcp = old / 'source.json'
    prepp = old / 'prepare.json'
    trainp = old / 'pairs' / 'train.npz'
    valp = old / 'pairs' / 'val.npz'
    cache_source = cache / 'source.json'
    for p in (srcp, prepp, trainp, valp):
        if not p.is_file():
            raise FileNotFoundError(f'Required prior artifact missing: {p}')
    if getattr(args, 'command', None) != 'inspect':
        from .score_cache import ensure_score_cache
        ensure_score_cache(args, scene, model, need_normal=True, need_test=False)
    if not cache_source.is_file():
        raise FileNotFoundError(f'Required normal score-cache provenance missing: {cache_source}')
    if base.read_json(srcp) != original:
        raise ValueError(f'Old four-expert outputs do not match checkpoint: {old}')
    prep = base.read_json(prepp)
    if any(prep.get(k) != v for k, v in original.items()):
        raise ValueError(f'Prepared pair source mismatch: {prepp}')
    if 'prepare' not in prep or 'split' not in prep['prepare']:
        raise ValueError(f'Cannot read original normal train/val split: {prepp}')
    src = base.read_json(cache_source)
    if (src.get('checkpoint_sha256') != original['checkpoint_sha256'] or
        src.get('normal_calibration_sha256') != original['calibration_sha256']):
        raise ValueError(f'Normal score cache belongs to a different checkpoint: {cache}')
    normal_dir = cache / 'normal_scores'
    video_files = sorted(p for p in normal_dir.glob('*.npz') if not p.name.endswith('.writing.npz'))
    if not video_files:
        raise FileNotFoundError(
            f'Missing normal training video scores: {normal_dir}. '
            'Run python -m madvit_stagewise.score_cache prepare first.')
    split = prep['prepare']['split']
    names = {p.stem for p in video_files}
    train_names, val_names = set(split['train_videos']), set(split['val_videos'])
    if not train_names.issubset(names) or not val_names.issubset(names):
        raise ValueError('Normal cache lacks a video used by prepared train/val split')
    return {
        'source': original, 'cal': cal, 'model_dir': model_dir, 'old': old,
        'cache': cache, 'out': out, 'split': split,
        'prepared': prep, 'trainp': trainp, 'valp': valp,
        'normal_files': video_files,
    }


def fold_frame_mask(n: int, name: str, fold: str, split: dict) -> np.ndarray:
    """Separate by entire normal video, or by nonoverlapping temporal blocks."""
    idx = np.arange(n)
    mode = split['type']
    if mode == 'hold_out_last_normal_video':
        allowed = set(split[f'{fold}_videos'])
        return np.full(n, name in allowed, bool)
    if mode != 'nonoverlapping_temporal_blocks_with_gap':
        raise ValueError(f'Unknown original prepare split policy: {mode}')
    # Same 80:20 boundary as SSTF's make_pair_starts; val starts later and
    # receives additional warmup so no gate feature crosses the split boundary.
    boundary = int(n * 0.8)
    gap = int(split['gap_frames'])
    warmup = max(8, int(split['clip_len']))
    if fold == 'train':
        return idx < boundary - gap
    return idx >= boundary + gap + warmup


def teacher_motion(raw: dict, valid: np.ndarray) -> np.ndarray:
    p = np.asarray(raw['patch_persistence'], float)
    g = np.asarray(raw['global_persistence'], float)
    if np.any(valid & (~np.isfinite(p) | ~np.isfinite(g) | (p < 0) | (g < 0))):
        raise ValueError('Invalid normal teacher persistence')
    m = np.zeros(len(valid), float)
    m[valid] = np.log1p(p[valid]) + np.log1p(g[valid])
    return m


@dataclass
class FoldData:
    hard_x: np.ndarray
    hard_z: np.ndarray
    smooth_prev_x: np.ndarray
    smooth_now_x: np.ndarray
    smooth_prev_z: np.ndarray
    smooth_now_z: np.ndarray
    smooth_motion: np.ndarray
    motion_reference: np.ndarray
    normal_fixed_reference: np.ndarray
    hard_count_by_video: dict
    smooth_count_by_video: dict


def select_hard_indices(eligible: np.ndarray, fixed: np.ndarray, motion: np.ndarray,
                        count: int, motion_share: float) -> np.ndarray:
    """Pick a union of high-score and high-motion NORMAL frames, per video."""
    if count <= 0:
        return np.zeros(0, np.int64)
    n_motion = int(round(count * motion_share))
    n_fixed = count - n_motion
    score_order = eligible[np.argsort(fixed[eligible])[::-1]]
    motion_order = eligible[np.argsort(motion[eligible])[::-1]]
    selected = list(dict.fromkeys(list(score_order[:n_fixed]) + list(motion_order[:n_motion])))
    if len(selected) < count:
        for t in np.r_[score_order, motion_order]:
            t = int(t)
            if t not in selected:
                selected.append(t)
            if len(selected) >= count:
                break
    return np.asarray(sorted(selected[:count]), dtype=np.int64)


def collect_normal_data(info: dict, args, fold: str) -> FoldData:
    hx, hz = [], []
    sx0, sx1, sz0, sz1, sm = [], [], [], [], []
    motion_ref, score_ref = [], []
    hcount, scount = {}, {}
    bp = float(info['cal']['weights']['patch'])
    bg = float(info['cal']['weights']['global'])
    for path in info['normal_files']:
        raw = base.load_npz(path, NORMAL_FIELDS)
        x, z, valid = base.build_features(raw, info['cal'])
        allowed = fold_frame_mask(len(valid), path.stem, fold, info['split']) & valid
        eligible = np.flatnonzero(allowed)
        if len(eligible) < 2:
            continue
        if not np.isfinite(x[eligible]).all() or not np.isfinite(z[eligible]).all():
            raise ValueError(f'Nonfinite normal cache features: {path}')
        motion = teacher_motion(raw, valid)
        fixed = base.fixed_fusion(z, bp, bg, valid)
        motion_ref.append(motion[eligible])
        score_ref.append(fixed[eligible])
        count = min(len(eligible), args.hard_max_per_video,
                    max(8, int(math.ceil(len(eligible) * args.hard_fraction))))
        chosen = select_hard_indices(eligible, fixed, motion, count, args.motion_hard_share)
        hx.append(x[chosen]); hz.append(z[chosen]); hcount[path.stem] = len(chosen)

        # Only consecutive valid indices INSIDE the same fold and same video.
        candidates = eligible[(eligible > 0) & allowed[np.maximum(eligible - 1, 0)]]
        if len(candidates):
            count_s = min(len(candidates), args.smooth_max_per_video)
            if count_s < len(candidates):
                # Spread deterministically across the entire normal time span.
                pos = np.linspace(0, len(candidates) - 1, count_s).round().astype(int)
                candidates = candidates[pos]
            sx0.append(x[candidates - 1]); sx1.append(x[candidates])
            sz0.append(z[candidates - 1]); sz1.append(z[candidates])
            sm.append(np.maximum(motion[candidates], motion[candidates - 1]))
            scount[path.stem] = len(candidates)
    if not hx or not sx0:
        raise ValueError(f'No hard normal or adjacent normal pairs for {fold}; '
                         'check normal_scores and prepared train/val split')

    def cat(parts, dtype=np.float32):
        return np.concatenate(parts, axis=0).astype(dtype)

    return FoldData(cat(hx), cat(hz), cat(sx0), cat(sx1),
                    cat(sz0), cat(sz1), cat(sm, np.float64),
                    cat(motion_ref, np.float64), cat(score_ref, np.float64),
                    hcount, scount)


def motion_smoothing_weights(motion: np.ndarray, med: float, q90: float) -> np.ndarray:
    # Weaker regularization when teacher-feature motion is above the normal median.
    delta = np.maximum(0.0, motion - med)
    denominator = max(q90 - med, 1e-8)
    return (1.0 / (1.0 + delta / denominator) ** 2).astype(np.float32)


def compute_scale(reference: np.ndarray) -> float:
    q25, q75 = np.percentile(reference, [25, 75])
    return max(1.0, float(q75 - q25) / 1.349)


def prepare_loss_tensors(fold: FoldData, median: np.ndarray, scale: np.ndarray,
                         motion_med: float, motion_q90: float):
    np_x = lambda a: torch.from_numpy(base.normalize_gate_features(a, median, scale))
    np_z = lambda a: torch.from_numpy(np.asarray(a, np.float32))
    return {
        'hx': np_x(fold.hard_x), 'hz': np_z(fold.hard_z),
        'prev_x': np_x(fold.smooth_prev_x), 'now_x': np_x(fold.smooth_now_x),
        'prev_z': np_z(fold.smooth_prev_z), 'now_z': np_z(fold.smooth_now_z),
        'motion_w': torch.from_numpy(motion_smoothing_weights(
            fold.smooth_motion, motion_med, motion_q90)),
    }


def extra_losses(net, h_x, h_z, p_x, p_z, c_x, c_z, motion_w,
                 bp: float, bg: float, hard_scale: float, slack: float):
    # Hard normal score protection, compared with ORIGINAL FIXED fusion.
    h_score, h_att, _, _ = net(h_x, h_z, bp, bg)
    fixed_h = h_z[:, 0] + bp * h_z[:, 1] + bg * h_z[:, 2]
    violation = F.relu((h_score - fixed_h - slack) / hard_scale)
    hard = violation.square().mean()

    # Motion-conditioned temporal attention stability on normal video frames.
    _, a_prev, _, _ = net(p_x, p_z, bp, bg)
    _, a_now, _, _ = net(c_x, c_z, bp, bg)
    delta = (a_now - a_prev).square().sum(dim=1)  # sum across the 4 experts
    # Mean-normalized by sum of motion weights; not biased by motion sampling.
    smooth = (motion_w * delta).sum() / (4.0 * motion_w.sum().clamp_min(1e-8))
    return hard, smooth, {
        'hard_violation_fraction': float((violation.detach() > 0).float().mean()),
        'hard_excess_score_mean': float((h_score.detach() - fixed_h.detach()).mean()),
        'smooth_unweighted': float(delta.detach().mean()),
        'smooth_motion_weight_mean': float(motion_w.detach().mean()),
    }


def val_combined_loss(net, pair_data, extra, bp, bg, args, hard_scale):
    original, parts = base.gate_loss(net, pair_data, bp, bg, args)
    hard, smooth, stats = extra_losses(
        net, extra['hx'], extra['hz'], extra['prev_x'], extra['prev_z'],
        extra['now_x'], extra['now_z'], extra['motion_w'],
        bp, bg, hard_scale, args.hard_slack)
    total = original + args.hard_strength * hard + args.smooth_strength * smooth
    return total, {**parts, 'hard_normal': float(hard.detach()),
                   'temporal_smooth': float(smooth.detach()), **stats}


def source_and_config(args, info, scene: str, model: str) -> dict:
    video_files = [p for p in info['normal_files']
                   if p.stem in set(info['split']['train_videos'] + info['split']['val_videos'])]
    param_names = ('hidden','epochs','patience','batch_size','lr','weight_decay',
                   'margin','temperature','gain_strength','normal_strength','anchor_strength',
                   'hard_strength','smooth_strength','hard_slack','hard_fraction',
                   'motion_hard_share','hard_max_per_video','smooth_max_per_video',
                   'seed','cpu_threads')
    return {
        'version': VERSION,
        'original_source': info['source'],
        'original_prepare_sha256': base.hash_file(info['old'] / 'prepare.json'),
        'original_pairs_sha256': {'train': base.hash_file(info['trainp']),
                                  'val': base.hash_file(info['valp'])},
        'normal_cache_sha256': {p.name: base.hash_file(p) for p in video_files},
        'normal_cache_source': base.read_json(info['cache'] / 'source.json'),
        'parameters': {k: getattr(args, k) for k in param_names},
        'scene': scene, 'model': model,
    }


def save_initial_source(out: Path, config: dict):
    source_path = out / 'source.json'
    record = {'version': VERSION, 'config_sha256': digest_text(config),
              'original_source': config['original_source']}
    if source_path.is_file():
        if base.read_json(source_path) != record:
            raise RuntimeError(f'Output source differs; use new --output-dir: {out}')
    else:
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f'Nonempty output without source.json: {out}')
        base.write_json(source_path, record)


def train_one(args, scene: str, model: str):
    info = require_sources(args, scene, model)
    out = info['out']
    config = source_and_config(args, info, scene, model)
    save_initial_source(out, config)
    report_path, gate_path = out / 'train_report.json', out / 'gate.npz'
    norm_path = out / 'normalizer.json'
    if report_path.exists() or gate_path.exists() or norm_path.exists():
        if args.resume and all(p.is_file() for p in (report_path, gate_path, norm_path)) \
                and base.read_json(report_path).get('config') == config:
            log(f'[SKIP TRAIN] {scene}/{model} existing gate + source match')
            return
        raise RuntimeError(f'Existing/incomplete gate artifacts: {out}. Use another --output-dir')

    train_pairs = base.load_npz(info['trainp'], PAIR_FIELDS)
    val_pairs = base.load_npz(info['valp'], PAIR_FIELDS)
    if len(train_pairs['start']) < 8 or len(val_pairs['start']) < 4:
        raise ValueError('Not enough paired normal/pseudo examples')
    med, scale = base.robust_normalizer(np.asarray(train_pairs['X_normal'], float))
    pair_train = base.data_tensors(train_pairs, med, scale)
    pair_val = base.data_tensors(val_pairs, med, scale)
    train_norm = collect_normal_data(info, args, 'train')
    val_norm = collect_normal_data(info, args, 'val')
    if len(val_norm.hard_x) < 8 or len(val_norm.smooth_motion) < 8:
        raise ValueError('Too few held-out normal frames for a credible hard/smooth validation. '
                         'Increase normal training-video length or use a separate normal video holdout.')
    mm = float(np.quantile(train_norm.motion_reference, .50))
    mq = float(np.quantile(train_norm.motion_reference, .90))
    hard_scale = compute_scale(train_norm.normal_fixed_reference)
    tr = prepare_loss_tensors(train_norm, med, scale, mm, mq)
    va = prepare_loss_tensors(val_norm, med, scale, mm, mq)
    bp = float(info['cal']['weights']['patch'])
    bg = float(info['cal']['weights']['global'])
    if bp <= 0 or bg <= 0:
        raise ValueError('Original fixed Patch/Global weights must be positive')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    net = base.FourExpertGate(len(base.FEATURE_NAMES), args.hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n = len(train_pairs['start'])
    train_gen = torch.Generator().manual_seed(args.seed + 202606)
    history = []
    best_loss = math.inf
    best_epoch = 0
    best_state = None
    stale = 0
    with torch.no_grad():
        initial_loss, initial_terms = val_combined_loss(
            net, pair_val, va, bp, bg, args, hard_scale)
        best_loss = float(initial_loss)
        best_state = copy.deepcopy(net.state_dict())
    log(f'[TRAIN] {scene}/{model} n_pairs={n}, hard_normals={len(tr["hx"])} '
        f'(val={len(va["hx"])}), smooth_pairs={len(tr["motion_w"])} '
        f'(val={len(va["motion_w"])}), initial_val={best_loss:.5f}')
    for ep in range(1, args.epochs + 1):
        net.train()
        order = torch.randperm(n, generator=train_gen)
        total_tr = 0.0
        sum_parts = {'original':0.,'hard_normal':0.,'temporal_smooth':0.}
        for ix in order.split(args.batch_size):
            ih = torch.randint(len(tr['hx']), (len(ix),), generator=train_gen)
            iseq = torch.randint(len(tr['motion_w']), (len(ix),), generator=train_gen)
            pair = tuple(t[ix] for t in pair_train)
            loss_base, parts = base.gate_loss(net, pair, bp, bg, args)
            loss_h, loss_s, _ = extra_losses(
                net, tr['hx'][ih], tr['hz'][ih],
                tr['prev_x'][iseq], tr['prev_z'][iseq],
                tr['now_x'][iseq], tr['now_z'][iseq], tr['motion_w'][iseq],
                bp, bg, hard_scale, args.hard_slack)
            loss = loss_base + args.hard_strength * loss_h + args.smooth_strength * loss_s
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0)
            opt.step()
            size = len(ix)
            total_tr += float(loss.detach()) * size
            sum_parts['original'] += float(loss_base.detach()) * size
            sum_parts['hard_normal'] += float(loss_h.detach()) * size
            sum_parts['temporal_smooth'] += float(loss_s.detach()) * size
        net.eval()
        with torch.no_grad():
            vl, val_parts = val_combined_loss(net, pair_val, va, bp, bg, args, hard_scale)
        score = safe_float(float(vl))
        history.append({'epoch':ep, 'train_loss':total_tr/n, 'val_loss':score,
                        'train_components': {k:v/n for k,v in sum_parts.items()},
                        'val_components': val_parts})
        if score < best_loss - 1e-6:
            best_loss = score
            best_epoch = ep
            best_state = copy.deepcopy(net.state_dict())
            stale = 0
        else:
            stale += 1
        if ep == 1 or ep % 5 == 0 or stale == 0:
            log(f'  [EPOCH {ep:03d}] train={total_tr/n:.6f} val={score:.6f} '
                f'best={best_loss:.6f} hard={val_parts["hard_normal"]:.5f} '
                f'smooth={val_parts["temporal_smooth"]:.5f}')
        if stale >= args.patience:
            break
    net.load_state_dict(best_state)
    base.save_net(gate_path, net)
    base.write_json(norm_path, {'feature_names':list(base.FEATURE_NAMES),
                'median':med.tolist(), 'scale':scale.tolist()})
    with torch.no_grad():
        vl, val_parts = val_combined_loss(net, pair_val, va, bp, bg, args, hard_scale)
    base.write_json(report_path, {
        'version':VERSION, 'config':config, 'best_epoch':best_epoch,
        'best_val_loss':best_loss, 'initial_val_loss':float(initial_loss),
        'hard_normal': {'train': train_norm.hard_count_by_video,
                        'val': val_norm.hard_count_by_video,
                        'scale':hard_scale,'slack':args.hard_slack,
                        'high_score_and_motion':True},
        'temporal_consistency': {'train':train_norm.smooth_count_by_video,
            'val':val_norm.smooth_count_by_video,
            'train_motion_median':mm,'train_motion_q90':mq,
            'valid_adjacent_only':True,'motion_relaxed':True},
        'validation_final':val_parts,
        'history':history,
        'note':'Only NORMAL train videos and precomputed normal-origin synthetic pairs '
               'used in training/selection. No test labels or AUC for fitting.'})
    log(f'[TRAINED] {scene}/{model} best_epoch={best_epoch} '
        f'heldout={best_loss:.6f}, saved={gate_path}')


@torch.no_grad()
def predict_new(net, x: np.ndarray, z: np.ndarray, valid: np.ndarray,
                med: np.ndarray, scale: np.ndarray, bp: float, bg: float):
    return base.predict_gate(net, x, z, valid, med, scale, bp, bg)


def evaluate_one(args, scene: str, model: str):
    info = require_sources(args, scene, model)
    from .score_cache import ensure_score_cache
    ensure_score_cache(args, scene, model, need_normal=False, need_test=True)
    out = info['out']
    config = source_and_config(args, info, scene, model)
    save_initial_source(out, config)
    train_path = out/'train_report.json'
    gate_path = out/'gate.npz'
    norm_path = out/'normalizer.json'
    for f in (train_path, gate_path, norm_path):
        if not f.is_file():
            raise FileNotFoundError(f'Run train first: {f}')
    training = base.read_json(train_path)
    if training['config'] != config:
        raise ValueError('Trained gate source/config differs; refusing cross-run evaluation')
    normalizer = base.read_json(norm_path)
    if normalizer['feature_names'] != list(base.FEATURE_NAMES):
        raise ValueError('Feature layout changed since training')
    med = np.asarray(normalizer['median'], float)
    scale = np.asarray(normalizer['scale'], float)
    net = base.load_net(gate_path, len(base.FEATURE_NAMES),
                        int(training['config']['parameters']['hidden']))
    bp, bg = float(info['cal']['weights']['patch']), float(info['cal']['weights']['global'])
    src = info['model_dir']/'evaluation'/args.tag
    files = sorted(src.glob('*.npz'))
    if not files:
        raise FileNotFoundError(f'Missing original per-video evaluation: {src}')

    # Optional older gate comparison; use only if it belongs to the same source.
    old_gate = None
    if args.compare_original and (info['old']/'gate.npz').is_file():
        old_tr = base.read_json(info['old']/'train_report.json')
        old_norm = base.read_json(info['old']/'normalizer.json')
        if old_tr['config']['source'] != info['source']:
            raise ValueError('Old gate came from a different checkpoint')
        if old_norm['feature_names'] != list(base.FEATURE_NAMES):
            raise ValueError('Old gate feature names mismatch')
        old_gate = (base.load_net(info['old']/'gate.npz', len(base.FEATURE_NAMES),
                         int(old_tr['config']['parameters']['hidden'])),
                    np.asarray(old_norm['median'],float),
                    np.asarray(old_norm['scale'],float))

    eval_record = {'source_sha256':digest_text(config),
                   'gate_sha256':base.hash_file(gate_path),
                   'normalizer_sha256':base.hash_file(norm_path),
                   'tag':args.tag,'compare_original':bool(old_gate)}
    marker = out/'evaluation_manifest.json'
    if marker.exists():
        if base.read_json(marker) != eval_record:
            raise RuntimeError('Existing evaluation from a different gate: use new --output-dir')
        if not args.resume:
            raise FileExistsError(f'{marker}; use --resume')
    elif (out/'scores').exists() and list((out/'scores').glob('*.npz')):
        raise RuntimeError('Partial evaluation present; use new --output-dir')

    names = ['spatial','fixed','four_expert_hardsmooth']
    if old_gate:
        names.append('four_expert_original')
    full_scores = {k: [] for k in names}
    ys = []
    per_video = []
    all_att, all_wp, all_wg = [], [], []
    for file in files:
        orig = base.load_npz(file, ('spatial','patch','global','valid','labels','final'))
        persistent = base.load_npz(info['cache']/'test_persistence'/file.name,
                                   base.PERSIST_KEYS + ('valid',))
        valid = np.asarray(orig['valid'], bool).reshape(-1)
        if not np.array_equal(valid, persistent['valid'].astype(bool).reshape(-1)):
            raise ValueError(f'Persistence validity mask mismatch: {file.name}')
        raw = {**orig, **{k:persistent[k] for k in base.PERSIST_KEYS}}
        X, Z, v = base.build_features(raw, info['cal'])
        fixed = base.fixed_fusion(Z, bp, bg, v)
        official = np.asarray(orig['final'],float).reshape(-1)
        if len(official) != len(fixed) or np.max(np.abs(fixed - official)) > 1e-5:
            raise ValueError(f'Fixed-fusion parity differs from original: {file.name}')
        new_scores, alpha, wp, wg = predict_new(net, X, Z, v, med, scale, bp, bg)
        if not np.isfinite(new_scores).all():
            raise ValueError(f'Nonfinite prediction for {file.name}')
        yy = np.asarray(orig['labels'],int).reshape(-1)
        vals = {'spatial':Z[:,0], 'fixed':fixed, 'four_expert_hardsmooth':new_scores}
        if old_gate:
            oldnet, oldmed, oldscale = old_gate
            oldscore, _, _, _ = base.predict_gate(oldnet, X, Z, v, oldmed, oldscale, bp, bg)
            vals['four_expert_original'] = oldscore
        ys.append(yy)
        for k in names:
            full_scores[k].append(vals[k])
        pv = {'scene':base.SCENES[scene],'model':model,'video':file.stem,
              'frames':len(yy), 'valid_frames':int(v.sum())}
        for k,scores in vals.items():
            au,er = base.pooled_auc_eer(yy,scores)
            pv[f'{k}_auc']=au;pv[f'{k}_eer']=er
        per_video.append(pv)
        all_att.append(alpha[v]);all_wp.append(wp[v]);all_wg.append(wg[v])
        outfile = out/'scores'/file.name
        if not outfile.exists():
            base.save_npz(outfile, labels=yy, valid=v,
                spatial=vals['spatial'], fixed=fixed,
                four_expert_hardsmooth=new_scores, alpha=alpha,
                patch_weight=wp, global_weight=wg,
                **({'four_expert_original':vals['four_expert_original']} if old_gate else {}))
    y = np.concatenate(ys)
    metrics = {}
    for k in names:
        au,er = base.pooled_auc_eer(y, np.concatenate(full_scores[k]))
        metrics[k] = {'auc':au,'eer':er}
    original_summary = base.read_json(src/'summary.json')
    if (original_summary.get('final_auc') is not None and
        abs(float(original_summary['final_auc']) - metrics['fixed']['auc']) > 2e-7):
        raise ValueError('Fixed AUC does not match original Faithful evaluation summary')
    if not all_att:
        raise ValueError('No valid temporal frames for gate evaluation')
    alpha = np.concatenate(all_att)
    wp = np.concatenate(all_wp);wg = np.concatenate(all_wg)
    gate_stats = {
        'mean_patch_weight':float(wp.mean()),
        'mean_global_weight':float(wg.mean()),
        'min_patch_weight':float(wp.min()),'max_patch_weight':float(wp.max()),
        'min_global_weight':float(wg.min()),'max_global_weight':float(wg.max()),
        'mean_expert_attention':alpha.mean(0).tolist(),
        **{f'fraction_{name}_expert_wins':float(np.mean(alpha.argmax(1)==i))
           for i,name in enumerate(('spatial','patch','global','both'))},
    }
    metrics['four_expert_hardsmooth'].update(gate_stats)
    rows = []
    for k in names:
        row={'scene':base.SCENES[scene], 'scene_slug':scene,
             'model':model,'method':k,
             'auc':metrics[k]['auc'],'eer':metrics[k]['eer'],
             'delta_auc_vs_fixed':metrics[k]['auc']-metrics['fixed']['auc'],
             'delta_eer_vs_fixed':metrics[k]['eer']-metrics['fixed']['eer'],
             'n_frames':len(y),'n_videos':len(files)}
        if k=='four_expert_hardsmooth':
            row.update(gate_stats)
        rows.append(row)
    base.write_csv(out/'per_video.csv', per_video)
    base.write_csv(out/'comparison.csv', rows)
    base.write_json(out/'metrics.json', {'source':config,'metrics':metrics,
        'note':'Test labels used ONLY for final AUC/EER; no test training or selection'})
    base.write_json(marker, eval_record)
    log(f'[EVALUATED] {base.SCENES[scene]:23s} {model:6s} '
        f'fixed={metrics["fixed"]["auc"]:.5f} '
        f'hardsmooth={metrics["four_expert_hardsmooth"]["auc"]:.5f} '
        f'delta_pp={100*(metrics["four_expert_hardsmooth"]["auc"]-metrics["fixed"]["auc"]):+.3f}')
    return rows


def selftest():
    torch.manual_seed(73)
    rng = np.random.default_rng(73)
    net = base.FourExpertGate(len(base.FEATURE_NAMES), 16)
    x = torch.from_numpy(rng.normal(size=(64,len(base.FEATURE_NAMES))).astype('float32'))
    z = torch.from_numpy(rng.normal(size=(64,3)).astype('float32'))
    fixed = z[:,0]+.1*z[:,1]+.1*z[:,2]
    out,a,wp,wg = net(x,z,.1,.1)
    assert torch.allclose(out, fixed, atol=1e-6)
    assert torch.allclose(wp,torch.full_like(wp,.1),atol=1e-7)
    assert torch.allclose(wg,torch.full_like(wg,.1),atol=1e-7)
    weights = motion_smoothing_weights(np.array([0.,1.,2.,8.]), 1.,2.)
    assert weights[0] == weights[1] == 1 and weights[-1] < weights[2] < weights[1]
    indices=np.arange(100)
    choice=select_hard_indices(indices, np.arange(100).astype(float),
                               (100-np.arange(100)).astype(float),20,.5)
    assert len(choice)==20 and len(np.unique(choice))==20
    split={'type':'nonoverlapping_temporal_blocks_with_gap','gap_frames':20,'clip_len':12}
    tr=fold_frame_mask(200,'v','train',split)
    va=fold_frame_mask(200,'v','val',split)
    assert not np.any(tr & va) and np.flatnonzero(tr)[-1]<np.flatnonzero(va)[0]
    # Artificial perturbation of output biases makes auxiliary losses nonzero.
    with torch.no_grad():
        net.net[-1].bias[3]=2.0
    motion_w=torch.from_numpy(weights).repeat(16)
    hard,smooth,parts=extra_losses(net,x,z,x,z,x.roll(1,0),z.roll(1,0),
                                   motion_w,.1,.1,1.0,.0)
    assert float(hard.detach())>0 and float(smooth.detach())==0  # constant expert selection
    net.net[-1].bias.data.zero_()
    with torch.no_grad():
        net.net[-1].weight.copy_(torch.randn_like(net.net[-1].weight)*0.3)
    hard,smooth,parts=extra_losses(net,x,z,x,z,x.roll(1,0),z.roll(1,0),
                                   motion_w,.1,.1,1.0,.0)
    assert float(smooth.detach())>0
    loss=hard+smooth
    loss.backward()
    assert net.net[-1].weight.grad is not None and torch.isfinite(net.net[-1].weight.grad).all()
    log('[SELFTEST OK] fixed parity, hard normals, motion-conditioned temporal stability, gradients')


def parser():
    p=argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('command',choices=('selftest','inspect','train','evaluate','run'))
    p.add_argument('--input-root',type=Path,default=Path('runs/madvit_stagewise/models'))
    p.add_argument('--prepared-root',type=Path,default=Path('runs/madvit_stagewise/fusion_pairs'))
    p.add_argument('--cache-root',type=Path,default=Path('runs/madvit_stagewise/score_cache'))
    p.add_argument('--output-dir',type=Path,default=Path('runs/madvit_stagewise/hardsmooth'))
    p.add_argument('--scenes',default='bike')
    p.add_argument('--models',default='joint')
    p.add_argument('--tag',default='test')
    p.add_argument('--calibration',default='normal')
    p.add_argument('--device',default='cpu',help='Only used to rebuild missing score caches; complete caches need no model inference')
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--no-progress',dest='progress',action='store_false')
    p.set_defaults(progress=True)
    p.add_argument('--hidden',type=int,default=32)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--patience',type=int,default=12)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--lr',type=float,default=0.002)
    p.add_argument('--weight-decay',type=float,default=0.0001)
    p.add_argument('--margin',type=float,default=0.5)
    p.add_argument('--temperature',type=float,default=0.3)
    p.add_argument('--gain-strength',type=float,default=0.3)
    p.add_argument('--normal-strength',type=float,default=0.2)
    p.add_argument('--anchor-strength',type=float,default=0.03)
    p.add_argument('--hard-strength',type=float,default=1.0)
    p.add_argument('--smooth-strength',type=float,default=0.5)
    p.add_argument('--hard-slack',type=float,default=0.05)
    p.add_argument('--hard-fraction',type=float,default=0.15)
    p.add_argument('--motion-hard-share',type=float,default=0.4)
    p.add_argument('--hard-max-per-video',type=int,default=256)
    p.add_argument('--smooth-max-per-video',type=int,default=768)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--compare-original',action='store_true',default=True)
    p.add_argument('--no-compare-original',dest='compare_original',action='store_false')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--skip-missing',action='store_true')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.command=='selftest':
        selftest()
        return 0
    for attr in ('tag','calibration'):
        value=getattr(args,attr)
        if not value.replace('_','').replace('-','').isalnum():
            raise SystemExit('Unsafe tag/calibration')
    if not (args.epochs>=1 and args.patience>=1 and args.batch_size>=1 and args.hidden>=4
        and args.lr>0 and args.temperature>0 and args.margin>=0
        and args.weight_decay>=0 and args.gain_strength>=0 and args.normal_strength>=0
        and args.anchor_strength>=0 and args.hard_strength>=0 and args.smooth_strength>=0
        and args.hard_slack>=0 and 0<args.hard_fraction<=1 and 0<=args.motion_hard_share<=1
        and args.hard_max_per_video>=1 and args.smooth_max_per_video>=1
        and args.cpu_threads>=1 and args.workers>=0):
        raise SystemExit('Invalid hyperparameters')
    for attr in ('input_root','prepared_root','cache_root','output_dir'):
        setattr(args,attr,getattr(args,attr).resolve())
    out=args.output_dir
    for root in (args.input_root,args.prepared_root,args.cache_root):
        if root==out or root in out.parents or out in root.parents:
            raise SystemExit('Output directory must be separate from any input/cache root')
    project=Path.cwd().resolve()
    for rel in ('madvit_stagewise','madvit_faithful','dataset_madvit','weights','code','.git'):
        root=project/rel
        if root==out or root in out.parents:
            raise SystemExit('Output is inside protected project source or weights/data')
    if out==project:
        raise SystemExit('Output cannot be the project root')
    torch.set_num_threads(args.cpu_threads)
    scenes=base.selected(args.scenes,base.SCENES)
    models=base.selected(args.models,base.MODELS)
    all_rows=[]
    for scene in scenes:
        for model in models:
            try:
                log(f'\n[SCENE] {scene}/{model} stage={args.command}')
                if args.command=='inspect':
                    inp=require_sources(args,scene,model)
                    train=collect_normal_data(inp,args,'train')
                    val=collect_normal_data(inp,args,'val')
                    log(f'[READY] normal hard train/val={len(train.hard_x)}/{len(val.hard_x)} '
                        f'normal adjacent={len(train.smooth_motion)}/{len(val.smooth_motion)}')
                if args.command in ('train','run'):
                    train_one(args,scene,model)
                if args.command in ('evaluate','run'):
                    all_rows.extend(evaluate_one(args,scene,model))
            except FileNotFoundError as e:
                if args.skip_missing:
                    log(f'[SKIP MISSING] {scene}/{model}: {e}')
                    continue
                raise
    if all_rows:
        base.summarise(args,all_rows)
        log(f'\n[COMPLETE] {args.output_dir/"summary_all.csv"}')
    return 0


if __name__=='__main__':
    sys.exit(main())
