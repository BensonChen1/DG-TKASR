#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rank-aware learnable Gaussian time smoothing (v2) for frozen MAD-ViT SSTF.

NO change to MAD-ViT, temporal branches, four-expert gates, or old v1 scripts.
A scalar sigma is learned per scene/model/mode using exclusively NORMAL TRAIN
score tracks with synthetic sustained events and synthetic short-lived spikes.
Train: ranking of persistent event vs hard nuisance peaks, weak nuisance
suppression, event CORE preservation and a mild sigma prior.

CRITICAL: Synthetic score events are surrogate labels, not actual drone anomalies.
We cannot infer the real-anomaly AUC-optimal sigma from normal-only data.
Do NOT tune objective coefficients against the 7 known TEST AUC results.

Examples:
  python -m madvit_stagewise.gaussian_rankv2 selftest
  python -m madvit_stagewise.gaussian_rankv2 run --scenes bike,railway --models joint
  python -m madvit_stagewise.gaussian_rankv2 run --scenes all --models joint --resume
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import fusion as base
from . import hardsmooth as hs
from . import gaussian_postprocess as gs

VERSION = 'learnable_gaussian_rank_v2.0'
SCENES = gs.SCENES
MODELS = ('joint', 'frozen')


def log(message: str):
    print(message, flush=True)


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def read_json(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def hash_config(config: dict) -> str:
    raw = json.dumps(config, sort_keys=True, ensure_ascii=True, separators=(',', ':'))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def contiguous_runs(mask: np.ndarray):
    edges = np.flatnonzero(np.diff(np.r_[False, mask.astype(bool), False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def gaussian_numpy(scores: np.ndarray, sigma: float, mode: str, radius: int) -> np.ndarray:
    x = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError('Gaussian smoothing received NaN or Inf scores')
    if not x.size or x.size == 1:
        return x.copy()
    if not (0 < sigma and np.isfinite(sigma)):
        raise ValueError('Sigma must be finite and positive')
    if mode == 'centered':
        offsets = np.arange(-radius, radius + 1, dtype=np.float64)
        w = np.exp(-0.5 * (offsets / sigma)**2)
        w /= w.sum()
        return np.convolve(np.pad(x, (radius, radius), mode='symmetric'), w, mode='valid')
    if mode == 'causal':
        offsets = np.arange(radius + 1, dtype=np.float64)
        w = np.exp(-0.5 * (offsets / sigma)**2)
        w /= w.sum()
        return (np.convolve(x, w, mode='full')[:len(x)] /
                np.convolve(np.ones(len(x)), w, mode='full')[:len(x)])
    raise ValueError('Unknown Gaussian mode: ' + mode)


def gaussian_by_video(score: np.ndarray, valid: np.ndarray, sigma: float,
                      mode: str, radius: int, smooth_invalid: bool = False) -> np.ndarray:
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    v = np.asarray(valid, bool).reshape(-1)
    if len(s) != len(v):
        raise ValueError('Length mismatch: scores vs valid')
    if smooth_invalid:
        return gaussian_numpy(s, sigma, mode, radius)
    out = s.copy()
    for a, b in contiguous_runs(v):
        out[a:b] = gaussian_numpy(s[a:b], sigma, mode, radius)
    return out


class LearnableGaussian(nn.Module):
    """Differentiable sigma, fixed support radius independent of sigma.

    sigma = minimum + (maximum-minimum) * sigmoid(theta).
    Fixed support avoids a non-differentiable sigma-dependent integer radius.
    At inference the exact same support and boundaries are used with numpy.
    """
    def __init__(self, min_sigma: float = 0.5, max_sigma: float = 12.0,
                 init_sigma: float = 4.0, mode: str = 'centered'):
        super().__init__()
        if not (0 < min_sigma < init_sigma < max_sigma):
            raise ValueError('Expected 0 < min_sigma < init_sigma < max_sigma')
        if mode not in ('centered', 'causal'):
            raise ValueError('Unknown mode: ' + mode)
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        self.mode = mode
        self.radius = max(1, int(math.ceil(3.0 * max_sigma)))
        q = (init_sigma - min_sigma) / (max_sigma - min_sigma)
        self.theta = nn.Parameter(torch.tensor(math.log(q / (1.0 - q)), dtype=torch.float64))

    def sigma(self) -> torch.Tensor:
        return self.min_sigma + (self.max_sigma - self.min_sigma) * torch.sigmoid(self.theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError('Expected float tensor [batch, frames]')
        batch, steps = x.shape
        if steps < 1:
            raise ValueError('Empty score sequence')
        if steps == 1:
            return x.clone()
        t = torch.arange(steps, dtype=torch.long, device=x.device)
        if self.mode == 'centered':
            offsets = torch.arange(-self.radius, self.radius+1, dtype=torch.long, device=x.device)
            idx = t[:, None] + offsets[None, :]
            # numpy.pad(..., mode='symmetric') duplicates boundary samples.
            k = torch.remainder(idx, 2*steps)
            idx = torch.where(k < steps, k, 2*steps-1-k)
            w = torch.exp(-0.5*(offsets.to(x.dtype)/self.sigma())**2)
            w = w / w.sum()
            return (x[:, idx] * w.view(1, 1, -1)).sum(dim=-1)
        offsets = torch.arange(self.radius+1, dtype=torch.long, device=x.device)
        eligible = (t[:, None] >= offsets[None, :])
        idx = (t[:, None] - offsets[None, :]).clamp(min=0)
        w = torch.exp(-0.5*(offsets.to(x.dtype)/self.sigma())**2)
        weighted = eligible.to(x.dtype)*w[None, :]
        return (x[:, idx]*weighted.unsqueeze(0)).sum(-1) / weighted.sum(-1).unsqueeze(0)


def get_provenance(args, scene: str, model: str) -> dict:
    # Reuse the existing strong source checks: original checkpoint/calibration,
    # normal score cache, prepared train/held-out-normal split must match.
    req = SimpleNamespace(input_root=args.input_root, output_dir=args.output_root,
                          prepared_root=args.prepared_root, cache_root=args.cache_root,
                          calibration=args.calibration, tag=args.tag)
    info = hs.require_sources(req, scene, model)
    gate_dir = args.gate_root/scene/model
    for name in ('gate.npz', 'normalizer.json', 'train_report.json', 'source.json'):
        if not (gate_dir/name).is_file():
            raise FileNotFoundError(f'Four-expert gate missing: {gate_dir/name}')
    source = read_json(gate_dir/'source.json')
    if source.get('original_source') != info['source']:
        raise ValueError(f'Trained four-expert gate does not match model: {gate_dir}')
    report = read_json(gate_dir/'train_report.json')
    if report['config']['original_source'] != info['source']:
        raise ValueError('Gate train_report provenance mismatch')
    # Reuse HardSmooth's own experiment rules with its saved training settings.
    # This checks prepared pairs/split and normal-cache hashes as well as the
    # original model, without requiring Gaussian CLI flags to mirror gate flags.
    gate_args = SimpleNamespace(**report['config']['parameters'])
    gate_config = hs.source_and_config(gate_args, info, scene, model)
    if report['config'] != gate_config:
        raise ValueError('Gate training inputs changed: prepared pairs/split or normal score cache differs')
    # source.json was required above, so the existing HardSmooth checker only
    # validates its config digest here; no new gate artifact is created.
    hs.save_initial_source(gate_dir, gate_config)
    normalizer = read_json(gate_dir/'normalizer.json')
    if normalizer['feature_names'] != list(base.FEATURE_NAMES):
        raise ValueError('Existing gate feature layout mismatch')
    info['gate_dir'] = gate_dir
    info['gate_hidden'] = int(report['config']['parameters']['hidden'])
    info['normalizer'] = normalizer
    info['gate_training_config'] = gate_config
    return info


def validate_gate_evaluation(args, info: dict, scene: str, model: str) -> list[Path]:
    """Validate the completed HardSmooth score set before Gaussian evaluation.

    Use the existing manifest fields and original per-video evaluation files;
    legacy complete HardSmooth outputs need no migration or new metadata.
    """
    manifest_path = info['gate_dir']/'evaluation_manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f'HardSmooth evaluation is incomplete: {manifest_path}; '
            'run python -m madvit_stagewise.hardsmooth evaluate first')
    manifest = read_json(manifest_path)
    expected = {
        'source_sha256': hs.digest_text(info['gate_training_config']),
        'gate_sha256': base.hash_file(info['gate_dir']/'gate.npz'),
        'normalizer_sha256': base.hash_file(info['gate_dir']/'normalizer.json'),
        'tag': args.tag,
    }
    different = [key for key, value in expected.items() if manifest.get(key) != value]
    if different:
        raise ValueError(f'HardSmooth evaluation provenance mismatch ({", ".join(different)}): {manifest_path}')
    files = gs.scan_scene_model(args.gate_root, scene, model)
    original_dir = info['model_dir']/'evaluation'/args.tag
    original_files = sorted(original_dir.glob('*.npz'))
    if not original_files:
        raise FileNotFoundError(f'No original per-video test evaluations: {original_dir}')
    wanted = {path.name for path in original_files}
    present = {path.name for path in files}
    if present != wanted:
        raise ValueError('HardSmooth score video list differs from original model evaluation: '
                         f'missing={sorted(wanted-present)}, extra={sorted(present-wanted)}')
    # A matching filename is not enough if frames or validity masks were mixed.
    for path in files:
        original = base.load_npz(original_dir/path.name, ('labels', 'valid'))
        gated = base.load_npz(path, ('labels', 'valid'))
        if (not np.array_equal(np.asarray(original['labels']).reshape(-1),
                               np.asarray(gated['labels']).reshape(-1)) or
            not np.array_equal(np.asarray(original['valid'], bool).reshape(-1),
                               np.asarray(gated['valid'], bool).reshape(-1))):
            raise ValueError(f'HardSmooth frame labels/validity differ from original model evaluation: {path.name}')
    return files


def normal_scores_from_frozen_gate(info: dict) -> list[dict]:
    net = base.load_net(info['gate_dir']/'gate.npz', len(base.FEATURE_NAMES), info['gate_hidden'])
    net.eval()
    norm = info['normalizer']
    med, scale = np.asarray(norm['median'], float), np.asarray(norm['scale'], float)
    bp, bg = (float(info['cal']['weights'][key]) for key in ('patch', 'global'))
    results = []
    for p in info['normal_files']:
        raw = base.load_npz(p, base.SCORE_KEYS + base.PERSIST_KEYS + ('valid',))
        x, z, valid = base.build_features(raw, info['cal'])
        pred, _, _, _ = base.predict_gate(net, x, z, valid, med, scale, bp, bg)
        if not np.isfinite(pred).all():
            raise ValueError(f'Nonfinite frozen gate scores: {p}')
        results.append({'video':p.stem, 'scores':pred, 'valid':valid})
    return results


def max_valid_run_length(videos: list[dict], split: dict, fold: str) -> int:
    best = 0
    for item in videos:
        n = len(item['valid'])
        eligible = item['valid'] & hs.fold_frame_mask(n, item['video'], fold, split)
        for a,b in contiguous_runs(eligible):
            best = max(best, b-a)
    return best


def collect_windows(videos: list[dict], split: dict, fold: str, window: int,
                    stride: int, max_windows: int, seed: int) -> np.ndarray:
    parts = []
    for item in videos:
        n = len(item['valid'])
        eligible = item['valid'] & hs.fold_frame_mask(n, item['video'], fold, split)
        for a,b in contiguous_runs(eligible):
            if b-a < window:
                continue
            starts = list(range(a, b-window+1, stride))
            if starts and starts[-1] != b-window:
                starts.append(b-window)
            parts += [item['scores'][start:start+window] for start in starts]
    if not parts:
        raise ValueError(f'No clean {fold} normal windows. Check split and window length.')
    rng = np.random.default_rng(seed)
    if len(parts) > max_windows:
        indices = rng.choice(len(parts), size=max_windows, replace=False)
        parts = [parts[i] for i in indices]
    return np.stack(parts).astype(np.float64)


def make_rank_samples(clean: torch.Tensor, seed: int, args):
    """Synthetic positive persistence + impulsive nuisance, from NORMAL scores.

    All labels are generated synthetically, independently for train and held-out
    normal-origin validation. No real test video or labels are accessed here.
    """
    b, t = tuple(clean.shape)
    rng = np.random.default_rng(seed)
    events = np.zeros((b,t), dtype=np.float64)
    impulses = np.zeros((b,t), dtype=np.float64)
    core_mask = np.zeros((b,t), dtype=np.bool_)
    outside_mask = np.ones((b,t), dtype=np.bool_)
    spike_mask = np.zeros((b,t), dtype=np.bool_)
    amplitudes = np.zeros((b,), dtype=np.float64)

    high = max(2, min(int(args.event_max), t-8))
    low = max(2, min(int(args.event_min), high))
    for i in range(b):
        duration = int(rng.integers(low, high+1))
        start = int(rng.integers(2, t-duration-1))
        end = start + duration
        amp = float(rng.uniform(args.event_amp_min, args.event_amp_max))
        amplitudes[i] = amp
        curve = np.full((duration,), amp, dtype=np.float64)
        ramp = max(1, min(5, duration//6))
        fade = np.sin(np.linspace(0, np.pi/2, ramp+2)[1:-1])**2
        curve[:ramp] *= fade
        curve[-ramp:] *= fade[::-1]
        events[i,start:end] = curve
        inside = max(1, duration//5)
        core_mask[i,start+inside:end-inside] = True
        outside_mask[i,start:end] = False
        possible = np.flatnonzero(outside_mask[i])
        for j in range(int(rng.integers(1, args.max_spikes+1))):
            if len(possible) == 0:
                break
            position = int(rng.choice(possible))
            width = int(rng.integers(1, args.max_spike_width+1))
            locs = [k for k in range(position, min(t,position+width))
                    if outside_mask[i,k]]
            spike_amp = float(rng.uniform(args.spike_amp_min, args.spike_amp_max))
            for k in locs:
                impulses[i,k] += spike_amp
                spike_mask[i,k] = True
    noise = rng.normal(0, args.noise_std, size=(b,t))
    def tensor(v):
        return torch.as_tensor(v, device=clean.device, dtype=clean.dtype)
    return (tensor(events), tensor(impulses), tensor(noise),
            tensor(core_mask), tensor(outside_mask), tensor(spike_mask),
            tensor(amplitudes))


def loss_terms(model: LearnableGaussian, clean: torch.Tensor,
               *, seed: int, args):
    """Temporal discrimination objective. Unlike v1 there is no event MSE.

    v1 MSE[G_sigma(event),event] has identity-filter optimum sigma->0. Here the
    operator must rank a persistent positive event above short-lived hard
    nuisance peaks, while retaining enough response at the positive core.
    """
    event, spikes, noise, core, outside, spike_mask, amps = make_rank_samples(clean,seed,args)
    candidate = clean + event + spikes + noise
    filtered = model(candidate)
    pos = (filtered*core).sum(dim=1)/core.sum(dim=1).clamp_min(1)
    # Hard negative: strongest normal/non-event frames, including fake spikes.
    # A soft max top-k avoids using the mean of easy background frames.
    hard_k = min(args.hard_neg_k, clean.shape[1])
    neg = filtered.masked_fill(outside<0.5, -1e6).topk(hard_k,dim=1).values.mean(dim=1)
    ranking = (F.softplus((neg-pos+args.margin)/args.rank_temp)*args.rank_temp).mean()

    # Penalize residual isolated spikes, measured against the same frozen normal
    # background, instead of treating original normal scores as noise-free.
    background = model(clean)
    nuisance = model(clean + spikes + noise)
    spur_diff = (nuisance-background).clamp_min(0.0)
    spike_denom = spike_mask.sum(dim=1).clamp_min(1)
    suppress = ((spur_diff.square()*spike_mask).sum(dim=1)/spike_denom).mean()

    # Preserve the *central sustained anomaly response*, not its entire sharp
    # waveform/edges. This guards against sigma simply growing to max bound.
    event_response = model(clean+event) - background
    core_gain = (event_response*core).sum(dim=1)/core.sum(dim=1).clamp_min(1)
    preserve = F.relu(args.retain_fraction*amps-core_gain).square().mean()

    # Mild independent noise suppression rewards smoothing without demanding
    # that every fluctuation of the raw normal score remain unchanged.
    noised = model(clean+noise)
    denoise = (noised-background).square().mean()
    prior = torch.log(model.sigma()/args.init_sigma).square()
    total = (args.rank_weight*ranking + args.spike_weight*suppress +
             args.retain_weight*preserve + args.denoise_weight*denoise +
             args.sigma_prior*prior)
    with torch.no_grad():
        separability = float((pos>neg).double().mean())
        mean_margin = float((pos-neg).mean())
    return total, {'rank':float(ranking.detach()),
                   'spike_suppression':float(suppress.detach()),
                   'event_core_preservation':float(preserve.detach()),
                   'independent_noise':float(denoise.detach()),
                   'sigma_prior':float(prior.detach()),
                   'synthetic_win_fraction':separability,
                   'synthetic_margin':mean_margin}


def prepare_training(args, info: dict):
    videos = normal_scores_from_frozen_gate(info)
    split = info['split']
    train_run = max_valid_run_length(videos, split, 'train')
    val_run = max_valid_run_length(videos, split, 'val')
    window = min(args.window, train_run, val_run)
    if window < 16:
        raise ValueError(f'Too few contiguous normal train/val frames; '
                         f'longest train={train_run}, val={val_run}; need >=16.')
    tr = collect_windows(videos, split, 'train', window, args.stride,
                         args.max_windows, args.seed+11)
    va = collect_windows(videos, split, 'val', window, args.stride,
                         args.max_val_windows, args.seed+23)
    train_flat = tr.reshape(-1)
    center = float(np.median(train_flat))
    q25, q75 = np.quantile(train_flat, [0.25, 0.75])
    width = max(float((q75-q25)/1.349), float(0.1*np.std(train_flat)), 1e-4)
    # Normalization is only for self-supervised sigma training, not eval scores.
    tr = np.clip((tr-center)/width, -10, 10)
    va = np.clip((va-center)/width, -10, 10)
    return (torch.from_numpy(tr), torch.from_numpy(va),
            {'score_center':center, 'score_scale':width,
             'train_windows':len(tr),'val_windows':len(va),'window':window,
             'train_max_run':train_run,'val_max_run':val_run})


def train_config(args, info: dict, scene: str, model: str):
    parameters = ('mode','min_sigma','max_sigma','init_sigma','noise_std',
                  'event_min','event_max','event_amp_min','event_amp_max',
                  'max_spikes','max_spike_width','spike_amp_min','spike_amp_max',
                  'rank_weight','rank_temp','margin','hard_neg_k',
                  'spike_weight','retain_weight','retain_fraction',
                  'denoise_weight','sigma_prior',
                  'window','stride','max_windows','max_val_windows',
                  'epochs','patience','batch_size','lr','seed')
    return {'version':VERSION,'scene':scene,'model':model,
            'origin':info['source'],
            'gate_sha256':base.hash_file(info['gate_dir']/'gate.npz'),
            'gate_normalizer_sha256':base.hash_file(info['gate_dir']/'normalizer.json'),
            'prepared_split_sha256':base.hash_file(info['old']/'prepare.json'),
            'normal_cache_source_sha256':base.hash_file(info['cache']/'source.json'),
            'normal_cache_sha256':{p.name:base.hash_file(p) for p in info['normal_files']},
            'parameters':{k:getattr(args,k) for k in parameters}}


def training_dir(args, scene: str, model: str) -> Path:
    return args.output_root/scene/model/args.mode


def train_one(args, scene: str, model: str):
    info = get_provenance(args, scene, model)
    config = train_config(args, info, scene, model)
    out = training_dir(args, scene, model)
    report_p = out/'train_report.json'
    sigma_p = out/'sigma.json'
    if report_p.exists() or sigma_p.exists():
        if args.resume and report_p.exists() and sigma_p.exists():
            old = read_json(report_p)
            if old.get('config') != config:
                raise ValueError(f'Existing sigma was trained on different source/config: {out}')
            log(f'[SKIP TRAIN] {scene}/{model}/{args.mode} sigma={read_json(sigma_p)["sigma"]:.5f}')
            return
        raise FileExistsError(f'Existing or partial sigma artifacts: {out}; use --resume or new --output-root')
    train, val, stats = prepare_training(args, info)
    torch.manual_seed(args.seed)
    model_sigma = LearnableGaussian(args.min_sigma, args.max_sigma, args.init_sigma, args.mode)
    opt = torch.optim.Adam([model_sigma.theta], lr=args.lr)
    best_sigma, best_val, best_epoch, stale = float(args.init_sigma), math.inf, 0, 0
    history = []
    # Deterministic held-out normal data and random perturbations for validation.
    with torch.no_grad():
        initial_val,_ = loss_terms(model_sigma, val, seed=args.seed+9947, args=args)
        best_val = float(initial_val)
    order_rng = np.random.default_rng(args.seed)
    log(f'[TRAIN] {scene}/{model}/{args.mode}: normal_train={len(train)} windows, '
        f'normal_val={len(val)} windows, length={stats["window"]}, '
        f'init_sigma={args.init_sigma:g}, init_val={best_val:.6f}')
    for epoch in range(1,args.epochs+1):
        order = order_rng.permutation(len(train))
        train_total = 0.0
        for step, idx in enumerate(np.array_split(order, max(1, math.ceil(len(order)/args.batch_size)))):
            loss, _ = loss_terms(model_sigma, train[idx],
                                 seed=args.seed+epoch*100003+step*101, args=args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            train_total += float(loss.detach())*len(idx)
        with torch.no_grad():
            val_loss, terms = loss_terms(model_sigma, val, seed=args.seed+9947, args=args)
            current = float(val_loss)
            sigma = float(model_sigma.sigma())
        history.append({'epoch':epoch,'train_loss':train_total/len(train),
                        'val_loss':current,'sigma':sigma, **terms})
        if current < best_val-1e-8:
            best_val, best_sigma, best_epoch, stale = current, sigma, epoch, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale == 0:
            log(f'  [EPOCH {epoch:03d}] sigma={sigma:.4f} val={current:.6f} best={best_val:.6f}')
        if stale >= args.patience:
            break
    out.mkdir(parents=True, exist_ok=True)
    save_json(sigma_p, {'version':VERSION,'scene':scene,'model':model,
                        'mode':args.mode,'sigma':best_sigma,
                        'radius':model_sigma.radius,'min_sigma':args.min_sigma,
                        'max_sigma':args.max_sigma,'best_epoch':best_epoch,
                        'training_config_sha256':hash_config(config),
                        'notice':'Normal-origin synthetic persistence-vs-spike RANK surrogate, NOT test AUC optimization.'})
    save_json(report_p, {'config':config,'initial_val_loss':float(initial_val),
                         'best_val_loss':best_val,'best_sigma':best_sigma,
                         'best_epoch':best_epoch,'training_data':stats,'history':history,
                         'note':'Normal-origin score-level synthetic event/impulse objective. No test scores/labels accessed during train. The surrogate may not reflect real events.'})
    log(f'[TRAINED] {scene}/{model}/{args.mode}: sigma={best_sigma:.5f}, epoch={best_epoch}, '
        f'val_loss={best_val:.6f}')


def evaluate_one(args, scene: str, model: str) -> list[dict]:
    out = training_dir(args, scene, model)
    info = get_provenance(args, scene, model)
    config = train_config(args, info, scene, model)
    if not (out/'sigma.json').is_file() or not (out/'train_report.json').is_file():
        raise FileNotFoundError(f'No fitted sigma at {out}: first run train')
    report = read_json(out/'train_report.json')
    sigma_record = read_json(out/'sigma.json')
    if report['config'] != config or sigma_record['training_config_sha256'] != hash_config(config):
        raise ValueError(f'Sigma training provenance/config mismatch: {out}')
    sigma = float(sigma_record['sigma'])
    radius = int(sigma_record['radius'])
    source_files = validate_gate_evaluation(args, info, scene, model)
    key = gs.find_score_key(source_files[0], args.score_key)
    # Confirm test scores come from the SAME trained gate checkpoint.
    if key != 'four_expert_hardsmooth':
        raise ValueError('Only four_expert_hardsmooth is supported to ensure train/infer gate parity')
    target = out/'evaluation'
    if (target/'comparison.csv').exists() and not args.resume:
        raise FileExistsError(f'Existing evaluation outputs: {target}; use --resume or new output')
    labels_all = []
    merged = {}
    per_video = []
    for p in source_files:
        d = gs.load_video(p, key)
        y = np.asarray(d['labels'],int)
        valid = np.asarray(d['valid'], bool)
        original = np.asarray(d[key], float)
        fixed = np.asarray(d['fixed'], float)
        methods = {
            'spatial':np.asarray(d['spatial'], float),
            'fixed': fixed,
            key:original,
            'fixed_learned_gaussian':gaussian_by_video(fixed,valid,sigma,args.mode,radius,args.smooth_invalid),
            'learned_gaussian':gaussian_by_video(original,valid,sigma,args.mode,radius,args.smooth_invalid),
        }
        for reference in args.reference_sigmas:
            tag = f'reference_sigma_{reference:g}'.replace('.','p')
            # Reference curves use the exact previous Gaussian implementation,
            # so their AUC/EER remain comparable with earlier sigma=2/4/8 runs.
            methods[tag] = gs.smooth_video(original,valid,reference,args.mode,args.smooth_invalid)
            methods['fixed_'+tag] = gs.smooth_video(fixed,valid,reference,args.mode,args.smooth_invalid)
        labels_all.append(y)
        for method, score in methods.items():
            merged.setdefault(method, []).append(score)
        pv = {'scene_slug':scene,'model':model,'mode':args.mode,'video':p.stem,
              'sigma_frames':sigma,'n_frames':len(y),'n_valid_frames':int(valid.sum())}
        for method, score in methods.items():
            auc, eer = gs.auc_eer(y,score)
            pv[f'{method}_auc'] = auc
            pv[f'{method}_eer'] = eer
        per_video.append(pv)
        score_path = target/'scores'/p.name
        score_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(score_path, labels=y, valid=valid,
                            spatial=d['spatial'], fixed=fixed, original=original,
                            **{k:v for k,v in methods.items() if k not in ('spatial','fixed',key)})
    y = np.concatenate(labels_all)
    pooled = {name:gs.auc_eer(y,np.concatenate(seq)) for name,seq in merged.items()}
    fixed_auc, fixed_eer = pooled['fixed']
    orig_auc, orig_eer = pooled[key]
    all_rows = []
    for method, (auc, eer) in pooled.items():
        all_rows.append({'scene_slug':scene,'model':model,'mode':args.mode,
                         'sigma_frames':sigma,'method':method,'auc':auc,'eer':eer,
                         'delta_auc_vs_original_pp':None if auc is None else (auc-orig_auc)*100,
                         'delta_auc_vs_fixed_pp':None if auc is None else (auc-fixed_auc)*100,
                         'n_frames':len(y),'n_videos':len(source_files)})
    gs.write_csv(target/'comparison.csv',all_rows)
    gs.write_csv(target/'per_video.csv',per_video)
    save_json(target/'metrics.json', {'scene':scene,'model':model,'mode':args.mode,
                                     'learned_sigma_frames':sigma,'radius':radius,
                                     'score_key':key,'metrics':{k:{'auc':a,'eer':e} for k,(a,e) in pooled.items()},
                                     'note':'All test labels used only in evaluation; sigma learned from normal training scores and synthetic event-vs-impulse supervision.'})
    log(f'[EVALUATED] {scene:21s} {model} {args.mode} sigma={sigma:.4f} '
        f'four_expert={orig_auc:.5f} learned_gaussian={pooled["learned_gaussian"][0]:.5f} '
        f'delta={100*(pooled["learned_gaussian"][0]-orig_auc):+.4f} pp; '
        f'fixed_gaussian={pooled["fixed_learned_gaussian"][0]:.5f}')
    return all_rows


def selftest():
    import types
    for mode in ('centered','causal'):
        m = LearnableGaussian(0.5, 12.0, 4.0, mode)
        for length in (5,33,128):
            x=torch.randn(2,length,dtype=torch.float64)
            y=m(x)
            for i in range(len(x)):
                expected=gaussian_numpy(x[i].numpy(),float(m.sigma().detach()),mode,m.radius)
                assert np.allclose(y[i].detach().numpy(),expected,atol=1e-10,rtol=1e-10)
        if mode=='causal':
            x=np.linspace(0,1,100); y=x.copy(); y[40:]+=9
            assert np.allclose(gaussian_numpy(x,4,mode,m.radius)[:40],
                               gaussian_numpy(y,4,mode,m.radius)[:40])
    p=parser()
    a=p.parse_args(['selftest'])
    x=torch.randn(8,128,dtype=torch.float64)
    m=LearnableGaussian(a.min_sigma,a.max_sigma,a.init_sigma,a.mode)
    v,d=loss_terms(m,x,seed=123,args=a)
    v.backward()
    assert torch.isfinite(v) and m.theta.grad is not None and torch.isfinite(m.theta.grad)
    assert len(d)==7 and 0<=d['synthetic_win_fraction']<=1
    # Distinct normal-source split still handled by original faithful loader.
    mask=np.ones(64,bool);mask[:8]=False
    sm=gaussian_by_video(np.ones(64),mask,4,'centered',m.radius)
    assert np.allclose(sm,1)
    print('[SELFTEST OK] Gaussian parity, causal integrity, ranking loss, gradients, video boundaries',flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('command',choices=('selftest','train','evaluate','run'))
    p.add_argument('--input-root',type=Path,default=Path('runs/madvit_stagewise/models'))
    p.add_argument('--prepared-root',type=Path,default=Path('runs/madvit_stagewise/fusion_pairs'))
    p.add_argument('--cache-root',type=Path,default=Path('runs/madvit_stagewise/score_cache'))
    p.add_argument('--gate-root',type=Path,default=Path('runs/madvit_stagewise/hardsmooth'))
    p.add_argument('--output-root',type=Path,default=Path('runs/madvit_stagewise/gaussian_rankv2'))
    p.add_argument('--scenes',default='bike')
    p.add_argument('--models',default='joint')
    p.add_argument('--mode',choices=('centered','causal'),default='centered')
    p.add_argument('--calibration',default='normal')
    p.add_argument('--tag',default='test')
    p.add_argument('--score-key',default='four_expert_hardsmooth')
    p.add_argument('--min-sigma',type=float,default=0.5)
    p.add_argument('--max-sigma',type=float,default=12.0)
    p.add_argument('--init-sigma',type=float,default=4.0)
    p.add_argument('--noise-std',type=float,default=0.25)
    p.add_argument('--event-min',type=int,default=12)
    p.add_argument('--event-max',type=int,default=72)
    p.add_argument('--event-amp-min',type=float,default=1.0)
    p.add_argument('--event-amp-max',type=float,default=2.8)
    p.add_argument('--max-spikes',type=int,default=3)
    p.add_argument('--max-spike-width',type=int,default=2)
    p.add_argument('--spike-amp-min',type=float,default=1.5)
    p.add_argument('--spike-amp-max',type=float,default=4.0)
    p.add_argument('--rank-weight',type=float,default=1.0)
    p.add_argument('--rank-temp',type=float,default=0.35)
    p.add_argument('--margin',type=float,default=0.25)
    p.add_argument('--hard-neg-k',type=int,default=4)
    p.add_argument('--spike-weight',type=float,default=0.03)
    p.add_argument('--retain-weight',type=float,default=0.15)
    p.add_argument('--retain-fraction',type=float,default=0.6)
    p.add_argument('--denoise-weight',type=float,default=0.02)
    p.add_argument('--sigma-prior',type=float,default=0.005)
    p.add_argument('--window',type=int,default=128)
    p.add_argument('--stride',type=int,default=24)
    p.add_argument('--max-windows',type=int,default=320)
    p.add_argument('--max-val-windows',type=int,default=120)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--lr',type=float,default=0.04)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--reference-sigmas',default='2,4,8')
    p.add_argument('--smooth-invalid',action='store_true',
                   help='By default temporal-invalid frames are unchanged and not mixed with valid frames')
    p.add_argument('--resume',action='store_true')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.command=='selftest':
        selftest()
        return 0
    if not (0 < args.min_sigma < args.init_sigma < args.max_sigma and
            args.noise_std >= 0 and args.rank_weight > 0 and args.sigma_prior >= 0 and
            args.rank_temp > 0 and args.margin >= 0 and args.hard_neg_k >= 1 and
            args.event_amp_min > 0 and args.event_amp_max >= args.event_amp_min and
            args.max_spikes >= 1 and args.max_spike_width >= 1 and
            args.spike_amp_min >= 0 and args.spike_amp_max >= args.spike_amp_min and
            args.spike_weight >= 0 and args.retain_weight >= 0 and
            0 < args.retain_fraction <= 1 and args.denoise_weight >= 0 and
            args.event_min >= 1 and args.event_max >= args.event_min and
            args.window >= 16 and args.stride >= 1 and args.max_windows >= 1 and
            args.max_val_windows >= 1 and args.epochs>=1 and args.patience>=1 and
            args.batch_size>=1 and args.lr>0):
        raise SystemExit('Invalid learnable Gaussian hyperparameters')
    args.reference_sigmas=[float(s) for s in args.reference_sigmas.split(',') if s.strip()]
    if any(s <= 0 or s > args.max_sigma or not np.isfinite(s) for s in args.reference_sigmas):
        raise SystemExit('Reference sigmas must be positive and <= max_sigma')
    for key in ('input_root','prepared_root','cache_root','gate_root','output_root'):
        setattr(args,key,getattr(args,key).resolve())
    for root in (args.input_root,args.prepared_root,args.cache_root,args.gate_root):
        if (root==args.output_root or root in args.output_root.parents or args.output_root in root.parents):
            raise SystemExit('Output root must be separate from original model, prepared, cache, gate roots')
    scenes=gs.select(args.scenes,SCENES)
    models=gs.select(args.models,MODELS)
    if args.scenes=='all':
        scenes=[s for s in scenes if any((args.gate_root/s/m/'gate.npz').exists() for m in models)]
        if not scenes:
            raise SystemExit('No existing four-expert gates under gate-root')
    all_rows=[]
    for scene in scenes:
        for model in models:
            if args.models=='all' and not (args.gate_root/scene/model/'gate.npz').exists():
                continue
            if args.command in ('train','run'):
                train_one(args,scene,model)
            if args.command in ('evaluate','run'):
                all_rows.extend(evaluate_one(args,scene,model))
    if all_rows:
        gs.write_csv(args.output_root/f'summary_all_{args.mode}.csv',all_rows)
        gs.write_csv(args.output_root/'summary_all.csv',all_rows)
        means=[]
        for model in models:
            for method in sorted({r['method'] for r in all_rows if r['model']==model}):
                rec=[r for r in all_rows if r['model']==model and r['method']==method and r['auc'] is not None]
                if rec:
                    means.append({'model':model,'mode':args.mode,'method':method,
                                  'n_scenes':len(rec),
                                  'macro_scene_auc':float(np.mean([r['auc'] for r in rec])),
                                  'macro_scene_eer':float(np.mean([r['eer'] for r in rec]))})
        gs.write_csv(args.output_root/f'mean_metrics_{args.mode}.csv',means)
        gs.write_csv(args.output_root/'mean_metrics.csv',means)
        log(f'[COMPLETE] {len(all_rows)} metric rows; output: {args.output_root}')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
