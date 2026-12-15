"""Official MAD-ViT runner. Original function bodies come from user's code/ files.

Changes are only runtime dependencies: selected CUDA device, offline timm weights,
CLI configuration paths and headless plotting. No source file on disk is edited.
The baseline uses the actual upstream main(), train_epoch(), validate(), evaluate().
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import glob
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve, auc
from .common import (source_hashes, assert_sources, check_output_location, device_from,
                     fresh_dir, load_torch, save_torch, cpu_state, write_json, read_json, sha256,
                     repository_path)
from .source_bridge import read_definitions, load_vit_weights


class Proxy:
    def __init__(self, original, **overrides):
        self.original, self.overrides = original, overrides
    def __getattr__(self, key):
        if key in self.overrides:
            return self.overrides[key]
        return getattr(self.original, key)


class CPUDataParallel(nn.Module):
    """Keep original ``module.*`` state keys without selecting a visible GPU."""
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


@dataclass
class OriginalRuntime:
    namespace: dict
    device: torch.device
    repo: Path
    data_root: Path
    out: Path
    hashes: dict

    def config(self, **kwargs):
        config = self.namespace['Config']()
        config.data_path = str(self.data_root)
        config.save_path = str(self.out)
        for k, v in kwargs.items():
            setattr(config, k, v)
        return config


def build_runtime(repo: Path, root: Path, out: Path, device_name: str,
                  *, teacher_weights: Path | None = None, num_workers: int | None = None):
    # The source-defined Dataset has a dynamically created module identity.
    # Fork can reuse it; spawn cannot import it for unpickling. Do not silently
    # change a requested worker protocol or write generated source into code/.
    spawn = sys.platform in ('win32', 'darwin') or multiprocessing.get_start_method(allow_none=True) == 'spawn'
    if spawn and num_workers != 0:
        raise ValueError('Original AST-loaded DataLoader requires --workers 0 on Windows/macOS or with spawn. '
                         'Use --workers 0; original source files will not be rewritten.')
    import cv2
    import pandas as pd
    import timm
    import torchvision.transforms as transforms
    from torchvision import datasets
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from tqdm import tqdm
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    repo, root, out = Path(repo).resolve(), Path(root).resolve(), Path(out).resolve()
    if not (repo / 'code/train_val_VIT_Distillation.py').is_file():
        raise FileNotFoundError('Expected original code/train_val_VIT_Distillation.py')
    if not (repo / 'code/data_utils_norm.py').is_file():
        raise FileNotFoundError('Expected original code/data_utils_norm.py')
    device = device_from(device_name)
    hashes = source_hashes(repo)

    def loader(*a, **kw):
        if num_workers is not None:
            kw['num_workers'] = int(num_workers)
        return torch.utils.data.DataLoader(*a, **kw)
    data_proxy = Proxy(torch.utils.data, DataLoader=loader)
    def device_ctor(value, *a, **kw):
        if str(value) == 'cuda:7':
            return device
        return torch.device(value, *a, **kw)
    def checked_load(*a, **kw):
        kw.setdefault('weights_only', False)
        return torch.load(*a, **kw)
    cuda_proxy = torch.cuda
    if device.type == 'cpu':
        # A CUDA-enabled machine may still explicitly request CPU execution.
        # Preserve source bodies while preventing its hardcoded CUDA AMP setup.
        def cpu_autocast(*a, **kw):
            kw['enabled'] = False
            return torch.cuda.amp.autocast(*a, **kw)
        def cpu_scaler(*a, **kw):
            kw['enabled'] = False
            return torch.cuda.amp.GradScaler(*a, **kw)
        cuda_proxy = Proxy(torch.cuda, is_available=lambda: False,
                           amp=Proxy(torch.cuda.amp, autocast=cpu_autocast, GradScaler=cpu_scaler))
    torch_proxy = Proxy(torch, device=device_ctor, load=checked_load, cuda=cuda_proxy,
                        utils=Proxy(torch.utils, data=data_proxy))
    def dp(model, device_ids=None, **kw):
        if device.type != 'cuda':
            return CPUDataParallel(model)
        return nn.DataParallel(model, device_ids=[device.index or 0], **kw)
    nn_proxy = Proxy(nn, DataParallel=dp)

    def create_model(name, pretrained=False, **kw):
        required_dim = kw.pop('embed_dim', None)
        model = timm.create_model(name, pretrained=False, **kw)
        if required_dim is not None and model.embed_dim != required_dim:
            raise ValueError(f'Installed timm and upstream disagree on {name} embed_dim')
        if pretrained:
            if teacher_weights is None:
                raise ValueError('Provide --teacher-weights when training the official baseline')
            load_vit_weights(model, teacher_weights)
        return model

    data_env = {
        'np': np, 'os': os, 'glob': glob, 'random': random, 'torch': torch_proxy,
        'data': data_proxy, 'Image': Image, 'cv2': cv2,
        'transforms': transforms, 'datasets': datasets,
        'OrderedDict': OrderedDict, 'tqdm': tqdm,
        'rng': np.random.RandomState(2020),
    }
    def glob_with_tiff(pattern, *args, **kwargs):
        # 保留原来的 JPG 读取行为
        files = glob.glob(pattern, *args, **kwargs)
    
        if files:
            return files
    
        pattern = os.fspath(pattern)
    
        # 只有原始代码查找 JPG 失败时才尝试 TIFF
        if not pattern.lower().endswith("*.jpg"):
            return files
    
        prefix = pattern[:-4]
    
        for ext in (".tif", ".tiff"):
            files.extend(
                glob.glob(prefix + ext, *args, **kwargs)
            )
    
        return files
    
    
    data_env["glob"] = Proxy(
        glob,
        glob=glob_with_tiff
    )
    dn = read_definitions(repo / 'code/data_utils_norm.py', None, data_env)
    env = {**data_env, 'nn': nn_proxy, 'F': F, 'init': nn.init, 'optim': torch.optim,
           'timm': Proxy(timm, create_model=create_model), 'pd': pd,
           'roc_auc_score': roc_auc_score, 'roc_curve': roc_curve, 'auc': auc,
           'gaussian_filter': gaussian_filter, 'plt': plt,
           'DataLoader': dn['DataLoader'],
           'compute_mean_and_std': dn['compute_mean_and_std']}
    ns = read_definitions(repo / 'code/train_val_VIT_Distillation.py', None, env)
    required = ('main','Config','Teacher','Student','multi_layer_distillation_loss','train_epoch','validate','evaluate')
    missing = [k for k in required if k not in ns]
    if missing:
        raise RuntimeError(f'Unsupported MAD-ViT source definitions: {missing}')
    return OriginalRuntime(ns, device, repo, root, out, hashes)


def baseline_train(args):
    repo = Path(args.repo_root).expanduser().resolve()
    root = repository_path(repo, args.data_root)
    out = Path(args.out).expanduser().resolve()
    check_output_location(repo, out)
    if not (root / 'train/frames').is_dir() or not (root / 'test/frames').is_dir():
        raise FileNotFoundError('Dataset needs train/frames and test/frames')
    if out == root or root in out.parents:
        raise ValueError('Output may not be inside dataset')
    if not (root / 'test/frames' / args.valid_video).is_dir():
        raise FileNotFoundError(f'Original valid_file video is absent: {args.valid_video}')
    weight = repository_path(repo, args.teacher_weights)
    if not weight.is_file():
        raise FileNotFoundError(f'Teacher pretrain weight is missing: {weight}')
    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError('Invalid batch-size or epochs')
    fresh_dir(out)
    (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
    ctx = build_runtime(repo, root, out, args.device, teacher_weights=weight, num_workers=args.workers)
    cls = ctx.namespace['Teacher']
    original_init = cls.__init__
    def saved_init(self, *a, **kw):
        original_init(self, *a, **kw)
        # Original teacher has randomly initialized projection heads. Without
        # this sidecar, reconstruction of original AUC is not reproducible.
        save_torch(out / 'teacher_full.pt', cpu_state(self))
    cls.__init__ = saved_init
    original_config_class = ctx.namespace['Config']
    def cli_config():
        config = original_config_class()
        for key, val in dict(data_path=str(root), save_path=str(out),
                             valid_file=args.valid_video, batch_size=args.batch_size,
                             joint_epochs=args.epochs,
                             lr=args.lr, wd=args.weight_decay, train=1).items():
            setattr(config, key, val)
        if args.workers is not None:
            config.num_workers = args.workers
        return config
    ctx.namespace['Config'] = cli_config
    print('OFFICIAL MODE: calling original MAD-ViT main()/train_epoch()/validate()/evaluate().')
    print('Runtime compatibility only: CLI config, GPU mapping, offline timm checkpoint, headless plotting.')
    print('WARNING: upstream validates against a TEST-labelled video every epoch; original behavior is preserved.')
    try:
        ctx.namespace['main']()
        if not (out / 'checkpoints/best_t.pth').is_file():
            raise RuntimeError('Original main() finished without checkpoints/best_t.pth')
        write_json(out / 'baseline_meta.json', {
            'type': 'official_main', 'complete': True, 'repo_root': str(repo),
            'data_root': str(root), 'teacher_pretrain': str(weight),
            'device': args.device, 'valid_video': args.valid_video,
            'batch_size': args.batch_size, 'epochs': args.epochs, 'lr': args.lr,
            'weight_decay': args.weight_decay, 'num_workers': args.workers if args.workers is not None else 8,
            'source_hashes': ctx.hashes,
            'teacher_sha256': sha256(out / 'teacher_full.pt'),
            'student_sha256': sha256(out / 'checkpoints/best_t.pth'),
            'protocol': 'upstream main; all train normal frames; AdamW+OneCycleLR; last checkpoint; test-labelled validation'}
        )
        print(f'OFFICIAL BASELINE SAVED: {out}')
    finally:
        assert_sources(repo, ctx.hashes)


def load_baseline(out: Path, device: str, workers: int = 0):
    out = Path(out).resolve()
    meta = read_json(out / 'baseline_meta.json')
    if not meta.get('complete') or meta.get('type') != 'official_main':
        raise ValueError('Expected COMPLETE official baseline from this package; do not use old addon checkpoints')
    repo, root = Path(meta['repo_root']), Path(meta['data_root'])
    assert_sources(repo, meta['source_hashes'])
    if sha256(out / 'teacher_full.pt') != meta['teacher_sha256']:
        raise ValueError('Teacher sidecar changed')
    if sha256(out / 'checkpoints/best_t.pth') != meta['student_sha256']:
        raise ValueError('Original student checkpoint changed')
    ctx = build_runtime(repo, root, out, device, num_workers=workers)
    ckpt = load_torch(out / 'checkpoints/best_t.pth')
    # Instantiate in deterministic initialization, then load complete parameters.
    teacher = ctx.namespace['Teacher'](pretrained=False)
    teacher.load_state_dict(load_torch(out / 'teacher_full.pt'), strict=True)
    teacher = teacher.to(ctx.device).eval().requires_grad_(False)
    student = ctx.namespace['Student'](pretrained=False)
    state = {k.removeprefix('module.'): v for k, v in ckpt['state_dict'].items()}
    student.load_state_dict(state, strict=True)
    student = student.to(ctx.device).eval()
    mean = ckpt['mean_std']['mean']
    std = ckpt['mean_std']['std']
    if any(float(s) <= 0 for s in std):
        raise ValueError('Original mean/std contains zero std')
    return ctx, meta, ckpt, teacher, student, mean, std


def test_identity(root: Path, scores: dict[str, np.ndarray]):
    labels, all_scores = [], []
    digest = hashlib.sha256()
    for name in sorted(scores):
        x = np.asarray(scores[name], dtype=np.float64).ravel()
        y = np.load(root / 'test/test_frame_mask' / (name + '.npy'), allow_pickle=True).reshape(-1)
        if len(y) < len(x) or len(x) == 0:
            raise ValueError(f'Not enough labels for {name}: {len(y)} labels, {len(x)} scores')
        y = y[-len(x):].astype(np.int64)
        if not set(np.unique(y)).issubset({0, 1}):
            raise ValueError('Test labels must be 0/1')
        digest.update(name.encode())
        digest.update(y.astype('<i8').tobytes())
        labels.append(y)
        all_scores.append(x)
    return np.concatenate(labels), np.concatenate(all_scores), digest.hexdigest()


def baseline_evaluate(args):
    ctx, meta, ckpt, teacher, student, mean, std = load_baseline(args.baseline_out, args.device, args.workers)
    tag = args.tag
    if not tag.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Invalid tag')
    output = ctx.out / 'evaluation' / tag
    fresh_dir(output)
    config = ctx.config(data_path=str(ctx.data_root), save_path=str(output),
                        num_frames=1, image_size=224, valid_file=meta['valid_video'])
    # Execute the exact official evaluate(), not a reimplementation of scoring.
    upstream_auc = ctx.namespace['evaluate'](teacher, student, config, mean, std, ctx.device)
    files = sorted(output.glob('*.npy'))
    if not files:
        raise RuntimeError('Original evaluate() did not create per-video score arrays')
    scores = {p.stem: np.load(p) for p in files}
    y, x, identity = test_identity(ctx.data_root, scores)
    measured = float(roc_auc_score(y, x))
    if abs(measured - float(upstream_auc)) > 1e-8:
        raise RuntimeError(f'Upstream AUC {upstream_auc} != raw pooled AUC {measured}')
    record = {'model':'original', 'pooled_auc':measured, 'n_frames':len(y),
              'test_identity':identity, 'score_source':'original evaluate()',
              'baseline_sha256':meta['student_sha256'], 'original_source_hashes':meta['source_hashes']}
    write_json(output / 'summary.json', record)  # completion marker LAST
    print('OFFICIAL EVALUATION:', record)
    assert_sources(ctx.repo, ctx.hashes)
    return record
