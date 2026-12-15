"""Temporal-only addition to a checkpoint produced by official MAD-ViT main().

Baseline is NEVER trained here. No normal video is excluded from the original
baseline training set. Time heads use strictly within-video histories and a
future teacher target. Training is normal-only, with no test-label selection.
"""
from __future__ import annotations
import contextlib
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from .common import (fresh_dir, source_hashes, assert_sources, read_json, write_json,
                     save_torch, load_torch, safe_name, seed_all, rng_state, restore_rng,
                     cpu_state, sha256, device_from, check_output_location)
from .source_bridge import FeatureCapture, spatial_loss, target_features
from .original import load_baseline
from .rwkv import TemporalPredictor, prediction_losses
from .data import discover, Clips, FrameTransform


def config_from_args(args):
    keys = ('epochs','batch_size','micro_batch','history','stride','shift','sample_step',
            'hidden_dim','depth','window','branches','mask_ratio','backbone','freeze_epochs',
            'temporal_weight','global_loss_weight','lr','backbone_lr','weight_decay',
            'augment','amp','seed','accumulation','clip_grad')
    cfg = {name:getattr(args,name) for name in keys}
    if min(cfg[k] for k in ('epochs','batch_size','micro_batch','history','stride','shift','sample_step',
                           'depth','hidden_dim','window','accumulation')) < 1:
        raise ValueError('Positive history, sampling, training parameters required')
    if not 0 <= cfg['mask_ratio'] < 1 or cfg['lr'] <= 0 or cfg['backbone_lr'] <= 0:
        raise ValueError('Invalid mask_ratio or learning rate')
    if cfg['temporal_weight'] < 0 or cfg['global_loss_weight'] < 0 or cfg['weight_decay'] < 0:
        raise ValueError('Loss and decay weights must be nonnegative')
    if cfg['clip_grad'] <= 0 or cfg['freeze_epochs'] < 0:
        raise ValueError('Invalid freeze_epochs or clip_grad')
    return cfg


def forward_capture(capture, image, micro):
    # Preserve gradient path for student while reducing per-forward memory.
    return _encode_chunks(capture, image, micro)


def _encode_chunks(capture, image, micro):
    chunks = [capture(item) for item in image.split(micro, dim=0)]
    return {
        'patch':torch.cat([r['patch'] for r in chunks], 0),
        'global':torch.cat([r['global'] for r in chunks], 0),
        'features':[torch.cat([r['features'][j] for r in chunks], 0)
                    for j in range(len(chunks[0]['features']))],
        'tokens':[torch.cat([r['tokens'][j] for r in chunks], 0) for j in (0,1)],
    }


def objective(batch, ctx, teacher, student, predictor, cfg, freeze, capture_t, capture_s):
    history = batch['history'].to(ctx.device, dtype=torch.float32)
    target_img = batch['target'].to(ctx.device, dtype=torch.float32)
    with torch.no_grad():
        future = target_features(forward_capture(capture_t, target_img, cfg['micro_batch']))
        present = forward_capture(capture_t, history[:, -1], cfg['micro_batch'])
    patches, globals_ = [], []
    with (torch.no_grad() if freeze else contextlib.nullcontext()):
        for frame in history.unbind(1):
            result = forward_capture(capture_s, frame, cfg['micro_batch'])
            patches.append(result['patch'])
            globals_.append(result['global'])
        s_current = result
    predicted = predictor(torch.stack(patches, 1), torch.stack(globals_, 1))
    per_branch = prediction_losses(predicted, future)
    temporal = sum(v * (cfg['global_loss_weight'] if k == 'global' else 1.0)
                   for k, v in per_branch.items())
    with torch.no_grad():
        persistence = sum(torch.nn.functional.mse_loss(target_features(present)[k], future[k]) *
                          (cfg['global_loss_weight'] if k=='global' else 1.0)
                          for k in per_branch)
    if freeze:
        spatial = torch.zeros((), device=temporal.device)
        total = temporal
    else:
        spatial = ctx.namespace['multi_layer_distillation_loss'](
            present['features'], present['tokens'], s_current['features'], s_current['tokens'])
        total = spatial + cfg['temporal_weight'] * temporal
    return total, {'spatial':float(spatial.detach()), 'temporal':float(temporal.detach()),
                   'persistence':float(persistence.detach())}


def temporal_train(args):
    work = Path(args.out).resolve()
    safe_name(work.name)
    cfg = config_from_args(args)
    ctx, meta, original_ckpt, teacher, student, mean, std = load_baseline(args.baseline_out, args.device, args.workers)
    check_output_location(ctx.repo, work)
    if work == ctx.data_root or ctx.data_root in work.parents or work == ctx.out or ctx.out in work.parents:
        raise ValueError("Temporal output must be separate from original code, dataset and baseline")
    if not args.resume:
        fresh_dir(work)
        seed_all(cfg['seed'])
        settings = cfg
        starts, logs = 0, []
        student_dim, teacher_dim = 192, 768
        cap_t = FeatureCapture(teacher)
        cap_s = FeatureCapture(student)
        with torch.no_grad():
            z = torch.zeros(1, 3, 224, 224, device=ctx.device)
            st, tt = cap_s(z), cap_t(z)
            student_dim, teacher_dim = st['patch'].shape[-1], tt['patch'].shape[-1]
            grid = math.isqrt(st['patch'].shape[-2])
            if grid**2 != st['patch'].shape[-2] or tt['patch'].shape[-2] != st['patch'].shape[-2]:
                raise ValueError('Teacher and student must use same square patch grid')
        cap_t.close(); cap_s.close()
        predictor = TemporalPredictor(student_dim=student_dim, teacher_dim=teacher_dim,
                                      hidden_dim=cfg['hidden_dim'], depth=cfg['depth'],
                                      grid=grid, window=cfg['window'], branches=cfg['branches'],
                                      mask_ratio=cfg['mask_ratio']).to(ctx.device)
    else:
        ckpt = load_torch(work / 'last.pt')
        if Path(ckpt['baseline_out']) != ctx.out or ckpt['baseline_sha256'] != meta['student_sha256']:
            raise ValueError('Resume baseline mismatch')
        settings = ckpt['settings']
        if config_from_args(args) != settings:
            raise ValueError('Resume requires same hyperparameters as original training')
        seed_all(settings['seed'])
        if ckpt['model']=='temporal':
            predictor = TemporalPredictor(**ckpt['temporal_config']).to(ctx.device)
        else:
            raise ValueError('Incompatible checkpoint')
        predictor.load_state_dict(ckpt['temporal'], strict=True)
        student.load_state_dict(ckpt['student'], strict=True)
        starts, logs = ckpt['epoch']+1, ckpt['history']
    teacher.eval().requires_grad_(False)
    if settings['backbone']=='frozen':
        student.eval().requires_grad_(False)
    learner = [{'params':list(predictor.parameters()),'lr':settings['lr']}]
    if settings['backbone']=='joint':
        learner.append({'params':list(student.parameters()),'lr':settings['backbone_lr']})
    optimizer = torch.optim.AdamW(learner, weight_decay=settings['weight_decay'])
    videos = discover(ctx.data_root, 'train')   # ALL normal videos. No exclusion.
    # Restrict temporal clips to each video: upstream single-frame loader
    # cannot safely handle multi-frame windows across video boundaries.
    transform = FrameTransform(ctx.data_root, mean, std, image_size=224)
    clips = Clips(videos, transform, settings['history'], settings['stride'],
                  settings['shift'], settings['sample_step'], settings['augment'])
    dl = DataLoader(clips, batch_size=settings['batch_size'], shuffle=True,
                    num_workers=(args.workers or 0), drop_last=False,
                    pin_memory=ctx.device.type=='cuda')
    total_steps = math.ceil(len(dl) / settings['accumulation']) * settings['epochs']
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[settings['lr']]+([settings['backbone_lr']] if len(learner)>1 else []),
        total_steps=total_steps)
    use_amp = settings['amp'] and ctx.device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    if args.resume:
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        restore_rng(ckpt['rng'])
    tc, sc = FeatureCapture(teacher), FeatureCapture(student)
    try:
        for epoch in range(starts, settings['epochs']):
            frozen = settings['backbone']=='frozen' or epoch < settings['freeze_epochs']
            student.requires_grad_(not frozen).train(not frozen)
            predictor.train()
            tally = {k:0.0 for k in ('total','spatial','temporal','persistence')}
            n=0
            optimizer.zero_grad(set_to_none=True)
            for index, batch in enumerate(tqdm(dl, desc=f'TSD epoch {epoch+1}/{settings["epochs"]}')):
                with torch.autocast(ctx.device.type, enabled=use_amp):
                    loss, parts = objective(batch, ctx, teacher, student, predictor, settings, frozen, tc, sc)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss in epoch {epoch+1} batch {index}')
                group_start = index // settings['accumulation'] * settings['accumulation']
                group_size = min(settings['accumulation'], len(dl)-group_start)
                scaler.scale(loss/group_size).backward()
                if (index+1) % settings['accumulation']==0 or index+1==len(dl):
                    scaler.unscale_(optimizer)
                    params=[p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
                    torch.nn.utils.clip_grad_norm_(params, settings['clip_grad'])
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()  # per optimizer step, like upstream OneCycle policy
                b=batch['history'].shape[0]
                tally['total'] += float(loss.detach())*b
                for k in parts:
                    tally[k]+=parts[k]*b
                n+=b
            record={'epoch':epoch+1,'backbone_frozen':frozen,
                    **{k: v/max(1,n) for k,v in tally.items()}}
            record['prediction_gain']=record['persistence']-record['temporal']
            logs.append(record)
            ckpt={'type':'madvit-faithful-temporal-v2','model':'temporal',
                  'baseline_out':str(ctx.out),'baseline_sha256':meta['student_sha256'],
                  'source_hashes':meta['source_hashes'],'settings':settings,
                  'student':cpu_state(student),'temporal':cpu_state(predictor),
                  'temporal_config':predictor.config,'epoch':epoch,
                  'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                  'scaler':scaler.state_dict(),'rng':rng_state(),'history':logs}
            save_torch(work / 'last.pt', ckpt)
            write_json(work / 'history.json', logs)
            print(record)
        print(f'ADDED TEMPORAL HEAD SAVED: {work}/last.pt')
    finally:
        tc.close(); sc.close()
        assert_sources(ctx.repo, ctx.hashes)


def load_temporal(out: Path, device: str, workers: int = 0):
    out=Path(out).resolve()
    ckpt=load_torch(out / 'last.pt')
    if ckpt['type']!='madvit-faithful-temporal-v2':
        raise ValueError('Not a checkpoint produced by this aligned independent addon')
    ctx, meta, base, teacher, student, mean, std=load_baseline(ckpt['baseline_out'], device, workers)
    if meta['source_hashes']!=ckpt['source_hashes'] or meta['student_sha256']!=ckpt['baseline_sha256']:
        raise ValueError('Baseline changed after temporal training')
    student.load_state_dict(ckpt['student'], strict=True)
    student.eval()
    pred=TemporalPredictor(**ckpt['temporal_config'])
    pred.load_state_dict(ckpt['temporal'], strict=True)
    pred=pred.to(ctx.device).eval()
    return ctx, meta, base, teacher, student, pred, mean, std, ckpt
