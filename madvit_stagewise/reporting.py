"""Evaluation uses ORIGINAL frame dataset + ORIGINAL token distillation score.

The only addition is a causal temporal prediction residual. Includes strict
per-frame equality guard against the saved official-baseline evaluation when
student is frozen.
"""
from __future__ import annotations
import csv
import glob
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from .common import fresh_dir, safe_name, sha256, read_json, write_json, assert_sources
from .original import load_baseline, test_identity
from .temporal_run import load_temporal
from .streaming import StreamingScorer

COLUMNS=('spatial','patch','global','valid')


def official_video_dataset(ctx, folder, mean, std):
    import torchvision.transforms as transforms
    ds=ctx.namespace['DataLoader'](
        str(folder),
        transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]),
        resize_height=224, resize_width=224, time_step=1)
    return ds


def score_video(ctx, scorer, folder, mean, std):
    name=Path(folder).name
    ds=official_video_dataset(ctx, folder, mean, std)
    loader=torch.utils.data.DataLoader(ds,batch_size=1,shuffle=False,num_workers=0)
    scorer.reset(name)
    points={key:[] for key in COLUMNS}
    for index,batch in enumerate(tqdm(loader,desc=f'Frame scores {name}')):
        # The upstream evaluate() reads exactly batch['standard'][:,0].float().
        frame=batch['standard'][:,0].to(ctx.device).float()
        scored=scorer.step(frame,name,index)
        for key in COLUMNS:
            points[key].append(scored[key])
    return {key:np.asarray(value,dtype=np.bool_ if key=='valid' else np.float64)
            for key,value in points.items()}


def robust_scale(x):
    x=np.asarray(x,dtype=np.float64)
    x=x[np.isfinite(x)]
    if not len(x):
        raise ValueError('Normal scores are empty; check history length and training videos')
    median=float(np.median(x))
    iqr=float(np.percentile(x,75)-np.percentile(x,25))
    std=float(np.std(x))
    return {'median':median,'scale':max(iqr/1.349, 0.1*std, 1e-8),'n':int(len(x))}


def normal_calibrate(args):
    if os.environ.get("MADVIT_DISK_CALIB", "0") == "1":
        from .calibration_disk import normal_calibrate_disk
        return normal_calibrate_disk(args)
    work=Path(args.out).resolve()
    ctx, meta, _, teacher, student, predictor, mean, std, ckpt=load_temporal(work,args.device,args.workers)
    cal_folder=work/'calibration'
    cal_folder.mkdir(exist_ok=True)
    output=cal_folder/(safe_name(args.name)+'.json')
    if output.exists():
        raise FileExistsError(f'Calibration already exists: {output}')
    weights={'patch':args.patch_weight,'global':args.global_weight}
    for branch in weights:
        enabled=getattr(predictor,f'{branch}_head') is not None
        if not enabled and weights[branch]!=0:
            raise ValueError(f'{branch} branch disabled: its fusion weight must be 0')
        if not math.isfinite(weights[branch]) or weights[branch]<0:
            raise ValueError('Fusion weights must be finite and non-negative')
    if not 0 < args.topk_fraction <= 1:
        raise ValueError('topk_fraction must be (0,1]')
    scorer=StreamingScorer(SimpleNamespace(**ctx.namespace),teacher,student,predictor,ckpt['settings'],args.topk_fraction)
    accumulated={k:[] for k in ('spatial','patch','global')}
    names=[]
    try:
        for folder in sorted(Path(ctx.data_root/'train/frames').iterdir()):
            if not folder.is_dir():
                continue
            names.append(folder.name)
            scores=score_video(ctx,scorer,folder,mean,std)
            for branch in accumulated:
                if branch=='spatial' or getattr(predictor,f'{branch}_head') is not None:
                    accumulated[branch].append(scores[branch])
    finally:
        scorer.close()
    scales={k:robust_scale(np.concatenate(v)) for k,v in accumulated.items() if v}
    calibration={'checkpoint_sha256':sha256(work/'last.pt'),
                 'baseline_sha256':meta['student_sha256'],
                 'source_hashes':meta['source_hashes'],'scales':scales,
                 'weights':weights, 'topk_fraction':args.topk_fraction,
                 'normal_training_videos_used_for_scale':names,
                 'protocol':'ALL normal train videos remain available for original MAD-ViT baseline; normal scores only'}
    write_json(output,calibration)
    print('CALIBRATION:',str(output))
    return calibration


def apply_fusion(values, calibration):
    scales=calibration['scales']
    spatial=values['spatial']
    z=(spatial-scales['spatial']['median'])/scales['spatial']['scale']
    for k in ('patch','global'):
        w=calibration['weights'][k]
        if not w:
            continue
        valid=values['valid'] & np.isfinite(values[k])
        z[valid]+=w*(values[k][valid]-scales[k]['median'])/scales[k]['scale']
    return z


def auc_or_none(y,sc,valid=None):
    y=np.asarray(y,dtype=np.int64)
    sc=np.asarray(sc,dtype=np.float64)
    mask=np.isfinite(sc)
    if valid is not None:
        mask &= valid
    if mask.sum()==0 or len(np.unique(y[mask]))<2:
        return None
    return float(roc_auc_score(y[mask],sc[mask]))


def temporal_evaluate(args):
    work=Path(args.out).resolve()
    ctx,meta,_,teacher,student,predictor,mean,std,ckpt=load_temporal(work,args.device,args.workers)
    name=safe_name(args.calibration)
    calibration=read_json(work/'calibration'/(name+'.json'))
    if calibration['checkpoint_sha256']!=sha256(work/'last.pt') or calibration['baseline_sha256']!=meta['student_sha256']:
        raise ValueError('Calibration is stale; select a fresh calibration name')
    tag=safe_name(args.tag)
    dst=work/'evaluation'/tag
    fresh_dir(dst)
    baseline_eval=ctx.out/'evaluation'/tag
    baseline_summary=read_json(baseline_eval/'summary.json')
    if baseline_summary['baseline_sha256']!=meta['student_sha256']:
        raise RuntimeError('Baseline evaluation uses another student checkpoint')
    scorer=StreamingScorer(SimpleNamespace(**ctx.namespace),teacher,student,predictor,ckpt['settings'],calibration['topk_fraction'])
    chunks=[]; lines=[]; by_video={}
    try:
        for path in sorted(glob.glob(str(ctx.data_root/'test/frames/*'))):
            folder=Path(path)
            if not folder.is_dir():
                continue
            values=score_video(ctx,scorer,folder,mean,std)
            expected_file=baseline_eval/(folder.name+'.npy')
            expected=np.load(expected_file)
            if len(expected)!=len(values['spatial']):
                raise RuntimeError(f'Frame count differs from upstream official evaluator: {folder.name}: {len(expected)} vs {len(values["spatial"])}')
            # This is the fundamental regression guard that was missing previously.
            if ckpt['settings']['backbone']=='frozen':
                diff=float(np.max(np.abs(expected-values['spatial'])))
                if diff>1e-5:
                    raise RuntimeError(f'SPATIAL PARITY FAILURE in {folder.name}: max |baseline - addon| = {diff}. Do not report AUC.')
            y=np.load(ctx.data_root/'test/test_frame_mask'/(folder.name+'.npy'),allow_pickle=True).reshape(-1)
            y=y[-len(values['spatial']):].astype(np.int64)
            values['final']=apply_fusion(values,calibration)
            values['labels']=y
            if not np.isfinite(values['final']).all():
                raise FloatingPointError(f'Non-finite fusion scores in {folder.name}')
            by_video[folder.name]=values
            np.savez_compressed(dst/(folder.name+'.npz'), **values)
            lines.append({'video':folder.name,'n_frames':len(y),
                          'spatial_auc':auc_or_none(y,values['spatial']),
                          'patch_auc_valid':auc_or_none(y,values['patch'],values['valid']),
                          'global_auc_valid':auc_or_none(y,values['global'],values['valid']),
                          'final_auc':auc_or_none(y,values['final'])})
            chunks.append(values)
    finally:
        scorer.close()
    if not chunks:
        raise RuntimeError('No test videos found')
    all_values={key:np.concatenate([p[key] for p in chunks]) for key in chunks[0]}
    ref_scores={n:np.load(baseline_eval/(n+'.npy')) for n in by_video}
    ref_y,ref_x,identity=test_identity(ctx.data_root,ref_scores)
    if not np.array_equal(ref_y,all_values['labels']) or identity!=baseline_summary['test_identity']:
        raise RuntimeError('Test frames/labels mismatch upstream official baseline')
    result={'model':'tsd_rwkv','baseline_sha256':meta['student_sha256'],
            'source_hashes':meta['source_hashes'],'test_identity':identity,
            'n_frames':len(ref_y),'baseline_official_auc':baseline_summary['pooled_auc'],
            'spatial_auc':auc_or_none(ref_y,all_values['spatial']),
            'final_auc':auc_or_none(ref_y,all_values['final']),
            'patch_auc_valid':auc_or_none(ref_y,all_values['patch'],all_values['valid']),
            'global_auc_valid':auc_or_none(ref_y,all_values['global'],all_values['valid']),
            'temporal_valid_fraction':float(all_values['valid'].mean()),
            'spatial_fidelity':('strictly equal to original per-frame baseline: checked for frozen backbone'
                                if ckpt['settings']['backbone']=='frozen' else
                                'student jointly updated; baseline-equivalence NOT expected'),
            'training_settings':ckpt['settings'],'calibration':calibration}
    with (dst/'per_video.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(lines[0]))
        writer.writeheader();writer.writerows(lines)
    write_json(dst/'summary.json',result) # Marker LAST.
    print('TSD EVALUATION:',result)
    assert_sources(ctx.repo,ctx.hashes)
    return result


def compare(args):
    root=Path(args.out).resolve()
    reference=read_json(Path(args.baseline_out).resolve()/'evaluation'/safe_name(args.tag)/'summary.json')
    addon=read_json(root/'evaluation'/safe_name(args.tag)/'summary.json')
    if reference['test_identity']!=addon['test_identity'] or reference['baseline_sha256']!=addon['baseline_sha256']:
        raise ValueError('Cannot compare different frames, labels, or original student weights')
    d=float(addon['final_auc']-reference['pooled_auc'])
    record={'official_baseline_pooled_auc':reference['pooled_auc'],
            'tsd_rwkv_pooled_auc':addon['final_auc'], 'delta_auc':d,
            'addon_spatial_auc':addon['spatial_auc'],
            'patch_auc_valid':addon['patch_auc_valid'],
            'global_auc_valid':addon['global_auc_valid'],
            'n_frames':reference['n_frames'], 'test_identity':reference['test_identity']}
    write_json(root/('comparison_'+safe_name(args.tag)+'.json'),record)
    print('FAIR COMPARISON:',record)
    return record
