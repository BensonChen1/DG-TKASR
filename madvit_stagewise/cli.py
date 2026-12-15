"""Official MAD-ViT and migrated Stagewise ST-RWKV command line interface."""
import argparse
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
from .common import assert_sources, read_json, source_hashes


def parser():
    project_root = str(Path(__file__).resolve().parents[1])
    p=argparse.ArgumentParser(description='MAD-ViT Stagewise: official baseline + original Faithful-v2 ST-RWKV. Never edits code/.')
    commands=p.add_subparsers(dest='command',required=True)
    a=commands.add_parser('doctor',help='Check original source symbols and model shapes')
    a.add_argument('--repo-root',default=project_root)
    a.add_argument('--device',default='cpu')
    a=commands.add_parser('selftest',help='Run synthetic code tests')
    a.add_argument('--verbose',action='store_true')
    a=commands.add_parser('train',help='Choose --model original or tsd_rwkv')
    a.add_argument('--model',required=True,choices=['original','tsd_rwkv'])
    a.add_argument('--repo-root',default=project_root)
    a.add_argument('--data-root',help='Absolute path, or a path relative to --repo-root')
    a.add_argument('--baseline-out')
    a.add_argument('--out',required=True)
    a.add_argument('--teacher-weights',default='weights/pytorch_model.bin',help='Absolute path, or a path relative to --repo-root')
    a.add_argument('--valid-video',help='REQUIRED for original; match original Config.valid_file')
    a.add_argument('--batch-size',type=int,default=None)
    a.add_argument('--micro-batch',type=int,default=2)
    a.add_argument('--epochs',type=int,default=None)
    a.add_argument('--lr',type=float,default=None)
    a.add_argument('--backbone-lr',type=float,default=1e-5)
    a.add_argument('--weight-decay',type=float,default=None)
    a.add_argument('--workers',type=int,default=None)
    a.add_argument('--device',default='cuda:0')
    a.add_argument('--seed',type=int,default=42)
    a.add_argument('--history',type=int,default=8)
    a.add_argument('--stride',type=int,default=1)
    a.add_argument('--shift',type=int,default=1)
    a.add_argument('--sample-step',type=int,default=4)
    a.add_argument('--hidden-dim',type=int,default=96)
    a.add_argument('--depth',type=int,default=2)
    a.add_argument('--window',type=int,default=2)
    a.add_argument('--branches',choices=['both','patch','global'],default='both')
    a.add_argument('--mask-ratio',type=float,default=0.3)
    a.add_argument('--backbone',choices=['frozen','joint'],default='frozen')
    a.add_argument('--freeze-epochs',type=int,default=3)
    a.add_argument('--temporal-weight',type=float,default=0.1)
    a.add_argument('--global-loss-weight',type=float,default=1.0)
    a.add_argument('--accumulation',type=int,default=1)
    a.add_argument('--clip-grad',type=float,default=5.0)
    a.add_argument('--augment',action='store_true')
    a.add_argument('--amp',action='store_true')
    a.add_argument('--resume',action='store_true')

    a=commands.add_parser('calibrate',help='Calibrate temporal residual using normal TRAIN videos only')
    a.add_argument('--out',required=True)
    a.add_argument('--name',default='normal')
    a.add_argument('--topk-fraction',type=float,default=0.1)
    a.add_argument('--patch-weight',type=float,default=0.1)
    a.add_argument('--global-weight',type=float,default=0.1)
    a.add_argument('--workers',type=int,default=None)
    a.add_argument('--device',default='cuda:0')
    a=commands.add_parser('evaluate',help='Choose original official evaluate or added time score')
    a.add_argument('--model',required=True,choices=['original','tsd_rwkv'])
    a.add_argument('--baseline-out')
    a.add_argument('--out')
    a.add_argument('--calibration',default='normal')
    a.add_argument('--tag',default='test')
    a.add_argument('--workers',type=int,default=None)
    a.add_argument('--device',default='cuda:0')

    a=commands.add_parser('compare',help='Only compare same original checkpoint and same test frame labels')
    a.add_argument('--baseline-out',required=True)
    a.add_argument('--out',required=True)
    a.add_argument('--tag',default='test')
    a=commands.add_parser('verify-source',help='Verify original code/ has not changed since training')
    a.add_argument('--baseline-out',required=True)
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.command=='selftest':
        suite=unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/'tests_stagewise'),pattern='test_*.py')
        result=unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite)
        return 0 if result.wasSuccessful() else 1
    if args.command=='doctor':
        from .source_bridge import load_api
        from .common import device_from
        repo=Path(args.repo_root).resolve()
        hashes=source_hashes(repo)
        api=load_api(repo)
        device=device_from(args.device)
        s=api.Student(pretrained=False).to(device)
        t=api.Teacher(pretrained=False).to(device)
        with torch.no_grad():
            x=torch.zeros(1,3,224,224,device=device)
            sf,st=s(x);tf,tt=t(x)
            v=api.multi_layer_distillation_loss(tf,tt,sf,st)
        print({'source_files':len(hashes),'student_dim':s.vit.embed_dim,
               'teacher_dim':t.vit.embed_dim,'original_loss_smoke':float(v),
               'device':str(device)})
        assert_sources(repo,hashes)
        return 0
    if args.command=='train':
        if args.model=='original':
            if not args.data_root or not args.valid_video:
                raise ValueError('Original training requires --data-root and --valid-video from the original Config')
            if args.resume:
                raise ValueError('Original upstream main() does not implement resume; start a new run')
            args.epochs=15 if args.epochs is None else args.epochs
            args.batch_size=64 if args.batch_size is None else args.batch_size
            args.lr=5e-4 if args.lr is None else args.lr
            args.weight_decay=0.05 if args.weight_decay is None else args.weight_decay
            from .original import baseline_train
            baseline_train(args)
        else:
            if not args.baseline_out:
                raise ValueError('Added model requires --baseline-out created by --model original')
            args.epochs=20 if args.epochs is None else args.epochs
            args.batch_size=2 if args.batch_size is None else args.batch_size
            args.lr=1e-4 if args.lr is None else args.lr
            args.weight_decay=0.01 if args.weight_decay is None else args.weight_decay
            from .temporal_run import temporal_train
            temporal_train(args)
        return 0
    if args.command=='evaluate':
        if args.model=='original':
            if not args.baseline_out:
                raise ValueError('Original evaluate requires --baseline-out')
            from .original import baseline_evaluate
            baseline_evaluate(args)
        else:
            if not args.out:
                raise ValueError('Temporal evaluate requires --out')
            from .reporting import temporal_evaluate
            temporal_evaluate(args)
        return 0
    if args.command=='calibrate':
        from .reporting import normal_calibrate
        normal_calibrate(args)
        return 0
    if args.command=='compare':
        from .reporting import compare
        compare(args)
        return 0
    if args.command=='verify-source':
        meta=read_json(Path(args.baseline_out)/'baseline_meta.json')
        assert_sources(Path(meta['repo_root']),meta['source_hashes'])
        print('ORIGINAL SOURCE UNCHANGED:', len(meta['source_hashes']), 'Python files')
        return 0
    raise RuntimeError('Unknown command')


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, FileNotFoundError, ValueError, FileExistsError, KeyError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(1)
