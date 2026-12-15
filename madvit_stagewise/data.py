"""Additional temporal-only data sampler.

The upstream baseline never calls this sampler: it uses its *own* DataLoader.
This module reads ALL normal training videos, enforces video boundaries and
builds causal histories plus a future teacher target.
"""
from __future__ import annotations
import random
import re
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def natural_key(path: Path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', path.name)]


def discover(root: Path, split: str):
    root=Path(root)
    location=root/split/'frames'
    if not location.is_dir():
        raise FileNotFoundError(f'Missing split: {location}')
    videos=[]
    for folder in sorted([p for p in location.iterdir() if p.is_dir()],key=natural_key):
        frames = sorted(
            [
                p for p in folder.iterdir()
                if p.suffix.lower() in ('.jpg', '.jpeg', '.tif', '.tiff')
            ],
            key=natural_key
        )
        if not frames:
            raise ValueError(f'Empty video or no .jpg files: {folder}')
        videos.append({'name':folder.name,'frames':[str(p.relative_to(root)) for p in frames]})
    if not videos:
        raise ValueError(f'No per-video folders in {location}')
    return videos


def read_rgb(path:Path,size:int):
    # Official data_utils_norm.np_load_frame uses cv2.imread, BGR->RGB and cv2.resize.
    raw=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(f'Unreadable image: {path}')
    rgb=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
    resized=cv2.resize(rgb,(size,size),interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(resized.copy()).permute(2,0,1).float().div_(255.0)


class FrameTransform:
    def __init__(self,root,mean,std,image_size=224):
        self.root=Path(root)
        self.mean=torch.as_tensor(mean,dtype=torch.float32).clone().view(3,1,1)
        self.std=torch.as_tensor(std,dtype=torch.float32).clone().view(3,1,1)
        self.size=image_size
        if (self.std<=0).any():
            raise ValueError('Original normalization std must be positive')

    def __call__(self,relative,flip=False):
        x=read_rgb(self.root/relative,self.size)
        if flip:
            x=x.flip(-1)
        return (x-self.mean)/self.std


class Clips(Dataset):
    def __init__(self,videos,transform,history=8,stride=1,shift=1,sample_step=4,augment=False):
        if min(history,stride,shift,sample_step)<1:
            raise ValueError('history, stride, shift and sample_step must be >= 1')
        self.videos,self.transform=videos,transform
        self.history,self.stride,self.shift=history,stride,shift
        self.augment=augment
        span=(history-1)*stride+shift
        self.samples=[(vi,start) for vi,v in enumerate(videos)
                      for start in range(0,len(v['frames'])-span,sample_step)]
        if not self.samples:
            raise ValueError(f'No valid video clips. Need >= {span+1} frames per video.')

    def indices(self,index):
        vi,start=self.samples[index]
        h=[start+j*self.stride for j in range(self.history)]
        return vi,h,h[-1]+self.shift

    def __len__(self):
        return len(self.samples)

    def __getitem__(self,index):
        vi,hs,target=self.indices(index)
        names=self.videos[vi]['frames']
        flip=self.augment and random.random()<0.5
        return {'history':torch.stack([self.transform(names[h],flip) for h in hs]),
                'target':self.transform(names[target],flip)}
