"""Tiny synthetic official-source equivalent; never substitutes it for real MAD-ViT."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import types
from unittest import mock, TestCase
import numpy as np
from PIL import Image
import torch
from torch import nn
from madvit_faithful.original import baseline_train, baseline_evaluate
from madvit_faithful.temporal_run import temporal_train
from madvit_faithful.reporting import normal_calibrate, temporal_evaluate, compare
from madvit_faithful.common import source_hashes

SOURCE = r'''
class Config:
 def __init__(self):
  self.data_path='default'
  self.save_path='default'
  self.valid_file='te1'
  self.image_size=224
  self.num_frames=1
  self.batch_size=2
  self.joint_epochs=1
  self.lr=.0005
  self.wd=.05
  self.train=1
  self.num_workers=0

def kaiming_init(module):
 if isinstance(module, nn.Linear):
  init.kaiming_normal_(module.weight)
  if module.bias is not None:init.zeros_(module.bias)

def multi_layer_distillation_loss(tf,tt,sf,st):
 return sum(F.kl_div(F.log_softmax(s/4,-1),F.softmax(t/4,-1),reduction='batchmean') for s,t in zip(st,tt))*8

class Teacher(nn.Module):
 def __init__(self,model_name='deit_base_distilled_patch16_224',pretrained=True):
  super(Teacher,self).__init__()
  self.vit=timm.create_model(model_name,pretrained=pretrained)
  self.vit.head=nn.Identity()
  self.random_projection=nn.Linear(self.vit.embed_dim,4)
 def forward(self,x):
  y=self.vit(x)
  t=self.random_projection(y)
  return [t], (t[:,0],t[:,1])

class Student(nn.Module):
 def __init__(self,model_name='deit_tiny_distilled_patch16_224',pretrained=False,embed_dim=4):
  super(Student,self).__init__()
  self.vit=timm.create_model(model_name,pretrained=pretrained,embed_dim=embed_dim)
  self.vit.head=nn.Identity()
  if not pretrained:self.vit.apply(kaiming_init)
 def forward(self,x):
  z=self.vit(x)
  return [z],(z[:,0],z[:,1])

def set_seed(seed):
 torch.manual_seed(seed)
 np.random.seed(seed)
 random.seed(seed)

def train_epoch(teacher,student,loader,optimizer,scheduler,scaler,config,mean,std,device):
 student.train();teacher.eval(); losses=[]
 for batch in loader:
  inputs=batch['standard'][:,0].to(device).float()
  optimizer.zero_grad()
  with torch.no_grad():tf,tt=teacher(inputs)
  sf,st=student(inputs)
  loss=multi_layer_distillation_loss(tf,tt,sf,st)
  loss.backward();optimizer.step();scheduler.step();losses.append(loss.item())
 return np.mean(losses)

def validate(teacher,student,loader,config,device):
 teacher.eval();student.eval();losses=[]
 with torch.no_grad():
  for b in loader:
   x=b['standard'][:,0].to(device).float();tf,tt=teacher(x);sf,st=student(x)
   losses.append(float(multi_layer_distillation_loss(tf,tt,sf,st)))
 labels=np.load(os.path.join(config.data_path,'test/test_frame_mask',config.valid_file+'.npy'))
 return np.mean(losses),roc_auc_score(labels[:len(losses)],losses)

def evaluate(teacher,student,config,mean,std,device):
 teacher.eval();student.eval();all_scores=[];all_labels=[]
 for folder in sorted(glob.glob(os.path.join(config.data_path,'test/frames/*'))):
  ds=DataLoader(folder, transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean=mean,std=std)]),224,224,time_step=1)
  dl=data.DataLoader(ds,batch_size=1,shuffle=False,num_workers=0)
  vals=[]
  with torch.no_grad():
   for b in dl:
    x=b['standard'][:,0].to(device).float();tf,tt=teacher(x);sf,st=student(x)
    vals.append(float(multi_layer_distillation_loss(tf,tt,sf,st)))
  name=os.path.basename(folder)
  np.save(os.path.join(config.save_path,name+'.npy'),np.asarray(vals))
  all_scores+=vals
  y=np.load(os.path.join(config.data_path,'test/test_frame_mask',name+'.npy'))
  all_labels.extend(y[-len(vals):])
 return roc_auc_score(all_labels,all_scores)

def print_config(cfg):pass

def plot_one_batch(batch,mean,std):pass

def main():
 set_seed(42)
 config=Config()
 device=torch.device('cuda:7' if torch.cuda.is_available() else 'cpu')
 teacher=Teacher(pretrained=True)
 teacher.eval().requires_grad_(False)
 teacher=nn.DataParallel(teacher,device_ids=[7]).to(device)
 student=nn.DataParallel(Student(pretrained=False),device_ids=[7]).to(device)
 train_folder=os.path.join(config.data_path,'train/frames')
 mean,std=compute_mean_and_std(train_folder,config.image_size,config.image_size,device,batch_size=config.batch_size)
 ds=DataLoader(train_folder,transforms.Compose([transforms.RandomHorizontalFlip(.5),transforms.ToTensor(),transforms.Normalize(mean,std)]),224,224,time_step=1)
 dl=data.DataLoader(ds,batch_size=config.batch_size,shuffle=True,num_workers=0,drop_last=True)
 valid_folder=os.path.join(config.data_path,'test/frames',config.valid_file)
 vds=DataLoader(valid_folder,transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean,std)]),224,224,time_step=1)
 vdl=data.DataLoader(vds,batch_size=1,shuffle=False,num_workers=0)
 optimizer=torch.optim.AdamW(student.parameters(),lr=config.lr,weight_decay=config.wd)
 scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=config.lr,steps_per_epoch=len(dl),epochs=config.joint_epochs)
 scaler=None
 for epoch in range(config.joint_epochs):
  train_epoch(teacher,student,dl,optimizer,scheduler,scaler,config,mean,std,device)
  validate(teacher,student,vdl,config,device)
  torch.save({'state_dict':student.state_dict(),'mean_std':{'mean':mean,'std':std}},os.path.join(config.save_path,'checkpoints/best_t.pth'))
  evaluate(teacher,student,config,mean,std,device)
'''

DATA = r'''
def compute_mean_and_std(folder, resize_height, resize_width, device, batch_size=2):
 return torch.tensor([.5,.5,.5]),torch.tensor([.25,.25,.25])

def np_load_frame(path, resize_height, resize_width):
 x=Image.open(path).convert('RGB').resize((resize_width,resize_height))
 return np.asarray(x), resize_height, resize_width

class DataLoader(data.Dataset):
 def __init__(self, video_folder, transform, resize_height, resize_width, time_step=1, num_pred=0, frame_step=1):
  self.paths=sorted(glob.glob(os.path.join(video_folder,'*/*.jpg')) if os.path.isdir(os.path.join(video_folder,os.listdir(video_folder)[0])) else glob.glob(os.path.join(video_folder,'*.jpg')))
  self.transform=transform
  self.resize_height=resize_height
  self.resize_width=resize_width
 def __len__(self):return len(self.paths)
 def __getitem__(self,i):
  im=Image.open(self.paths[i]).convert('RGB').resize((self.resize_width,self.resize_height))
  return {'standard':self.transform(im).unsqueeze(0)}
'''

class ToyVit(nn.Module):
 def __init__(self,dim):
  super().__init__()
  self.embed_dim=dim
  self.conv=nn.Conv2d(3,dim,1)
  self.norm=nn.LayerNorm(dim)
  self.head=nn.Linear(dim,2)
 def forward(self,x):
  z=torch.nn.functional.adaptive_avg_pool2d(self.conv(x),2).flatten(2).transpose(1,2)
  c=z.mean(1,keepdim=True)
  return self.norm(torch.cat([c,c+0.1,z],1))

class TestOfficialAlignment(TestCase):
 @classmethod
 def setUpClass(cls):
  cls.d=tempfile.TemporaryDirectory();cls.root=Path(cls.d.name)
  cls.repo=cls.root/'repo';(cls.repo/'code').mkdir(parents=True)
  (cls.repo/'code/train_val_VIT_Distillation.py').write_text(SOURCE)
  (cls.repo/'code/data_utils_norm.py').write_text(DATA)
  cls.dataset=cls.root/'dataset'
  for split,names in (('train',['tr1','tr2']),('test',['te1','te2'])):
   for name in names:
    (cls.dataset/split/'frames'/name).mkdir(parents=True)
    for i in range(5):
     v=(i*15+(8 if 'te' in name else 0)+(5 if name.endswith('2') else 0))
     arr=np.full((12,12,3),v,dtype=np.uint8)
     arr[:,i%12,:]=v+30
     Image.fromarray(arr).save(cls.dataset/split/'frames'/name/(f'{i:04d}.jpg'))
  (cls.dataset/'test/test_frame_mask').mkdir(parents=True)
  for name in ('te1','te2'):
   np.save(cls.dataset/'test/test_frame_mask'/(name+'.npy'),np.array([0,0,1,1,0]))
  cls.out=cls.root/'runs/baseline';cls.tsd=cls.root/'runs/tsd'
  cls.weights=cls.root/'pytorch_model.bin'
  torch.save(ToyVit(4).state_dict(),cls.weights)
  cls.timm=types.ModuleType('timm')
  cls.timm.create_model=lambda name,pretrained=False,embed_dim=None: ToyVit(4)
  cls.patch=mock.patch.dict('sys.modules',{'timm':cls.timm})
  cls.patch.start()

 @classmethod
 def tearDownClass(cls):
  cls.patch.stop();cls.d.cleanup()

 def test_end_to_end(self):
  before=source_hashes(self.repo)
  args=types.SimpleNamespace(repo_root=str(self.repo),data_root=str(self.dataset),
    out=str(self.out),valid_video='te1',teacher_weights=str(self.weights),
    batch_size=2,epochs=1,lr=.001,weight_decay=.05,workers=0,device='cpu')
  baseline_train(args)
  orig=baseline_evaluate(types.SimpleNamespace(baseline_out=str(self.out),tag='test',
      device='cpu',workers=0))
  self.assertEqual(orig['n_frames'],10)
  cfg=dict(epochs=1,batch_size=1,micro_batch=1,history=2,stride=1,shift=1,
    sample_step=1,hidden_dim=4,depth=1,window=1,branches='both',mask_ratio=0.,
    backbone='frozen',freeze_epochs=1,temporal_weight=.1,global_loss_weight=1.,
    lr=.001,backbone_lr=.0001,weight_decay=.01,augment=False,amp=False,seed=42,
    accumulation=1,clip_grad=5.)
  temporal_train(types.SimpleNamespace(**cfg,out=str(self.tsd),baseline_out=str(self.out),
                                   workers=0,device='cpu',resume=False))
  normal_calibrate(types.SimpleNamespace(out=str(self.tsd),workers=0,device='cpu',
       name='normal',patch_weight=.1,global_weight=.1,topk_fraction=.25))
  temporal=temporal_evaluate(types.SimpleNamespace(out=str(self.tsd),workers=0,device='cpu',
                                                   calibration='normal',tag='test'))
  result=compare(types.SimpleNamespace(out=str(self.tsd),baseline_out=str(self.out),tag='test'))
  self.assertEqual(temporal['n_frames'],orig['n_frames'])
  self.assertAlmostEqual(temporal['spatial_auc'],orig['pooled_auc'],places=8)
  self.assertEqual(before,source_hashes(self.repo))
  # Independent joint-optimization ablation is also functional.
  joint_args={**cfg,'backbone':'joint','freeze_epochs':0}
  joint_out=self.root/'runs/tsd_joint'
  temporal_train(types.SimpleNamespace(**joint_args,out=str(joint_out),baseline_out=str(self.out),
                                   workers=0,device='cpu',resume=False))
  from madvit_faithful.common import load_torch
  b=load_torch(self.out/'checkpoints/best_t.pth')['state_dict']
  j=load_torch(joint_out/'last.pt')['student']
  self.assertTrue(any(not torch.equal(value,j[key.removeprefix('module.')]) for key,value in b.items()))
