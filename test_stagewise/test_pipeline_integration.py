"""Run the complete stagewise CLI on synthetic original-source-compatible data.

This is an integration fixture, NOT the real MAD-ViT model or a benchmark. The
original-function-shaped fixture is inherited from the historical package's
alignment test; all production stage modules and subprocess orchestration are
executed unchanged. A temporary sitecustomize installs tiny timm only in child
test processes, so the test neither downloads pretrained weights nor edits a
user's code/ tree or Python environment.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

SOURCE = r"""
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

"""

DATA = r"""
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

"""

TINY_MODEL = r"""import torch
from torch import nn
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

"""


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


class TinyFixture:
    """Isolated dataset/source/weights, plus a child-process-only tiny model."""

    def __init__(self, root, package):
        self.root = Path(root)
        self.package = Path(package)
        self.repo = self.root / "original_repo"
        self.code = self.repo / "code"
        self.code.mkdir(parents=True)
        (self.code / "train_val_VIT_Distillation.py").write_text(SOURCE, encoding="utf-8")
        (self.code / "data_utils_norm.py").write_text(DATA, encoding="utf-8")
        self.original_hashes = {path.name: file_digest(path) for path in self.code.glob("*.py")}
        self.data_root = self.root / "dataset_madvit" / "Drone-Anomaly"
        self.scene_root = self.data_root / "Bike Roundabout"
        self.train_names = ("b_s1_tr_01", "b_s1_tr_02")
        self.test_names = ("b_s1_te_01", "b_s1_te_02")
        for split, names, frames in (
            ("train", self.train_names, 80),
            ("test", self.test_names, 40),
        ):
            for video_number, name in enumerate(names):
                folder = self.scene_root / split / "frames" / name
                folder.mkdir(parents=True)
                yy, xx = np.mgrid[:12, :12]
                for index in range(frames):
                    value = (30 + 2 * index + 7 * video_number) % 180
                    rgb = np.stack((value + xx * 2, value + yy * 3,
                                    value + ((xx + index) % 12) * 4), axis=-1).astype(np.uint8)
                    rgb[:, index % 12, :] = np.minimum(rgb[:, index % 12, :].astype(int) + 25, 255)
                    Image.fromarray(rgb).save(folder / ("%04d.jpg" % index))
                if split == "test":
                    labels = np.zeros(frames, dtype=np.int64)
                    labels[12:25] = 1
                    label_folder = self.scene_root / "test" / "test_frame_mask"
                    label_folder.mkdir(parents=True, exist_ok=True)
                    np.save(label_folder / (name + ".npy"), labels)
        self.weights = self.repo / "weights" / "pytorch_model.bin"
        self.weights.parent.mkdir()
        namespace = {}
        exec(TINY_MODEL, namespace)
        torch.manual_seed(19)
        torch.save(namespace["ToyVit"](4).state_dict(), self.weights)
        self.stub_dir = self.root / "test_only_imports"
        self.stub_dir.mkdir()
        installation = (
            TINY_MODEL
            + "\nimport importlib.machinery, sys, types\n"
              "tiny_timm = types.ModuleType('timm')\n"
              "tiny_timm.__spec__ = importlib.machinery.ModuleSpec('timm', loader=None)\n"
              "tiny_timm.__version__ = '0.9.16-synthetic-test'\n"
              "tiny_timm.create_model = lambda name, pretrained=False, **kwargs: ToyVit(4)\n"
              "sys.modules['timm'] = tiny_timm\n"
        )
        (self.stub_dir / "sitecustomize.py").write_text(installation, encoding="utf-8")
        self.environment = dict(os.environ)
        self.environment["PYTHONPATH"] = os.pathsep.join(
            [str(self.stub_dir), str(self.package)]
            + ([self.environment["PYTHONPATH"]] if self.environment.get("PYTHONPATH") else [])
        )
        self.environment.update({
            "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
        })

    def cli(self, arguments, log_name):
        command = [sys.executable, "-u", str(self.package / "run_madvit_stagewise.py"), *map(str, arguments)]
        result = subprocess.run(
            command, cwd=self.package, env=self.environment, text=True,
            encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=600,
        )
        (self.root / log_name).write_text(result.stdout, encoding="utf-8")
        if result.returncode:
            raise AssertionError(
                "Synthetic full-pipeline command failed (exit %s):\n%s\n%s"
                % (result.returncode, " ".join(command), result.stdout[-18000:])
            )
        return result.stdout

    def training_args(self, output):
        return [
            "run", "--repo-root", self.repo, "--data-root", self.data_root,
            "--teacher-weights", self.weights, "--output-root", output,
            "--scenes", "bike", "--device", "cpu", "--workers", "0",
            "--baseline-epochs", "1", "--joint-epochs", "2", "--freeze-epochs", "1",
            "--baseline-batch-size", "4", "--joint-batch-size", "2", "--micro-batch", "2",
            "--train-pairs", "8", "--val-pairs", "8", "--gate-epochs", "2",
            "--gate-patience", "2", "--gaussian-epochs", "2", "--gaussian-patience", "2",
            "--gaussian-window", "32", "--gaussian-max-windows", "8",
            "--gaussian-max-val-windows", "8",
        ]

    def assert_source_unchanged(self, testcase):
        testcase.assertEqual(
            self.original_hashes,
            {path.name: file_digest(path) for path in self.code.glob("*.py")},
        )


class TestPipelineIntegration(unittest.TestCase):
    """Full synthetic execution proves code plumbing, not real-data AUROC."""

    @classmethod
    def setUpClass(cls):
        cls.package = Path(__file__).resolve().parents[1]

    def _weight_snapshot(self, output):
        root = Path(output)
        selected = list(root.glob("models/bike/baseline/**/*.pt"))
        selected += list(root.glob("models/bike/baseline/**/*.pth"))
        selected += list(root.glob("models/bike/tsd_joint/*.pt"))
        selected += list(root.glob("score_cache/bike/joint/**/*.npz"))
        selected += list(root.glob("fusion_pairs/bike/joint/pairs/*.npz"))
        selected += list(root.glob("hardsmooth/bike/joint/gate.npz"))
        selected += list(root.glob("gaussian_rankv2/bike/joint/centered/sigma.json"))
        self.assertGreater(len(selected), 8)
        return {str(path.relative_to(root)): file_digest(path) for path in selected}

    def _check_outputs(self, fixture, output, model_root=None):
        output = Path(output)
        models = Path(model_root) if model_root is not None else output / "models"
        baseline = models / "bike" / "baseline"
        joint = models / "bike" / "tsd_joint"
        self.assertTrue(read_json(baseline / "baseline_meta.json")["complete"])
        # These are genuine stage outputs, not fixture-created success markers.
        self.assertTrue((baseline / "teacher_full.pt").is_file())
        self.assertTrue((baseline / "checkpoints" / "best_t.pth").is_file())
        self.assertTrue((joint / "last.pt").is_file())
        calibration = read_json(joint / "calibration" / "normal.json")
        self.assertEqual(calibration["checkpoint_sha256"], file_digest(joint / "last.pt"))
        self.assertEqual(set(calibration["scales"]), {"spatial", "patch", "global"})
        cache = output / "score_cache" / "bike" / "joint"
        self.assertEqual(
            {p.stem for p in (cache / "normal_scores").glob("*.npz")}, set(fixture.train_names)
        )
        pairs = output / "fusion_pairs" / "bike" / "joint"
        prepared = read_json(pairs / "prepare.json")
        split = prepared["prepare"]["split"]
        self.assertTrue(set(split["train_videos"]).isdisjoint(split["val_videos"]))
        self.assertTrue(set(split["train_videos"] + split["val_videos"]).issubset(fixture.train_names))
        for fold in ("train", "val"):
            with np.load(pairs / "pairs" / (fold + ".npz"), allow_pickle=False) as data:
                self.assertEqual(data["X_normal"].shape[0], 8)
                self.assertEqual(data["X_normal"].shape, data["X_pseudo"].shape)
                self.assertEqual(data["z_normal"].shape, (8, 3))
                self.assertTrue(np.isfinite(data["X_pseudo"]).all())
        gate = output / "hardsmooth" / "bike" / "joint"
        self.assertTrue((gate / "gate.npz").is_file())
        gaussian = output / "gaussian_rankv2" / "bike" / "joint" / "centered"
        sigma = read_json(gaussian / "sigma.json")
        self.assertTrue(0.5 < sigma["sigma"] < 12.0)
        self.assertEqual(sigma["mode"], "centered")
        metrics = read_json(gaussian / "evaluation" / "metrics.json")
        self.assertTrue(0.0 <= metrics["metrics"]["learned_gaussian"]["auc"] <= 1.0)
        videos = read_rows(gaussian / "evaluation" / "per_video.csv")
        self.assertEqual({row["video"] for row in videos}, set(fixture.test_names))
        self.assertEqual(sum(int(row["n_frames"]) for row in videos), 80)
        # Each scene must already have final evaluation before global summary.
        for filename in ("summary_all.csv", "mean_metrics.csv", "summary_7scenes.csv"):
            self.assertTrue((output / filename).is_file(), filename)
            self.assertGreater(len(read_rows(output / filename)), 0)
        summary = read_rows(output / "summary_all.csv")
        self.assertTrue(any(row.get("method") == "learned_gaussian" for row in summary))
        for path in (gaussian / "evaluation" / "scores").glob("*.npz"):
            with np.load(path, allow_pickle=False) as scores:
                self.assertEqual(len(scores["labels"]), 40)
                self.assertTrue(np.isfinite(scores["learned_gaussian"]).all())
                # Invalid warmup frames retain their unfiltered gate scores.
                np.testing.assert_allclose(
                    scores["learned_gaussian"][~scores["valid"]],
                    scores["original"][~scores["valid"]],
                )
        fixture.assert_source_unchanged(self)

    def test_full_chain_resume_evaluate_and_reuse_existing_model_weights(self):
        self.assertTrue((self.package / "run_madvit_stagewise.py").is_file())
        with tempfile.TemporaryDirectory(prefix="madvit_stagewise_integration_") as temporary:
            fixture = TinyFixture(temporary, self.package)
            output = fixture.root / "run"
            fixture.cli(fixture.training_args(output), "fresh.log")
            self._check_outputs(fixture, output)
            weights = self._weight_snapshot(output)
            # Joint's trainable phase really updates the original student; this
            # is the old absolute-teacher-feature pipeline, not a new teacher.
            original = torch.load(output / "models/bike/baseline/checkpoints/best_t.pth", map_location="cpu", weights_only=False)
            joint = torch.load(output / "models/bike/tsd_joint/last.pt", map_location="cpu", weights_only=False)
            self.assertTrue(any(
                not torch.equal(value, joint["student"][key.removeprefix("module.")])
                for key, value in original["state_dict"].items()
            ))
            resumed = fixture.cli(fixture.training_args(output) + ["--resume"], "resume.log")
            self.assertIn("SKIP", resumed.upper())
            self.assertEqual(weights, self._weight_snapshot(output))
            fixture.cli([
                "evaluate", "--output-root", output, "--scenes", "bike",
                "--device", "cpu", "--workers", "0",
            ], "evaluate.log")
            self.assertEqual(weights, self._weight_snapshot(output))
            self._check_outputs(fixture, output)
            reuse_output = fixture.root / "reuse_run"
            fixture.cli(
                fixture.training_args(reuse_output) + ["--reuse-model-root", output / "models"],
                "reuse.log",
            )
            self._check_outputs(fixture, reuse_output, output / "models")
            self.assertEqual(weights, self._weight_snapshot(output))

    def test_historical_feature_target_and_score_formulas(self):
        from madvit_stagewise.source_bridge import target_features
        from madvit_stagewise.gaussian_rankv2 import LearnableGaussian, gaussian_numpy
        # The historical temporal task predicts the absolute future teacher
        # feature after LayerNorm; it does not use the newer delta-target task.
        future = {
            "patch": torch.tensor([[[1.0, 2.0, 4.0], [3.0, 1.0, 2.0]]], requires_grad=True),
            "global": torch.tensor([[3.0, 1.0, 5.0]], requires_grad=True),
        }
        targets = target_features(future)
        for branch, value in future.items():
            expected = torch.nn.functional.layer_norm(value.float(), (value.shape[-1],))
            torch.testing.assert_close(targets[branch], expected)
            self.assertFalse(targets[branch].requires_grad)
        # Fitted sigma inference uses the same support and boundaries as training.
        for mode in ("centered", "causal"):
            model = LearnableGaussian(mode=mode)
            track = torch.tensor([[0.1, 0.4, 1.2, 0.3, -0.2, 0.8]], dtype=torch.float64)
            actual = model(track).detach().numpy()[0]
            expected = gaussian_numpy(track.numpy()[0], float(model.sigma().detach()), mode, model.radius)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_two_scene_plan_finishes_each_evaluation_before_next_scene(self):
        with tempfile.TemporaryDirectory(prefix="madvit_stagewise_plan_") as temporary:
            fixture = TinyFixture(temporary, self.package)
            shutil.copytree(fixture.scene_root, fixture.data_root / "Crossroads")
            output = fixture.root / "dry_run"
            trace = fixture.cli(
                fixture.training_args(output) + ["--scenes", "bike,crossroads", "--dry-run"],
                "two_scene_plan.log",
            )
            first_final = trace.index("[STEP] bike: gaussian_evaluate")
            second_scene = trace.index("[SCENE] crossroads")
            self.assertLess(first_final, second_scene)
            self.assertIn("[STEP] crossroads: gaussian_evaluate", trace)
            self.assertFalse(output.exists(), "dry-run must not create a run or checkpoint tree")
            fixture.assert_source_unchanged(self)


if __name__ == "__main__":
    unittest.main()

