# Dual-Granularity Temporal Knowledge Distillation and Adaptive Score Refinement for UAV Video Anomaly Detection

## Overview

DG-TKASR detects anomalies in UAV videos by learning normal activity from aerial footage. It uses the preceding 12 frames to predict local patch features and global scene features. The model combines these prediction errors with spatial discrepancies and refines the resulting anomaly scores over time.

## Environment and installation

Run the following commands from the repository root in Bash on Linux with Python 3.11 and a CUDA-capable GPU. Use the [PyTorch installer](https://pytorch.org/get-started/locally/) to select a compatible CUDA build if needed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision
python -m pip install timm numpy scipy scikit-learn pandas opencv-python-headless Pillow matplotlib tqdm
```

## Pretrained teacher

Download the [distilled DeiT-Base/16 checkpoint](https://huggingface.co/timm/deit_base_distilled_patch16_224.fb_in1k/tree/main).

```bash
mkdir -p weights
curl -fL https://huggingface.co/timm/deit_base_distilled_patch16_224.fb_in1k/resolve/main/pytorch_model.bin \
  -o weights/pytorch_model.bin
```

Set `weight_path = "weights/pytorch_model.bin"` in [the teacher constructor](code/train_val_VIT_Distillation.py) before training.

## Datasets

Download [Drone-Anomaly](https://github.com/Jin-Pu/Drone-Anomaly) and [UIT-ADrone](https://uit-together.github.io/datasets/UIT-ADrone/). Use the same per-video layout for every scene and for UIT-ADrone. The training commands below use Drone-Anomaly.

```text
data/
├── Drone-Anomaly/
│   ├── Bike Roundabout/
│   │   ├── train/frames/b_s1_tr_01/000001.jpg
│   │   ├── test/frames/b_s1_te_01/000001.jpg
│   │   └── test/test_frame_mask/b_s1_te_01.npy
│   ├── Crossroads/
│   ├── Highway/
│   ├── Railway Inspection/
│   ├── Vehicle Roundabout/
│   ├── Solar Panel Inspection/
│   └── Farmland Inspection/
└── UIT-ADrone/
    ├── train/frames/
    ├── test/frames/
    └── test/test_frame_mask/
```

Store each video in a separate folder with numerically ordered JPG frames. Each test video needs a matching `<video_id>.npy` file with one label per frame in chronological order (`0` normal, `1` anomalous).

For Drone-Anomaly downloads organized as `<scene>/sequenceN/{train,test}`, set `SRC_ROOT` and `DST_ROOT` in the conversion script to the absolute paths of the raw dataset and `data/Drone-Anomaly/`, respectively, then run `python prepare_drone_anomaly_*.py`.

## Training

### Single scene (Bike Roundabout)

```bash
python -u run_madvit_stagewise.py run \
  --scenes bike --data-root data/Drone-Anomaly --device cuda:0 \
  --history 12 --mask-ratio 0.1 --temporal-weight 0.05 --hard-strength 2 \
  --output-root runs/bike_h12 --resume
```

For another scene, change `bike` and use a separate output directory. Other scene IDs are `crossroads`, `highway`, `railway`, `vehicle_roundabout`, `solar_panel`,  `farmland`and `uit`.

### All seven Drone-Anomaly scenes

```bash
python -u run_best_7scenes.py --data-root data/Drone-Anomaly --output-root runs/dg_tkasr --plan
python -u run_best_7scenes.py --data-root data/Drone-Anomaly --output-root runs/dg_tkasr
```

**Model Weights Download Link**https://pan.quark.cn/s/bd78733d289f

