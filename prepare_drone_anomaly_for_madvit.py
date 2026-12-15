import os
import shutil
from pathlib import Path

# 原始 Kaggle 数据根目录
SRC_ROOT = Path("/root/autodl-tmp/MAD-ViT/dataset/Drone-Anomaly")

# 适配后给 MAD-ViT 用的数据根目录
DST_ROOT = Path("/root/autodl-tmp/MAD-ViT/dataset_madvit/Drone-Anomaly")

def safe_symlink(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    os.symlink(src, dst)

def safe_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    shutil.copy2(src, dst)

scenes = sorted([p for p in SRC_ROOT.iterdir() if p.is_dir()])

for scene_dir in scenes:
    scene_name = scene_dir.name
    seq_dirs = sorted([p for p in scene_dir.iterdir() if p.is_dir() and p.name.startswith("sequence")])

    for seq_dir in seq_dirs:
        seq_name = seq_dir.name  # e.g. sequence1
        seq_num = seq_name.replace("sequence", "")  # e.g. "1"

        src_train = seq_dir / "train"
        src_test = seq_dir / "test"

        dst_train_frames = DST_ROOT / scene_name / "train" / "frames"
        dst_test_frames = DST_ROOT / scene_name / "test" / "frames"
        dst_test_mask = DST_ROOT / scene_name / "test" / "test_frame_mask"

        # 处理 train 视频目录
        if src_train.exists():
            train_vids = sorted([p for p in src_train.iterdir() if p.is_dir()])
            for vid_dir in train_vids:
                vid_id = vid_dir.name.zfill(2)
                dst_vid = dst_train_frames / f"b_s{seq_num}_tr_{vid_id}"
                safe_symlink(vid_dir, dst_vid)

        # 处理 test 视频目录
        if src_test.exists():
            test_vids = sorted([p for p in src_test.iterdir() if p.is_dir()])
            for vid_dir in test_vids:
                vid_id = vid_dir.name.zfill(2)
                dst_vid = dst_test_frames / f"b_s{seq_num}_te_{vid_id}"
                safe_symlink(vid_dir, dst_vid)

                # 对应标签文件
                npy_file = src_test / f"{vid_dir.name}.npy"
                if npy_file.exists():
                    dst_npy = dst_test_mask / f"b_s{seq_num}_te_{vid_id}.npy"
                    safe_copy(npy_file, dst_npy)

print("Done! Adapted dataset saved to:", DST_ROOT)