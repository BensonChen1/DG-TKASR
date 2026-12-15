"""Small CPU checks for the migrated core; no official model source is bundled."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from madvit_stagewise.common import fresh_dir, repository_path
from madvit_stagewise.data import Clips
from madvit_stagewise.rwkv import TemporalPredictor, WindowRWKVBlock, partition, unpartition, wkv_step
from madvit_stagewise.source_bridge import FeatureCapture, load_api, load_vit_weights, read_definitions, target_features
from madvit_stagewise.streaming import StreamingScorer
from madvit_stagewise.temporal_run import objective


class ToyVision(nn.Module):
    """A test-only four-channel model, not an implementation of MAD-ViT."""
    def __init__(self):
        super().__init__()
        self.embed_dim = 4
        self.conv = nn.Conv2d(3, 4, 1)
        self.norm = nn.LayerNorm(4)
        self.head = nn.Linear(4, 2)

    def forward(self, images):
        patch = F.adaptive_avg_pool2d(self.conv(images), 2).flatten(2).transpose(1, 2)
        cls = patch.mean(1, keepdim=True)
        return self.norm(torch.cat([cls, cls + 0.03, patch], 1))


class ToyFeatureNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = ToyVision()

    def forward(self, images):
        raw = self.vit(images)
        return [raw], (raw[:, 0], raw[:, 1])


def toy_spatial_loss(_teacher_features, teacher_tokens, _student_features, student_tokens):
    return F.mse_loss(student_tokens[0], teacher_tokens[0])


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(41)

    def test_source_ast_skips_missing_imports_and_main_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.py"
            path.write_text(
                "import intentionally_missing_dependency\n"
                "raise RuntimeError('top level must not run')\n"
                "def kept(value):\n    return value + 7\n"
                "def ignored():\n    raise RuntimeError('not selected')\n"
                "if __name__ == '__main__':\n    ignored()\n", encoding="utf-8")
            before = path.read_bytes()
            result = read_definitions(path, {"kept"}, {})
            self.assertEqual(result["kept"](2), 9)
            self.assertNotIn("ignored", result)
            self.assertEqual(path.read_bytes(), before)

    def test_api_preserves_pretrained_flag_and_checks_timm_width(self):
        # These tiny constructor-only definitions are synthetic fixtures.
        text = """
def kaiming_init(module):
    return None
def multi_layer_distillation_loss(*args):
    return torch.tensor(0.)
class Teacher(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.vit=timm.create_model('toy_teacher', pretrained=pretrained)
class Student(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.vit=timm.create_model('toy_student', pretrained=pretrained, embed_dim=4)
"""
        calls = []
        def factory(name, pretrained=False, **kwargs):
            calls.append((name, pretrained, kwargs))
            return ToyVision()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "code").mkdir()
            (repo / "code/train_val_VIT_Distillation.py").write_text(text, encoding="utf-8")
            api = load_api(repo, timm_module=SimpleNamespace(create_model=factory))
            api.Teacher(pretrained=False)
            api.Teacher(pretrained=True)
            api.Student(pretrained=False)
        self.assertEqual([item[1] for item in calls], [False, True, False])
        self.assertEqual(calls[-1][2], {})  # Only redundant timm embed_dim was removed.

    def test_offline_teacher_loading_is_strict_except_unused_classifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pytorch_model.bin"
            source = ToyVision().state_dict()
            source["head.weight"] = torch.randn(9, 4)
            source["head.bias"] = torch.randn(9)
            torch.save({"model": {"module.vit." + k: v for k, v in source.items()}}, path)
            target = ToyVision()
            load_vit_weights(target, path)
            torch.testing.assert_close(target.conv.weight, source["conv.weight"])
            broken = dict(source)
            broken.pop("conv.weight")
            torch.save(broken, path)
            with self.assertRaisesRegex(ValueError, "compatible timm DeiT"):
                load_vit_weights(target, path)

    def test_feature_capture_is_final_norm_and_retains_student_gradients(self):
        network = ToyFeatureNet()
        capture = FeatureCapture(network)
        try:
            image = torch.randn(2, 3, 4, 4, requires_grad=True)
            result = capture(image)
            self.assertEqual(result["patch"].shape, (2, 4, 4))
            self.assertEqual(result["global"].shape, (2, 4))
            self.assertIsNone(capture.raw)
            (result["patch"] * torch.randn_like(result["patch"])).sum().backward()
            self.assertGreater(float(network.vit.conv.weight.grad.abs().sum()), 0)
        finally:
            capture.close()
        self.assertFalse(network.vit.norm._forward_hooks)

    def test_targets_use_detached_layer_norm_not_l2_or_differences(self):
        feature = torch.tensor([[1.0, 2.0, 4.0, 8.0]], requires_grad=True)
        actual = target_features({"patch": feature[:, None], "global": feature})
        expected = F.layer_norm(feature, (4,))
        torch.testing.assert_close(actual["global"], expected)
        self.assertFalse(actual["global"].requires_grad)
        self.assertGreater(float(actual["global"].norm()), 1.9)

    def test_partition_roundtrip(self):
        image = torch.randn(2, 16, 3)
        torch.testing.assert_close(unpartition(partition(image, 4, 2), 4, 2), image)

    def test_rwkv_causality_and_history_gradient(self):
        net = TemporalPredictor(student_dim=4, teacher_dim=6, hidden_dim=8,
                                depth=2, grid=2, window=2, branches="both", mask_ratio=0).eval()
        patch = torch.randn(1, 3, 4, 4, requires_grad=True)
        global_feature = torch.randn(1, 3, 4, requires_grad=True)
        prediction = net(patch[:, :2], global_feature[:, :2])
        all_predictions = net(patch, global_feature, return_all=True)
        torch.testing.assert_close(prediction["patch"], all_predictions[1]["patch"])
        torch.testing.assert_close(prediction["global"], all_predictions[1]["global"])
        all_predictions[-1]["patch"].square().mean().backward()
        self.assertGreater(float(patch.grad[:, 0].abs().sum()), 0)

    def test_masked_wkv_does_not_write_or_decay(self):
        state = (torch.tensor([[[2.0, 6.0]]]), torch.tensor([[[1.0, 2.0]]]),
                 torch.tensor([[[-1.0, 1.0]]]))
        read, updated = wkv_step(torch.randn(1, 1, 2), torch.randn(1, 1, 2),
                                 torch.zeros(1, 1, 1, dtype=torch.bool), state,
                                 torch.ones(1, 2), torch.zeros(1, 2))
        torch.testing.assert_close(read, state[0] / state[1])
        for old, new in zip(state, updated):
            torch.testing.assert_close(old, new)

    def test_masked_content_cannot_bypass_residual_or_channel_paths(self):
        block = WindowRWKVBlock(4, 2, 2)
        first = torch.randn(1, 4, 4)
        _, state = block.step(first)
        keep = torch.zeros(1, 4, 1, dtype=torch.bool)
        a, next_a = block.step(torch.randn_like(first), state, keep)
        b, next_b = block.step(torch.randn_like(first) * 100, state, keep)
        torch.testing.assert_close(a, b)
        for old, next_value in zip(state["memory"], next_a["memory"]):
            torch.testing.assert_close(old, next_value)
        torch.testing.assert_close(next_a["prev_input"], next_b["prev_input"])

    def test_clip_boundaries_stride_and_future_target(self):
        videos = [{"name": "one", "frames": [str(i) for i in range(12)]},
                  {"name": "two", "frames": [str(i + 50) for i in range(12)]}]
        dataset = Clips(videos, lambda value, flip=False: value,
                        history=3, stride=2, shift=1, sample_step=2)
        for index in range(len(dataset)):
            video, history, target = dataset.indices(index)
            self.assertEqual([b - a for a, b in zip(history, history[1:])], [2, 2])
            self.assertEqual(target, history[-1] + 1)
            self.assertLess(target, len(videos[video]["frames"]))

    def test_frozen_and_joint_objectives_preserve_original_scaling(self):
        for freeze in (True, False):
            teacher, student = ToyFeatureNet(), ToyFeatureNet()
            predictor = TemporalPredictor(4, 4, hidden_dim=4, depth=1,
                                          grid=2, window=1, mask_ratio=0)
            teacher_capture, student_capture = FeatureCapture(teacher), FeatureCapture(student)
            ctx = SimpleNamespace(device=torch.device("cpu"),
                                  namespace={"multi_layer_distillation_loss": toy_spatial_loss})
            cfg = {"micro_batch": 1, "global_loss_weight": 1.0, "temporal_weight": 0.1}
            batch = {"history": torch.randn(1, 3, 3, 4, 4), "target": torch.randn(1, 3, 4, 4)}
            try:
                loss, parts = objective(batch, ctx, teacher, student, predictor, cfg,
                                        freeze, teacher_capture, student_capture)
                expected = parts["temporal"] if freeze else parts["spatial"] + 0.1 * parts["temporal"]
                self.assertAlmostEqual(float(loss.detach()), expected, places=6)
                loss.backward()
                self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
                if freeze:
                    self.assertEqual(parts["spatial"], 0)
                    self.assertTrue(all(parameter.grad is None for parameter in student.parameters()))
                else:
                    self.assertGreater(float(student.vit.conv.weight.grad.abs().sum()), 0)
                self.assertTrue(any(parameter.grad is not None for parameter in predictor.parameters()))
            finally:
                teacher_capture.close()
                student_capture.close()

    def test_streaming_warmup_and_video_reset(self):
        teacher, student = ToyFeatureNet(), ToyFeatureNet()
        predictor = TemporalPredictor(4, 4, hidden_dim=4, depth=1,
                                      grid=2, window=1, mask_ratio=0)
        scorer = StreamingScorer(SimpleNamespace(multi_layer_distillation_loss=toy_spatial_loss),
                                  teacher, student, predictor,
                                  {"history": 2, "stride": 1, "shift": 1}, topk_fraction=0.1)
        try:
            results = [scorer.step(torch.randn(1, 3, 4, 4), "first", i) for i in range(4)]
            self.assertEqual([result["valid"] for result in results], [False, False, True, True])
            self.assertTrue(np.isfinite(results[2]["patch"]))
            self.assertFalse(scorer.step(torch.randn(1, 3, 4, 4), "second", 0)["valid"])
            with self.assertRaisesRegex(ValueError, "consecutively"):
                scorer.step(torch.randn(1, 3, 4, 4), "second", 2)
        finally:
            scorer.close()

    def test_repo_relative_paths_and_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            self.assertEqual(repository_path(repo, "weights/pytorch_model.bin"),
                             repo / "weights/pytorch_model.bin")
            output = Path(tmp) / "run"
            fresh_dir(output)
            (output / "preserve.txt").write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                fresh_dir(output)
            self.assertEqual((output / "preserve.txt").read_text(), "existing")
            with self.assertRaises(FileExistsError):
                fresh_dir(output / "preserve.txt")

    def test_cli_module_entry_point(self):
        package_root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, "-m", "madvit_stagewise.cli", "--help"],
                                cwd=package_root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ST-RWKV", result.stdout)
        self.assertIn("verify-source", result.stdout)


if __name__ == "__main__":
    unittest.main()
