"""Synthetic checks for the unchanged SSTF math and recoverable score caches.

These fixtures exercise correctness and provenance; they are not MAD-ViT
accuracy experiments and require no original images or pretrained weights.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from madvit_stagewise import fusion, hardsmooth, score_cache


def unit_calibration():
    return {"scales": {key: {"median": 0.0, "scale": 1.0}
                       for key in fusion.SCORE_KEYS},
            "weights": {"patch": 0.2, "global": 0.1}}


def raw_sequence(offset=0.0):
    spatial = np.arange(1.0, 9.0) + offset
    valid = np.array([False, True, True, True, True, True, True, True])
    patch_error, global_error = spatial * 0.3, spatial * 0.2
    patch_persistence, global_persistence = spatial * 0.4, spatial * 0.5
    for item in (patch_error, global_error, patch_persistence, global_persistence):
        item[~valid] = np.nan
    return {"spatial": spatial, "patch": patch_error, "global": global_error,
            "patch_persistence": patch_persistence,
            "global_persistence": global_persistence, "valid": valid}


class FusionMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(71)

    def test_four_experts_preserve_original_fixed_fusion_and_checkpoint(self):
        self.assertEqual(len(fusion.FEATURE_NAMES), 15)
        net = fusion.FourExpertGate(15, 8)
        x, z = torch.randn(9, 15), torch.randn(9, 3)
        bp, bg = 0.2, 0.1
        score, alpha, wp, wg = net(x, z, bp, bg)
        torch.testing.assert_close(alpha, torch.full((9, 4), 0.25))
        torch.testing.assert_close(wp, torch.full((9,), bp))
        torch.testing.assert_close(wg, torch.full((9,), bg))
        torch.testing.assert_close(score, z[:, 0] + bp * z[:, 1] + bg * z[:, 2])
        with torch.no_grad():
            net.net[-1].weight.copy_(torch.randn_like(net.net[-1].weight))
        score, alpha, wp, wg = net(x, z, bp, bg)
        experts = torch.stack((z[:, 0], z[:, 0] + 2 * bp * z[:, 1],
                               z[:, 0] + 2 * bg * z[:, 2],
                               z[:, 0] + 2 * bp * z[:, 1] + 2 * bg * z[:, 2]), 1)
        torch.testing.assert_close(score, (alpha * experts).sum(1))
        self.assertTrue(bool(((wp >= 0) & (wp <= 2 * bp)).all()))
        self.assertTrue(bool(((wg >= 0) & (wg <= 2 * bg)).all()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gate.npz"
            fusion.save_net(path, net)
            loaded = fusion.load_net(path, 15, 8)
            torch.testing.assert_close(loaded(x, z, bp, bg)[0], score)
            self.assertEqual(set(net.state_dict()), set(loaded.state_dict()))

    def test_fifteen_features_are_causal_and_reset_after_invalid_frames(self):
        raw = raw_sequence()
        raw["valid"][4] = False
        x, z, valid = fusion.build_features(raw, unit_calibration())
        self.assertEqual(x.shape, (8, 15))
        self.assertEqual(z.dtype, np.float64)
        np.testing.assert_array_equal(x[~valid], 0)
        # The short trend includes the current frame, and resets at index 4.
        self.assertAlmostEqual(float(x[3, 12]), 4.0 - np.mean([2., 3., 4.]))
        self.assertEqual(float(x[5, 12]), 0.0)
        self.assertAlmostEqual(float(x[6, 12]), 7.0 - np.mean([6., 7.]))
        self.assertAlmostEqual(float(x[2, 7]), np.log((1.2 + 1e-8) / (0.9 + 1e-8)), places=6)
        changed = {key: value.copy() for key, value in raw.items()}
        for key in fusion.SCORE_KEYS + fusion.PERSIST_KEYS:
            changed[key][6:] += 100.0
        changed_x, _, _ = fusion.build_features(changed, unit_calibration())
        np.testing.assert_array_equal(x[:6], changed_x[:6])

    def test_base_loss_is_ranking_gain_normal_and_weight_anchor(self):
        net = fusion.FourExpertGate(15, 8)
        with torch.no_grad():
            net.net[-1].bias.copy_(torch.tensor([0.1, 0.7, -0.4, 0.9]))
        data = (torch.randn(11, 15), torch.randn(11, 15),
                torch.rand(11, 3), torch.rand(11, 3) + 0.3)
        args = SimpleNamespace(temperature=0.3, margin=0.5, gain_strength=0.3,
                               normal_strength=0.2, anchor_strength=0.03)
        bp, bg = 0.2, 0.1
        sn, _, wpn, wgn = net(data[0], data[2], bp, bg)
        sa, _, wpa, wga = net(data[1], data[3], bp, bg)
        fn = data[2][:, 0] + bp * data[2][:, 1] + bg * data[2][:, 2]
        fa = data[3][:, 0] + bp * data[3][:, 1] + bg * data[3][:, 2]
        rank = (0.3 * F.softplus((0.5 - sa + sn) / 0.3)).mean()
        gain = (0.3 * F.softplus((fa - fn - sa + sn) / 0.3)).mean()
        normal = F.relu(sn - fn).mean()
        anchor = (((wpn-bp).square() + (wgn-bg).square() +
                   (wpa-bp).square() + (wga-bg).square()) / (bp+bg)**2).mean()
        loss, terms = fusion.gate_loss(net, data, bp, bg, args)
        torch.testing.assert_close(loss, rank + 0.3 * gain + 0.2 * normal + 0.03 * anchor)
        self.assertEqual(set(terms), {"ranking", "gain", "normal", "anchor",
                                      "fixed_margin", "gate_margin"})
        loss.backward()
        self.assertTrue(torch.isfinite(net.net[-1].weight.grad).all())

    def test_hard_normal_selection_is_a_union_and_smoothing_matches_formula(self):
        eligible = np.arange(10)
        chosen = hardsmooth.select_hard_indices(eligible, np.arange(10.),
                                                np.arange(10.)[::-1], 4, 0.5)
        np.testing.assert_array_equal(chosen, [0, 1, 8, 9])
        motion = np.array([0., 1., 2., 4.])
        weights = hardsmooth.motion_smoothing_weights(motion, 1.0, 2.0)
        np.testing.assert_allclose(weights, [1., 1., 0.25, 0.0625])
        net = fusion.FourExpertGate(15, 8)
        with torch.no_grad():
            net.net[-1].weight.copy_(torch.randn_like(net.net[-1].weight))
        hx, hz = torch.randn(4, 15), torch.rand(4, 3)
        px, pz, cx, cz = torch.randn(4, 15), torch.rand(4, 3), torch.randn(4, 15), torch.rand(4, 3)
        mw = torch.from_numpy(weights)
        hard, smooth, _ = hardsmooth.extra_losses(net, hx, hz, px, pz, cx, cz,
                                                 mw, 0.2, 0.1, 1.7, 0.05)
        hs = net(hx, hz, 0.2, 0.1)[0]
        fixed = hz[:, 0] + 0.2 * hz[:, 1] + 0.1 * hz[:, 2]
        delta = (net(cx, cz, 0.2, 0.1)[1] - net(px, pz, 0.2, 0.1)[1]).square().sum(1)
        torch.testing.assert_close(hard, F.relu((hs - fixed - 0.05) / 1.7).square().mean())
        torch.testing.assert_close(smooth, (mw * delta).sum() / (4.0 * mw.sum()))

    def test_original_selftests_and_parser_defaults(self):
        fusion.selftest()
        hardsmooth.selftest()
        args = hardsmooth.parser().parse_args(["run"])
        self.assertEqual((args.hidden, args.epochs, args.patience, args.batch_size), (32, 80, 12, 64))
        self.assertEqual((args.hard_strength, args.smooth_strength, args.hard_slack), (1.0, 0.5, 0.05))
        self.assertEqual((args.hard_fraction, args.motion_hard_share), (0.15, 0.4))
        self.assertEqual(score_cache.build_parser().parse_args(["prepare"]).only, "both")


class ScoreCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.args = SimpleNamespace(input_root=root / "models", cache_root=root / "scores",
                                    calibration="normal", tag="test", device="cpu", workers=0,
                                    progress=False, resume=True, only="both")
        self.model_dir = self.args.input_root / "bike" / "tsd_joint"
        self.model_dir.mkdir(parents=True)
        (self.model_dir / "last.pt").write_bytes(b"synthetic frozen checkpoint")
        self.normal = {"normal_a": raw_sequence(), "normal_b": raw_sequence(0.7)}
        scales = {}
        for key in fusion.SCORE_KEYS:
            values = np.concatenate([value[key] for value in self.normal.values()])
            values = values[np.isfinite(values)]
            scales[key] = {"median": float(np.median(values)),
                           "scale": max(float(np.subtract(*np.percentile(values, [75, 25]))) / 1.349,
                                        0.1 * float(np.std(values)), 1e-8),
                           "n": int(len(values))}
        self.cal = {"checkpoint_sha256": score_cache.sha256(self.model_dir / "last.pt"),
                    "scales": scales, "weights": {"patch": 0.2, "global": 0.1},
                    "topk_fraction": 0.5,
                    "normal_training_videos_used_for_scale": list(self.normal)}
        self.cal_file = self.model_dir / "calibration" / "normal.json"
        score_cache.write_json(self.cal_file, self.cal)
        score_cache.write_json(self.model_dir / "evaluation" / "test" / "summary.json",
                               {"calibration": self.cal})
        score_cache.save_npz(self.model_dir / "evaluation" / "test" / "test_a.npz",
                            valid=self.normal["normal_a"]["valid"])
        self.cache_dir = self.args.cache_root / "bike" / "joint"
        self.data_root = root / "data"
        for video in self.normal:
            (self.data_root / "train" / "frames" / video).mkdir(parents=True)
        (self.data_root / "test" / "frames" / "test_a").mkdir(parents=True)
        self.ctx = SimpleNamespace(data_root=self.data_root, device=torch.device("cpu"), namespace={})
        self.load_calls, self.normal_calls, self.test_calls = [], [], []

    def fake_load(self, directory, device, workers=0):
        self.load_calls.append((directory, device, workers))
        return self.ctx, {}, None, object(), object(), object(), [0.] * 3, [1.] * 3, {"settings": {"shift": 1}}

    def fake_normal(self, ctx, scorer, folder, mean, std, progress):
        self.normal_calls.append(folder.name)
        return {key: value.copy() for key, value in self.normal[folder.name].items()}

    def fake_test(self, ctx, teacher, folder, mean, std, mask, **kwargs):
        self.test_calls.append(folder.name)
        result = {key: self.normal["normal_a"][key].copy() for key in score_cache.PERSIST_FIELDS}
        np.testing.assert_array_equal(result["valid"], mask)
        return result

    def build(self, args=None, **kwargs):
        with patch("madvit_stagewise.temporal_run.load_temporal", side_effect=self.fake_load), \
             patch("madvit_stagewise.streaming.StreamingScorer"), \
             patch.object(score_cache, "score_normal_training_video", side_effect=self.fake_normal), \
             patch.object(score_cache, "score_test_teacher_persistence", side_effect=self.fake_test):
            if kwargs:
                return score_cache.ensure_score_cache(args or self.args, "bike", "joint", **kwargs)
            return score_cache.prepare_one(args or self.args, "bike", "joint")

    def test_build_complete_reuse_and_missing_video_repair(self):
        model_before = {p: score_cache.sha256(p) for p in self.model_dir.rglob("*") if p.is_file()}
        grad_before = torch.is_grad_enabled()
        first = self.build()
        self.assertEqual((first["normal_created"], first["test_created"]), (2, 1))
        self.assertEqual(torch.is_grad_enabled(), grad_before)
        expected = score_cache.source_record("bike", "joint", self.model_dir, self.cal_file, "test")
        self.assertEqual(score_cache.read_json(self.cache_dir / "source.json"), expected)
        self.assertEqual(set(expected), {"scene", "model", "model_dir", "checkpoint_sha256",
                                         "normal_calibration_sha256", "tag", "protocol"})
        all_before = {p: score_cache.sha256(p) for p in self.cache_dir.rglob("*.npz")}
        with patch("madvit_stagewise.temporal_run.load_temporal", side_effect=AssertionError("must not load models")):
            result = score_cache.prepare_one(self.args, "bike", "joint")
        self.assertEqual((result["normal_created"], result["test_created"]), (0, 0))
        # Simulates the reported failure: test_persistence was deleted after training.
        test_file = self.cache_dir / "test_persistence" / "test_a.npz"
        test_file.unlink()
        self.normal_calls.clear()
        result = self.build(need_normal=False, need_test=True)
        self.assertEqual((result["normal_created"], result["test_created"]), (0, 1))
        self.assertEqual(self.normal_calls, [])
        for file, digest in all_before.items():
            self.assertEqual(score_cache.sha256(file), digest)
        normal_file = self.cache_dir / "normal_scores" / "normal_b.npz"
        normal_file.unlink()
        self.test_calls.clear()
        result = self.build(need_normal=True, need_test=False)
        self.assertEqual((result["normal_created"], result["test_created"]), (1, 0))
        self.assertEqual(self.normal_calls, ["normal_b"])
        self.assertEqual(self.test_calls, [])
        self.assertEqual(model_before, {p: score_cache.sha256(p) for p in model_before})

    def test_complete_cache_needs_no_new_namespace_device_fields(self):
        self.build()
        args = SimpleNamespace(input_root=self.args.input_root, cache_root=self.args.cache_root,
                               calibration="normal", tag="test")
        with patch("madvit_stagewise.temporal_run.load_temporal", side_effect=AssertionError("unexpected model load")):
            result = score_cache.ensure_score_cache(args, "bike", "joint", need_normal=True, need_test=False)
        self.assertEqual(result["normal_created"], 0)

    def test_conflicts_and_corrupt_completed_files_are_never_overwritten(self):
        self.build()
        self.args.resume = False
        with self.assertRaises(FileExistsError):
            score_cache.prepare_one(self.args, "bike", "joint")
        self.args.resume = True
        test_file = self.cache_dir / "test_persistence" / "test_a.npz"
        wrong = {key: self.normal["normal_a"][key].copy() for key in score_cache.PERSIST_FIELDS}
        wrong["valid"][1] = False
        score_cache.save_npz(test_file, **wrong)
        corrupted_hash = score_cache.sha256(test_file)
        with self.assertRaisesRegex(ValueError, "validity differs"):
            self.build()
        self.assertEqual(score_cache.sha256(test_file), corrupted_hash)
        (self.model_dir / "last.pt").write_bytes(b"changed model must be rejected")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            self.build()

    def test_untracked_partial_cache_and_protected_output_are_rejected(self):
        self.cache_dir.mkdir(parents=True)
        (self.cache_dir / "unknown.txt").write_text("prior unrelated output", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "no source.json"):
            self.build()
        with self.assertRaisesRegex(ValueError, "separate"):
            score_cache._validate_roots(self.args.input_root, self.args.input_root / "scores")
        with self.assertRaisesRegex(ValueError, "project root"):
            score_cache._validate_roots(self.args.input_root, Path.cwd())

    def test_real_persistence_collector_uses_only_shifted_past_teacher_features(self):
        values = [0., 1., 3., 6., 10.]
        frames = [{"standard": torch.full((1, 3, 2, 2), value)} for value in values]
        seen = []

        class Teacher:
            def eval(self):
                return self

        class Capture:
            def __init__(self, teacher):
                pass

            def __call__(self, image):
                value = image.mean().reshape(1, 1, 1)
                seen.append(float(value))
                return {"patch": value * torch.arange(1., 5.).reshape(1, 4, 1),
                        "global": value.reshape(1, 1) * 2}

            def close(self):
                pass

        valid = np.array([False, False, True, True, True])
        with patch("madvit_stagewise.reporting.official_video_dataset", return_value=frames), \
             patch("madvit_stagewise.source_bridge.FeatureCapture", Capture), \
             patch("madvit_stagewise.source_bridge.target_features", side_effect=lambda x: x):
            result = score_cache.score_test_teacher_persistence(
                self.ctx, Teacher(), self.data_root / "test" / "frames" / "test_a",
                [0.] * 3, [1.] * 3, valid, shift=2, topk_fraction=0.5, progress=False)
        np.testing.assert_array_equal(result["valid"], valid)
        self.assertEqual(seen, values)
        squared_changes = np.square([3., 5., 7.])
        np.testing.assert_allclose(result["patch_persistence"][2:], 12.5 * squared_changes)
        np.testing.assert_allclose(result["global_persistence"][2:], 4.0 * squared_changes)
        self.assertTrue(np.isnan(result["patch_persistence"][:2]).all())


if __name__ == "__main__":
    unittest.main()
