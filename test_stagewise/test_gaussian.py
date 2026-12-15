"""Gaussian/HardSmooth provenance regression tests with synthetic CPU data."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from madvit_stagewise import fusion as base
from madvit_stagewise import gaussian_rankv2 as gaussian
from madvit_stagewise import hardsmooth as hs
from madvit_stagewise import score_cache


def raw_video(offset=0.0, length=48):
    time = np.arange(length, dtype=np.float64)
    spatial = 1.0 + offset + 0.04 * time + 0.2 * np.sin(time / 3.0)
    valid = time >= 4
    result = {"spatial": spatial, "valid": valid}
    for key, scale in (("patch", 0.4), ("global", 0.2),
                       ("patch_persistence", 0.6), ("global_persistence", 0.5)):
        values = spatial * scale
        values[~valid] = np.nan
        result[key] = values
    return result


class GaussianProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.args = gaussian.parser().parse_args(["run"])
        for key, folder in (("input_root", "models"), ("cache_root", "score_cache"),
                            ("prepared_root", "fusion_pairs"), ("gate_root", "hardsmooth"),
                            ("output_root", "gaussian_rankv2")):
            setattr(self.args, key, root / folder)
        self.args.epochs = self.args.patience = 1
        self.args.window, self.args.stride = 24, 8
        self.args.max_windows = self.args.max_val_windows = 4
        self.args.batch_size = 2
        self.args.reference_sigmas = []
        self.model = self.args.input_root / "bike" / "tsd_joint"
        self.model.mkdir(parents=True)
        (self.model / "last.pt").write_bytes(b"synthetic unchanged model checkpoint")
        self.normal = {"normal_train": raw_video(), "normal_val": raw_video(0.2)}
        scales = {}
        for key in base.SCORE_KEYS:
            values = np.concatenate([raw[key] for raw in self.normal.values()])
            values = values[np.isfinite(values)]
            q25, q75 = np.percentile(values, [25, 75])
            scales[key] = {"median": float(np.median(values)),
                           "scale": max(float(q75-q25)/1.349, float(0.1*np.std(values)), 1e-8),
                           "n": len(values)}
        cal = {"checkpoint_sha256": base.hash_file(self.model / "last.pt"),
               "weights": {"patch": 0.2, "global": 0.1}, "scales": scales,
               "topk_fraction": 0.1,
               "normal_training_videos_used_for_scale": list(self.normal)}
        cal_file = self.model / "calibration" / "normal.json"
        base.write_json(cal_file, cal)
        base.write_json(self.model / "evaluation" / "test" / "summary.json", {"calibration": cal})
        self.cache = self.args.cache_root / "bike" / "joint"
        base.write_json(self.cache / "source.json", score_cache.source_record(
            "bike", "joint", self.model, cal_file, "test"))
        for video, raw in self.normal.items():
            base.save_npz(self.cache / "normal_scores" / f"{video}.npz", **raw)

        gate_args = hs.parser().parse_args(["train"])
        gate_args.input_root = self.args.input_root
        gate_args.cache_root = self.args.cache_root
        gate_args.prepared_root = self.args.prepared_root
        gate_args.output_dir = self.args.gate_root
        source, _ = base.source_details(gate_args, "bike", "joint")
        self.prepared = self.args.prepared_root / "bike" / "joint"
        base.write_json(self.prepared / "source.json", source)
        split = {"type": "hold_out_last_normal_video", "clip_len": 12,
                 "train_videos": ["normal_train"], "val_videos": ["normal_val"]}
        base.write_json(self.prepared / "prepare.json", {**source, "prepare": {"split": split}})
        for fold, size in (("train", 8), ("val", 4)):
            base.save_npz(self.prepared / "pairs" / f"{fold}.npz",
                          X_normal=np.zeros((size, 15)), X_pseudo=np.ones((size, 15)),
                          z_normal=np.zeros((size, 3)), z_pseudo=np.ones((size, 3)),
                          video=np.asarray([split[f"{fold}_videos"][0]] * size),
                          kind=np.asarray(["local_appearance"] * size), start=np.arange(size))
        info = hs.require_sources(gate_args, "bike", "joint")
        config = hs.source_and_config(gate_args, info, "bike", "joint")
        self.gate = self.args.gate_root / "bike" / "joint"
        hs.save_initial_source(self.gate, config)
        torch.manual_seed(123)
        net = base.FourExpertGate(15, gate_args.hidden)
        base.save_net(self.gate / "gate.npz", net)
        base.write_json(self.gate / "normalizer.json",
                        {"feature_names": list(base.FEATURE_NAMES), "median": [0.0] * 15,
                         "scale": [1.0] * 15})
        base.write_json(self.gate / "train_report.json", {"config": config})
        for name, offset in (("test_a", 0.1), ("test_b", 0.4)):
            raw = raw_video(offset)
            x, z, valid = base.build_features(raw, cal)
            fixed = base.fixed_fusion(z, 0.2, 0.1, valid)
            score = base.predict_gate(net, x, z, valid, np.zeros(15), np.ones(15), 0.2, 0.1)[0]
            labels = np.zeros(len(valid), dtype=np.int64)
            labels[len(labels)//2:] = 1
            base.save_npz(self.model / "evaluation" / "test" / f"{name}.npz",
                          spatial=raw["spatial"], patch=raw["patch"],
                          valid=valid, labels=labels, final=fixed, **{"global": raw["global"]})
            base.save_npz(self.gate / "scores" / f"{name}.npz", labels=labels, valid=valid,
                          spatial=z[:, 0], fixed=fixed, four_expert_hardsmooth=score)
        base.write_json(self.gate / "evaluation_manifest.json",
                        {"source_sha256": hs.digest_text(config),
                         "gate_sha256": base.hash_file(self.gate / "gate.npz"),
                         "normalizer_sha256": base.hash_file(self.gate / "normalizer.json"),
                         "tag": "test", "compare_original": False})

    def info(self):
        return gaussian.get_provenance(self.args, "bike", "joint")

    def validate(self, info=None):
        return gaussian.validate_gate_evaluation(self.args, info or self.info(), "bike", "joint")

    def test_complete_legacy_metadata_chain_trains_and_evaluates(self):
        protected = [self.args.input_root, self.args.cache_root, self.args.prepared_root, self.args.gate_root]
        before = {path: base.hash_file(path) for folder in protected
                  for path in folder.rglob("*") if path.is_file()}
        self.assertEqual([path.name for path in self.validate()], ["test_a.npz", "test_b.npz"])
        gaussian.train_one(self.args, "bike", "joint")
        rows = gaussian.evaluate_one(self.args, "bike", "joint")
        self.assertIn("learned_gaussian", {row["method"] for row in rows})
        output = self.args.output_root / "bike" / "joint" / "centered" / "evaluation" / "scores" / "test_a.npz"
        with np.load(output, allow_pickle=False) as saved:
            self.assertTrue({"labels", "valid", "spatial", "fixed", "original",
                             "learned_gaussian", "fixed_learned_gaussian"}.issubset(saved.files))
            self.assertTrue(np.isfinite(saved["learned_gaussian"]).all())
            invalid = ~saved["valid"].astype(bool)
            np.testing.assert_array_equal(saved["learned_gaussian"][invalid], saved["original"][invalid])
        self.assertEqual(before, {path: base.hash_file(path) for path in before})

    def test_evaluation_rejects_changed_gate_or_normalizer(self):
        info = self.info()
        for name, expected in (("gate.npz", "gate_sha256"), ("normalizer.json", "normalizer_sha256")):
            with self.subTest(name=name):
                file = self.gate / name
                original = file.read_bytes()
                try:
                    if name == "gate.npz":
                        net = base.load_net(file, 15, 32)
                        with torch.no_grad():
                            net.net[-1].bias[0] += 1
                        base.save_net(file, net)
                    else:
                        values = base.read_json(file)
                        values["median"][0] = 1.0
                        base.write_json(file, values)
                    with self.assertRaisesRegex(ValueError, expected):
                        self.validate(info)
                finally:
                    file.write_bytes(original)

    def test_current_normal_cache_must_match_hardsmooth_training(self):
        file = self.cache / "normal_scores" / "normal_train.npz"
        data = base.load_npz(file, score_cache.NORMAL_FIELDS)
        # Persistence changes preserve the original s/p/g calibration exactly;
        # the gate's saved normal-cache fingerprint must still reject them.
        data["patch_persistence"][data["valid"].astype(bool)] += 0.1
        base.save_npz(file, **data)
        with self.assertRaisesRegex(ValueError, "Gate training inputs changed"):
            self.info()

    def test_current_prepared_pairs_and_source_digest_must_match_gate(self):
        pair = self.prepared / "pairs" / "train.npz"
        old = pair.read_bytes()
        data = base.load_npz(pair, hs.PAIR_FIELDS)
        data["X_pseudo"][0, 0] += 1
        base.save_npz(pair, **data)
        with self.assertRaisesRegex(ValueError, "Gate training inputs changed"):
            self.info()
        pair.write_bytes(old)
        source_path = self.gate / "source.json"
        source = base.read_json(source_path)
        source["config_sha256"] = "invalid digest"
        base.write_json(source_path, source)
        with self.assertRaisesRegex(RuntimeError, "Output source differs"):
            self.info()

    def test_missing_and_extra_test_videos_are_rejected(self):
        info = self.info()
        missing = self.gate / "scores" / "test_b.npz"
        contents = missing.read_bytes()
        missing.unlink()
        with self.assertRaisesRegex(ValueError, "missing=.*test_b"):
            self.validate(info)
        missing.write_bytes(contents)
        (self.gate / "scores" / "mixed_other_video.npz").write_bytes(contents)
        with self.assertRaisesRegex(ValueError, "extra=.*mixed_other_video"):
            self.validate(info)

    def test_manifest_source_tag_and_completion_are_checked(self):
        info = self.info()
        path = self.gate / "evaluation_manifest.json"
        original = base.read_json(path)
        for field in ("source_sha256", "tag"):
            with self.subTest(field=field):
                base.write_json(path, {**original, field: "wrong"})
                with self.assertRaisesRegex(ValueError, field):
                    self.validate(info)
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "evaluation is incomplete"):
            self.validate(info)

    def test_same_video_name_with_mixed_frame_alignment_is_rejected(self):
        info = self.info()
        path = self.gate / "scores" / "test_a.npz"
        fields = ("labels", "valid", "spatial", "fixed", "four_expert_hardsmooth")
        raw = base.load_npz(path, fields)
        raw["labels"][0] = 1
        base.save_npz(path, **raw)
        with self.assertRaisesRegex(ValueError, "frame labels/validity differ"):
            self.validate(info)


if __name__ == "__main__":
    unittest.main()
