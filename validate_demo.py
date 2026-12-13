"""Smoke and strict trained-model validation for the research demo."""
import argparse
import itertools
import math
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
import demo_app as app
from demo_runtime import require_model_artifacts
from PIL import Image

XR = sorted((ROOT / "demo_samples/xray").glob("*.png"))
EC = sorted((ROOT / "demo_samples/echo").glob("*.avi"))
MR = [sorted(p.glob("*.nii.gz")) for p in sorted((ROOT / "demo_samples/mri").iterdir()) if p.is_dir()]
STRICT = False

class Validation(unittest.TestCase):
    def artifacts(self, key):
        try:
            require_model_artifacts(key, app.CKPT)
        except FileNotFoundError as exc:
            if STRICT:
                self.fail(str(exc))
            self.skipTest(str(exc))

    def tensor(self, value):
        import torch
        self.assertTrue(torch.is_tensor(value))
        self.assertGreater(value.numel(), 0)
        self.assertTrue(torch.isfinite(value).all().item())

    def scores(self, result, labels, categorical=False):
        self.assertEqual(set(result), set(labels))
        self.assertTrue(all(math.isfinite(v) and 0 <= v <= 1 for v in result.values()))
        if categorical:
            self.assertAlmostEqual(sum(result.values()), 1, places=5)

    def test_inventory(self):
        self.assertEqual((len(XR), len(EC), len(MR)), (3, 3, 3))
        self.assertTrue(all(len(p) == 2 for p in MR))

    def test_preprocessing(self):
        for p in XR:
            self.tensor(app._prep_xray(str(p)))
        for p in EC:
            self.tensor(app._prep_echo(str(p)))
        for pair in MR:
            self.tensor(app._prep_mri([str(p) for p in pair])[0])

    def test_bad_inputs(self):
        self.assertEqual(app.run_xray(None)[0], {})
        self.assertEqual(app.run_echo(None)[0], {})
        self.assertEqual(app.run_mri(None)[0], {})
        self.assertEqual(app.run_fusion(None, None, None)[2:5], ({}, {}, {}))
        with tempfile.TemporaryDirectory() as d:
            for name in ("broken.png", "unsupported.txt"):
                p = Path(d) / name
                p.write_bytes(b"not an image")
                with self.assertRaises((OSError, ValueError)):
                    app._prep_xray(str(p))
                self.assertEqual(app.run_xray(str(p))[0], {})

    def test_xray_upload_formats(self):
        with tempfile.TemporaryDirectory() as d:
            for ext in ("png", "jpeg"):
                p = Path(d) / ("upload." + ext)
                with Image.open(XR[0]) as im:
                    im.convert("RGB").save(p)
                self.tensor(app._prep_xray(str(p)))

    def test_xray_inference(self):
        self.artifacts("xray")
        for p in XR:
            self.scores(app.run_xray(str(p))[0], app.XRAY_CLASSES)
        with tempfile.TemporaryDirectory() as d:
            for ext in ("png", "jpeg"):
                p = Path(d) / ("upload." + ext)
                with Image.open(XR[0]) as im:
                    im.convert("RGB").save(p)
                self.scores(app.run_xray(str(p))[0], app.XRAY_CLASSES)

    def test_echo_inference(self):
        self.artifacts("echo")
        for p in EC:
            self.scores(app.run_echo(str(p))[0], app.ECHO_CLASSES, True)

    def test_mri_inference(self):
        self.artifacts("mri")
        for pair in MR:
            self.scores(app.run_mri([str(p) for p in pair])[0], app.MRI_CLASSES, True)

    def test_fusion_inference(self):
        self.artifacts("fusion")
        inputs = (str(XR[0]), str(EC[0]), [str(p) for p in MR[0]])
        for mask in itertools.product((False, True), repeat=3):
            if not any(mask):
                continue
            args = [v if enabled else None for v, enabled in zip(inputs, mask)]
            banner, _, xr, ec, mr, _ = app.run_fusion(*args)
            self.scores(xr, app.XRAY_CLASSES)
            self.scores(ec, app.ECHO_CLASSES, True)
            self.scores(mr, app.MRI_CLASSES, True)
            if all(mask):
                self.assertIn("Synthetic", banner)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-models", action="store_true")
    STRICT = parser.parse_args().require_models
    unittest.main(argv=["validate_demo.py"], verbosity=2)
