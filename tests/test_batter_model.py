import unittest
from unittest.mock import patch, Mock
import numpy as np

from cricketlab.batter_model import prefix, fit, predict
from scripts.extract_batter import extract


class BatterModelTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.data = dict(features=rng.normal(size=(10, 6)), times=np.arange(10)*80.,
                         valid=np.ones(10, bool), latency=np.arange(10), cutoff=800.)
        self.samples = [(dict(split="train", player_id=str(i//2),
                              shot_type=("cut","pull")[i%2], outcome="unknown"),
                         rng.normal(size=(4,6))) for i in range(8)]

    def test_strict_horizon(self):
        x, audit = prefix(self.data, 400)
        self.assertEqual(audit["last_ms"],320)
        self.data["features"][5:] = np.nan
        updated, _ = prefix(self.data,400)
        self.assertEqual(updated.tobytes(),x.tobytes())
        self.assertIsNone(prefix(self.data,0)[0])

    def test_missing(self):
        self.data["valid"][3:] = False
        self.data["features"] = self.data["features"][:3]
        x, audit = prefix(self.data,0)
        self.assertEqual(audit["input_quality"],.3)
        self.assertEqual(predict({},x)["status"],"insufficient_evidence")

    def test_conditioning_and_masks(self):
        model = fit(self.samples)
        self.assertNotIn("outcome",model)
        x = self.samples[0][1]
        self.assertTrue(predict(model,x,"0")["personalized"])
        self.assertEqual(predict(model,x,"new"),predict(model,x))
        self.samples[0][0]["split"]="validation"
        with self.assertRaises(ValueError):
            fit(self.samples)

    def test_never_read_cutoff_frame(self):
        cap, detector, visual = Mock(), Mock(), Mock()
        cap.get.return_value = 25
        cap.retrieve.return_value = True, np.zeros((40,40,3),np.uint8)
        detector.detect.return_value.batter.bbox_xyxy = [1,1,30,30]
        visual.encode.return_value.cls_vector = np.ones(6)
        with patch("scripts.extract_batter.cv2.VideoCapture",return_value=cap):
            d = extract("mock",400,detector,visual)
        self.assertEqual(cap.grab.call_count,10)
        self.assertEqual(visual.encode.call_count,5)
        self.assertTrue(np.all(d["times"]<400))
        cap.release.assert_called_once()

