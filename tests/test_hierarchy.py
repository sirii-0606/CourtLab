import tempfile
import unittest
from pathlib import Path

import torch

from cricketlab.model import hierarchical_probs, hierarchical_loss
from cricketlab.training import fit_cricket_bundle, save_bundle
from cricketlab.inference import CricketPredictor
from cricketlab.ingest import generate_synthetic_cricket_dataset
from cricketlab.storage import read_actions


class HierarchyTests(unittest.TestCase):
    def test_probabilities_and_loss(self):
        z = torch.tensor([[0., 0.], [1., 2.], [-2., 1.], [0., 1.]], requires_grad=True)
        y = torch.tensor([2, 1, 0, -1])
        p = hierarchical_probs(z)
        torch.testing.assert_close(p[0], torch.tensor([.25, .25, .5]))
        torch.testing.assert_close(p.sum(1), torch.ones(4))
        loss = hierarchical_loss(z, y)
        torch.testing.assert_close(loss, -p[torch.arange(3), y[:3]].log().mean())
        loss.backward()
        self.assertEqual(z.grad[0, 1].item(), 0)
        self.assertTrue((z.grad[3] == 0).all())
        self.assertLess(z.grad[1, 1].item(), 0)
        self.assertGreater(z.grad[2, 1].item(), 0)

    def test_missing_and_all_good(self):
        for label in (-1, 2):
            z = torch.randn(4, 2, requires_grad=True)
            loss = hierarchical_loss(z, torch.full((4,), label))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue((z.grad[:, 1] == 0).all())

    def test_bundle_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = generate_synthetic_cricket_dataset(root, num_players=8, actions_per_player=3)
            train, val = [read_actions(data["manifests"][s]) for s in ("train", "validation")]
            b = fit_cricket_bundle(train, val, base_dir=root, epochs=1, hierarchical=True,
                                   horizons_ms=(200,), feature_cache_dir=root/"cache")
            model = CricketPredictor(save_bundle(root/"h.joblib", b))
            self.assertEqual(model.bundle["technique_mode"], "hierarchical")
            seq = model.extractor.extract(val[0], base_dir=root, horizon_ms=200)
            out = model._run_sequence_tensors(seq)
            out["technique_logits"][-1] = 0
            rec = model._build_record_at_step(sequence=seq, outputs=out, step_index=-1 + seq.num_steps, horizon_ms=200)
            self.assertEqual(rec.technique, {"poor": .25, "acceptable": .25, "good": .5})
