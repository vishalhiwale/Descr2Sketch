import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import torch
from src.core.face_generator import FaceGenerator

class FreshLatentInitializationTests(unittest.TestCase):
    def make_generator(self):
        obj = FaceGenerator.__new__(FaceGenerator)
        obj.device = torch.device("cpu")
        obj.generator = SimpleNamespace(z_dim=4, num_ws=3, w_dim=2)
        expected = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
        obj.generator.mapping = lambda z, c: expected.clone()
        obj.refiner = SimpleNamespace(refine=Mock(side_effect=lambda initial_w_plus, **kw: SimpleNamespace(w_plus=initial_w_plus.squeeze(0))))
        obj.synthesizer = SimpleNamespace(synthesize=Mock(return_value="image"))
        obj.apply_gender_presentation = Mock()
        return obj, expected

    def test_random_initialization_maps_seeded_z_and_refines_toward_attributes(self):
        obj, expected = self.make_generator()
        image, details = obj.generate_from_attributes(SimpleNamespace(), refine=True, refinement_steps=2, return_details=True, seed=123, initialization="random")
        self.assertEqual(image, "image")
        self.assertEqual(details["seed"], 123)
        self.assertEqual(details["initialization"], "random")
        self.assertTrue(torch.equal(details["initial_w_plus"], expected))
        obj.refiner.refine.assert_called_once()

    def test_invalid_initialization_is_rejected(self):
        obj, _ = self.make_generator()
        with self.assertRaises(ValueError):
            obj.generate_from_attributes(SimpleNamespace(), initialization="unknown")

if __name__ == "__main__":
    unittest.main()
