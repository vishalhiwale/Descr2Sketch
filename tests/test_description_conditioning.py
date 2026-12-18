\
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
import torch
from src.core.face_generator import FaceGenerator
from src.text.parser import TextAttributeParser

class DescriptionConditioningTests(unittest.TestCase):
    def test_adult_is_recognized(self):
        parsed = TextAttributeParser().parse(
            "A masculine-looking adult with an oval face and neutral expression"
        )
        self.assertEqual(parsed.attributes.age, "20_29")
        self.assertIn("age", parsed.recognized)
        self.assertIn("face_shape", parsed.recognized)
        self.assertIn("expression", parsed.recognized)

    def test_only_explicit_attributes_are_optimized(self):
        obj = FaceGenerator.__new__(FaceGenerator)
        obj.device = torch.device("cpu")
        obj.generator = SimpleNamespace(z_dim=4, num_ws=3, w_dim=2)
        w = torch.zeros((1, 3, 2))
        obj.generator.mapping = lambda z, c: w.clone()
        obj.refiner = SimpleNamespace(refine=Mock(
            return_value=SimpleNamespace(w_plus=w[0].clone())
        ))
        obj.synthesizer = SimpleNamespace(synthesize=Mock(return_value="image"))
        obj.apply_gender_presentation = Mock()
        _, details = obj.generate_from_attributes(
            SimpleNamespace(), return_details=True, seed=12,
            conditioning_attributes=["age", "face_shape", "expression"]
        )
        self.assertEqual(details["conditioning_attributes"], ["age", "expression", "face_shape"])
        self.assertEqual(set(obj.refiner.refine.call_args.kwargs["optimize_attributes"]),
                         {"age", "face_shape", "expression"})

    def test_no_explicit_attributes_does_not_force_defaults(self):
        obj = FaceGenerator.__new__(FaceGenerator)
        obj.device = torch.device("cpu")
        obj.generator = SimpleNamespace(z_dim=4, num_ws=3, w_dim=2)
        w = torch.zeros((1, 3, 2))
        obj.generator.mapping = lambda z, c: w.clone()
        obj.refiner = SimpleNamespace(refine=Mock())
        obj.synthesizer = SimpleNamespace(synthesize=Mock(return_value="image"))
        obj.apply_gender_presentation = Mock()
        _, details = obj.generate_from_attributes(
            SimpleNamespace(), return_details=True, seed=12,
            conditioning_attributes=[]
        )
        obj.refiner.refine.assert_not_called()
        self.assertFalse(details["refined"])

if __name__ == "__main__":
    unittest.main()
