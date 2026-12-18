\
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import torch

from src.core.face_generator import FaceGenerator


class HairGenerationIntegrationTests(unittest.TestCase):
    def test_generate_calls_hair_editor_and_returns_metrics(self):
        obj = FaceGenerator.__new__(FaceGenerator)
        obj.device = torch.device("cpu")
        obj.generator = SimpleNamespace(z_dim=4, num_ws=3, w_dim=2)
        w = torch.zeros((1, 3, 2), dtype=torch.float32)
        obj.generator.mapping = lambda z, c: w.clone()
        obj.refiner = SimpleNamespace(refine=Mock(
            return_value=SimpleNamespace(w_plus=w[0].clone())
        ))
        obj.synthesizer = SimpleNamespace(synthesize=Mock(return_value="rendered"))
        obj.apply_gender_presentation = Mock()
        obj.apply_hair_attributes = Mock(return_value={
            "w_plus": w.clone() + 0.01,
            "metrics": {"applied_targets": {"Wavy_Hair": 1.0}},
        })

        image, details = obj.generate_from_attributes(
            attributes=SimpleNamespace(),
            refine=True,
            return_details=True,
            seed=77,
            initialization="random",
            conditioning_attributes=["face_shape"],
            hair_attributes={"length": "short", "hairstyle": "side_part", "texture": "wavy"},
        )

        self.assertEqual(image, "rendered")
        obj.apply_hair_attributes.assert_called_once()
        self.assertEqual(
            obj.apply_hair_attributes.call_args.kwargs["targets"],
            {"Wavy_Hair": 1.0, "Straight_Hair": 0.0},
        )
        self.assertEqual(
            details["hair_edit"]["applied_targets"],
            {"Wavy_Hair": 1.0},
        )
        self.assertEqual(len(details["hair_unsupported"]), 2)
        self.assertIn("Wavy_Hair", details["hair_edit"]["applied_targets"])

    def test_unmapped_hair_is_reported_without_classifier_edit(self):
        obj = FaceGenerator.__new__(FaceGenerator)
        obj.device = torch.device("cpu")
        obj.generator = SimpleNamespace(z_dim=4, num_ws=3, w_dim=2)
        w = torch.zeros((1, 3, 2), dtype=torch.float32)
        obj.generator.mapping = lambda z, c: w.clone()
        obj.refiner = SimpleNamespace(refine=Mock(
            return_value=SimpleNamespace(w_plus=w[0].clone())
        ))
        obj.synthesizer = SimpleNamespace(synthesize=Mock(return_value="rendered"))
        obj.apply_gender_presentation = Mock()
        obj.apply_hair_attributes = Mock()

        _, details = obj.generate_from_attributes(
            attributes=SimpleNamespace(),
            refine=True,
            return_details=True,
            seed=77,
            initialization="random",
            conditioning_attributes=["face_shape"],
            hair_attributes={"length": "short", "hairstyle": "side_part", "texture": "curly"},
        )

        obj.apply_hair_attributes.assert_not_called()
        self.assertIsNone(details["hair_edit"])
        self.assertEqual(len(details["hair_unsupported"]), 3)


if __name__ == "__main__":
    unittest.main()
