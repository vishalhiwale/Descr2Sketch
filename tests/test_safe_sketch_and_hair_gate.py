\
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from src.stylegan.sketch_renderer import render_pencil_sketch, render_pencil_sketch_baseline
from src.latent.hair_editor import requested_hair_targets, requested_facial_hair_targets


class SafeRefinementTests(unittest.TestCase):
    def test_both_sketch_renderers_return_rgb_same_size(self):
        image = Image.new("RGB", (96, 96), (150, 120, 100))
        refined = render_pencil_sketch(image)
        baseline = render_pencil_sketch_baseline(image)
        self.assertEqual(refined.mode, "RGB")
        self.assertEqual(baseline.mode, "RGB")
        self.assertEqual(refined.size, image.size)
        self.assertEqual(baseline.size, image.size)

    def test_explicit_facial_hair_is_independent(self):
        targets, unsupported = requested_facial_hair_targets("mustache")
        self.assertEqual(targets, {"Mustache": 1.0, "No_Beard": 0.0})
        self.assertEqual(unsupported, [])
        targets, unsupported = requested_facial_hair_targets("clean_shaven")
        self.assertEqual(targets, {"No_Beard": 1.0, "Mustache": 0.0})
        self.assertEqual(unsupported, [])
        targets, unsupported = requested_facial_hair_targets("goatee")
        self.assertEqual(targets, {"No_Beard": 0.0})
        self.assertTrue(unsupported)

    def test_unsupported_style_is_not_falsely_mapped(self):
        targets, unsupported = requested_hair_targets({
            "length": "short", "hairstyle": "side_part", "texture": "wavy"
        })
        self.assertEqual(targets, {"Wavy_Hair": 1.0, "Straight_Hair": 0.0})
        self.assertEqual(len(unsupported), 2)


if __name__ == "__main__":
    unittest.main()
