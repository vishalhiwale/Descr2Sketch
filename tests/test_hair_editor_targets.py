\
import unittest
from src.latent.hair_editor import requested_hair_targets


class HairEditorTargetTests(unittest.TestCase):
    def test_supported_celeba_hair_targets(self):
        targets, unsupported = requested_hair_targets({
            "length": "bald", "hairstyle": "fringe", "texture": "wavy"
        })
        self.assertEqual(targets, {
            "Bald": 1.0, "Bangs": 1.0,
            "Wavy_Hair": 1.0, "Straight_Hair": 0.0
        })
        self.assertEqual(unsupported, [])

    def test_missing_categories_are_reported_not_guessed(self):
        targets, unsupported = requested_hair_targets({
            "length": "short", "hairstyle": "side_part", "texture": "curly"
        })
        self.assertEqual(targets, {})
        self.assertEqual(len(unsupported), 3)


if __name__ == "__main__":
    unittest.main()
