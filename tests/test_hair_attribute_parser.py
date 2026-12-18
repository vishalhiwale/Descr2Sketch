\
import unittest
from src.text.parser import TextAttributeParser


class HairAttributeParserTests(unittest.TestCase):
    def setUp(self):
        self.parser = TextAttributeParser()

    def test_parses_length_style_and_texture_separately(self):
        result = self.parser.parse(
            "A masculine-looking adult with short side-parted wavy hair, oval face"
        )
        self.assertEqual(result.hair_attributes["length"], "short")
        self.assertEqual(result.hair_attributes["hairstyle"], "side_part")
        self.assertEqual(result.hair_attributes["texture"], "wavy")
        # Hair fields must not enter the trained 15-attribute optimizer inputs.
        self.assertNotIn("length", result.recognized)
        self.assertNotIn("hairstyle", result.recognized)
        self.assertNotIn("texture", result.recognized)

    def test_unspecified_hair_remains_unspecified(self):
        result = self.parser.parse("An adult with an oval face and neutral expression")
        self.assertEqual(result.hair_attributes, {
            "length": None, "hairstyle": None, "texture": None
        })


if __name__ == "__main__":
    unittest.main()
