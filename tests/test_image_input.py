from io import BytesIO
import unittest
from unittest.mock import patch
from PIL import Image
from image_input import decode_image


def fixture(size=(20, 20), mode="RGB"):
    file = BytesIO()
    Image.new(mode, size).save(file, format="PNG")
    file.seek(0)
    return file


class ImageInputTests(unittest.TestCase):
    def test_valid_rgb(self):
        self.assertEqual(decode_image(fixture(mode="L")).mode, "RGB")

    def test_rejects_pixel_budget_before_conversion(self):
        with patch("image_input.MAX_PIXELS", 100):
            with self.assertRaisesRegex(ValueError, "pixel limit"):
                decode_image(fixture())

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            decode_image(BytesIO(b"not an image"))

    def test_animation_rejected(self):
        data = BytesIO()
        Image.new("RGB", (10, 10), "red").save(data, "GIF", save_all=True, append_images=[Image.new("RGB", (10, 10), "blue")])
        data.seek(0)
        with self.assertRaisesRegex(ValueError, "Animated"):
            decode_image(data)
