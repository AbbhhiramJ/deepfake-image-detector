"""Bound decoded image size before allocating full RGB buffers."""
import warnings
from PIL import Image, UnidentifiedImageError

MAX_PIXELS = 16_000_000
MAX_BYTES = 10 * 1024 * 1024


def decode_image(file):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(file) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("Image dimensions exceed the pixel limit")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Animated images are not supported")
                return image.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
            raise ValueError("Invalid or excessively large image") from exc
