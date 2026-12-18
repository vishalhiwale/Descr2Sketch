\
from __future__ import annotations

from PIL import Image, ImageChops, ImageFilter, ImageOps, ImageEnhance


def render_pencil_sketch_baseline(image: Image.Image) -> Image.Image:
    """Original FinalV pencil conversion retained for direct comparison."""
    source = image.convert("RGB")
    gray = ImageOps.grayscale(source)
    inverted = ImageOps.invert(gray)
    blurred = inverted.filter(ImageFilter.GaussianBlur(radius=10))
    gray_pixels = list(gray.getdata())
    blur_pixels = list(blurred.getdata())
    out_pixels = []
    for g, b in zip(gray_pixels, blur_pixels):
        denominator = 255 - b
        out_pixels.append(255 if denominator <= 0 else min(255, int(g * 255 / denominator)))
    sketch_gray = Image.new("L", gray.size)
    sketch_gray.putdata(out_pixels)
    edges = ImageOps.autocontrast(gray.filter(ImageFilter.FIND_EDGES))
    edges = ImageOps.invert(edges)
    sketch_gray = ImageChops.darker(sketch_gray, edges)
    sketch_gray = ImageOps.autocontrast(sketch_gray, cutoff=1)
    sketch_gray = sketch_gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=125, threshold=3))
    return Image.merge("RGB", (sketch_gray, sketch_gray, sketch_gray))


def render_pencil_sketch(image: Image.Image) -> Image.Image:
    """Refined pencil conversion: smoother tonal field + restrained edge emphasis.

    It does not alter the photo or generator latent. The original renderer is
    available as render_pencil_sketch_baseline() and is saved alongside outputs.
    """
    source = image.convert("RGB")
    gray = ImageOps.grayscale(source)

    # Smooth noisy photographic microtexture before tonal conversion.
    tone = gray.filter(ImageFilter.GaussianBlur(radius=1.25))
    inverted = ImageOps.invert(tone)
    blurred = inverted.filter(ImageFilter.GaussianBlur(radius=9.0))

    # Dodge conversion with a slightly compressed tonal response.
    tone_px = list(tone.getdata())
    blur_px = list(blurred.getdata())
    values = []
    for g, b in zip(tone_px, blur_px):
        denom = max(24, 255 - b)
        v = min(255, int(g * 255 / denom))
        # Keep paper near white and avoid harsh black fill in hair/background.
        v = int(242 + (v - 242) * 0.78) if v > 210 else int(v * 0.90 + 12)
        values.append(max(0, min(255, v)))
    tonal = Image.new("L", gray.size)
    tonal.putdata(values)

    # Preserve stronger structural edges, but suppress fine background noise.
    edges = ImageOps.autocontrast(tone.filter(ImageFilter.FIND_EDGES), cutoff=4)
    # Remove low-amplitude edge speckle while retaining eyes/nose/lips contours.
    edges = edges.filter(ImageFilter.GaussianBlur(radius=0.55))
    edges = ImageEnhance.Contrast(edges).enhance(1.15)
    edge_ink = ImageOps.invert(edges)
    result = ImageChops.darker(tonal, edge_ink)
    result = ImageOps.autocontrast(result, cutoff=0.5)
    result = result.filter(ImageFilter.UnsharpMask(radius=0.8, percent=75, threshold=8))
    return Image.merge("RGB", (result, result, result))
