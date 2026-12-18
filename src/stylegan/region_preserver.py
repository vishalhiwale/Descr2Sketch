from __future__ import annotations

from PIL import Image, ImageDraw, ImageFilter


def _editable_face_mask(size: tuple[int, int], feather_px: int) -> Image.Image:
    """
    Conservative central-face ellipse for aligned, frontal FFHQ-style portraits.

    White = allow the newly generated revision through.
    Black = preserve pixels from the immutable initial candidate.

    This is deliberately a simple geometric fallback, NOT a face parser.
    It protects most hair/background from unrelated latent drift, but can
    restrict edits near the forehead, hairline, ears, and outer jaw.
    """
    width, height = size
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    # Keep the upper hair and outer background outside the edit area.
    bounds = (
        int(width * 0.20),
        int(height * 0.285),
        int(width * 0.80),
        int(height * 0.885),
    )
    draw.ellipse(bounds, fill=255)
    if feather_px > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather_px))
    return mask


def preserve_nonface_regions(
    reference: Image.Image,
    edited: Image.Image,
    feather_px: int = 18,
) -> Image.Image:
    """
    Composite an edited candidate over the immutable reference only inside
    a conservative central-face region. The reference must always be the
    first accepted image, not the previous revision, to avoid cumulative drift.
    """
    ref = reference.convert("RGB")
    edit = edited.convert("RGB")
    if edit.size != ref.size:
        edit = edit.resize(ref.size, Image.Resampling.LANCZOS)
    mask = _editable_face_mask(ref.size, max(0, int(feather_px)))
    return Image.composite(edit, ref, mask)
