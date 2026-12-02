
import numpy as np
from PIL import Image
from scipy.ndimage import center_of_mass, shift


def preprocess_digit(image_data):
    rgba = np.asarray(image_data, dtype=np.uint8)

    if rgba.ndim == 3:
        rgb = rgba[:, :, :3].astype(np.float32)

        if rgba.shape[2] == 4:
            alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
            rgb = rgb * alpha

        gray = (
            0.299 * rgb[:, :, 0]
            + 0.587 * rgb[:, :, 1]
            + 0.114 * rgb[:, :, 2]
        )
    else:
        gray = rgba.astype(np.float32)

    gray = np.clip(gray, 0, 255).astype(np.uint8)

    mask = gray > 20

    if not np.any(mask):
        return None, None

    rows, cols = np.where(mask)

    cropped = gray[
        rows.min():rows.max() + 1,
        cols.min():cols.max() + 1
    ]

    image = Image.fromarray(cropped)

    width, height = image.size
    scale = 20.0 / max(width, height)

    new_size = (
        max(1, round(width * scale)),
        max(1, round(height * scale))
    )

    resized = image.resize(
        new_size,
        Image.Resampling.LANCZOS
    )

    canvas = Image.new("L", (28, 28), 0)

    x = (28 - new_size[0]) // 2
    y = (28 - new_size[1]) // 2

    canvas.paste(resized, (x, y))

    array = np.asarray(canvas, dtype=np.float32)

    cy, cx = center_of_mass(array)

    if np.isfinite(cx) and np.isfinite(cy):
        array = shift(
            array,
            shift=(13.5 - cy, 13.5 - cx),
            order=1,
            mode="constant",
            cval=0.0
        )

    array = np.clip(array, 0, 255)

    processed_image = Image.fromarray(
        array.astype(np.uint8)
    )

    features = (
        array.reshape(1, 784) / 255.0
    ).astype(np.float32)

    return features, processed_image
