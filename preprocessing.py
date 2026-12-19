
import numpy as np
from PIL import Image, ImageOps


def preprocess_image(image, invert=False):

    image = image.convert("L")

    if invert:
        image = ImageOps.invert(image)

    image = ImageOps.autocontrast(image)

    image = image.point(lambda p: p if p > 50 else 0)

    bbox = image.getbbox()

    if bbox:
        image = image.crop(bbox)

    image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    features = np.array(canvas, dtype="float32")

    features = features / 255.0

    features = features.reshape(1, 784)

    return canvas, features
