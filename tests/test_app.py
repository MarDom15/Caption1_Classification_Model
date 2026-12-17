import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import apps


def test_example_gives_the_same_class_as_the_training_notebook():
    """With the old division by 255 the app answered 'nevus' here."""
    results = apps.predict_image(apps.load_model(), Image.open(apps.EXAMPLE))
    assert next(iter(results)) == "dermatofibroma"
    assert abs(sum(results.values()) - 1) < 1e-3


def test_image_with_transparency():
    assert apps.preprocess_image(Image.new("RGBA", (50, 80))).shape == (1, 224, 224, 3)
