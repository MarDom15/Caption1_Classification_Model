from pathlib import Path

import numpy as np
import streamlit as st
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "Models/final_model.tflite"
EXAMPLE = ROOT / "tests/data/example.png"
CLASS_LABELS = [
    "actinic keratosis",
    "basal cell carcinoma",
    "dermatofibroma",
    "melanoma",
    "nevus",
    "pigmented benign keratosis",
    "squamous cell carcinoma",
    "vascular lesion",
]


def preprocess_image(img):
    """Same preparation as preprocess_input of ResNet50 in the training: BGR, minus the ImageNet mean."""
    pixels = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32)
    return (pixels[..., ::-1] - np.array([103.939, 116.779, 123.68], dtype=np.float32))[None]


def predict_image(interpreter, img):
    """Return {label: probability}, highest first."""
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], preprocess_image(img))
    interpreter.invoke()
    scores = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0]
    return {CLASS_LABELS[i]: float(scores[i]) for i in np.argsort(scores)[::-1]}


@st.cache_resource
def load_model():
    interpreter = Interpreter(str(MODEL_PATH))
    interpreter.allocate_tensors()
    return interpreter


def main():
    st.title("Skin Lesion Analyzer")
    st.warning("Student project for demonstration. Not a medical device: see a doctor about any skin change.")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    if uploaded_file is None:
        st.write("No image yet: this is the example.")
    img = Image.open(uploaded_file or EXAMPLE)
    st.image(img, width=350)
    results = predict_image(load_model(), img)
    st.subheader(f"Most likely: {next(iter(results))}")
    for label, probability in results.items():
        st.progress(probability, text=f"{label}: {probability:.1%}")


if __name__ == "__main__":
    main()
