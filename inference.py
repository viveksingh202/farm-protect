"""Farm-Protect inference only. No training, dataset download, or external API."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")

import json
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
import keras

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "farm_protect_model.keras"
CLASSES_PATH = ROOT / "farm_protect_classes.json"
MAX_UPLOAD = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


class FarmProtect:
    """One cached runtime for the exact uploaded Keras model."""

    def __init__(self, model_path=MODEL_PATH, classes_path=CLASSES_PATH):
        metadata = json.loads(Path(classes_path).read_text(encoding="utf-8"))
        self.class_names = list(metadata["class_names"])
        self.image_size = int(metadata["image_size"])
        self.model = keras.models.load_model(model_path, compile=False, safe_mode=True)
        self.extractor = self.model.get_layer("frozen_CNN")
        self.head = self.model.get_layer("hybrid_classifier_head")
        if tuple(self.model.input_shape[1:]) != (self.image_size, self.image_size, 3):
            raise ValueError("The model input shape and saved image size do not match.")
        if self.model.output_shape[-1] != len(self.class_names):
            raise ValueError("The number of model outputs and class names do not match.")

    def preprocess(self, image):
        # Exactly the model's training input convention: raw RGB 0..255.
        # Rescaling to [-1, 1] is already inside the saved model.
        image = ImageOps.exif_transpose(image).convert("RGB")
        resized = image.resize((self.image_size, self.image_size))
        rgb = np.asarray(resized, dtype=np.uint8)
        return rgb, tf.convert_to_tensor(rgb[None], dtype=tf.float32)

    def predict_with_gradcam(self, image):
        rgb, x = self.preprocess(image)
        features = self.extractor(x, training=False)

        with tf.GradientTape() as tape:
            tape.watch(features)
            logits = self.head(features, training=False)
            predicted = tf.argmax(logits[0], output_type=tf.int32)
            selected_logit = tf.gather(logits[0], predicted)

        gradients = tape.gradient(selected_logit, features)
        if gradients is None:
            raise RuntimeError("Cannot compute Grad-CAM gradients for this model.")

        weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        heat = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))[0]
        heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
        heat = tf.image.resize(heat[..., None], (self.image_size, self.image_size))
        heat = np.clip(heat.numpy().squeeze(), 0.0, 1.0)
        probabilities = tf.nn.softmax(logits[0]).numpy()
        index = int(predicted.numpy())

        # JET-like color mapping, implemented with NumPy to keep dependencies small.
        color = np.stack([
            np.clip(1.5 - np.abs(4 * heat - 3), 0, 1),
            np.clip(1.5 - np.abs(4 * heat - 2), 0, 1),
            np.clip(1.5 - np.abs(4 * heat - 1), 0, 1)
        ], axis=-1)
        heatmap = np.uint8(np.round(255 * color))
        overlay = np.uint8(np.clip(rgb * 0.60 + color * 255 * 0.40, 0, 255))
        order = np.argsort(probabilities)[::-1]
        return {
            "label": self.class_names[index],
            "index": index,
            "confidence": float(probabilities[index]),
            "probabilities": probabilities,
            "top3": [(self.class_names[i], float(probabilities[i])) for i in order[:3]],
            "rgb": rgb,
            "heat": heat,
            "heatmap": heatmap,
            "overlay": overlay,
            "heat_has_positive_activation": bool(np.max(heat) > 0),
        }


def load_photo(data: bytes):
    """Decode the uploaded file with basic size and format checks."""
    if not data or len(data) > MAX_UPLOAD:
        raise ValueError("Select an image no larger than 10 MB.")
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Please use a smaller image (maximum 20 megapixels).")
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.load()
    return image
