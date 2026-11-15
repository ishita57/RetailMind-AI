"""Day 8: Grad-CAM, which shows where the classifier looks."""
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.images import TRANSFER_SIZE
from src.vision import load_catalog_image, load_classifier


def make_gradcam(model, image):
    """Returns a heatmap (same height/width as the image, values 0-1) and the class probabilities."""
    # the pretrained ResNet is the one layer that is itself a model; the layers after it are the head
    base = [layer for layer in model.layers if isinstance(layer, keras.Model)][0]
    head_layers = model.layers[model.layers.index(base) + 1:]

    # same preparation the model does inside: resize, then scale pixels to -1..1
    x = tf.convert_to_tensor(image[np.newaxis].astype("float32"))
    x = tf.image.resize(x, (TRANSFER_SIZE, TRANSFER_SIZE))
    x = x / 127.5 - 1.0

    with tf.GradientTape() as tape:
        features = base(x, training=False)       # last feature map of the ResNet
        tape.watch(features)
        out = features
        for layer in head_layers:
            out = layer(out)
        class_index = int(tf.argmax(out[0]))
        score = out[:, class_index]

    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)    # importance of each feature channel
    cam = tf.reduce_sum(features * weights, axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)

    heatmap = tf.image.resize(cam[..., tf.newaxis], image.shape[:2]).numpy()[..., 0]
    return heatmap, out[0].numpy()


def explain_image(image_path) -> dict:
    """One simple function: category, confidence and the Grad-CAM heatmap for an image file."""
    model, class_names = load_classifier()
    image = load_catalog_image(image_path)
    heatmap, probs = make_gradcam(model, image)
    best = int(probs.argmax())
    return {
        "category": class_names[best],
        "confidence": round(float(probs[best]), 3),
        "heatmap": heatmap,
    }
