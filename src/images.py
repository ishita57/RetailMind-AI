"""Loads the Fashion Product Images subset (the same sample as Day 6)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras

from src.config import ROOT

DATA_DIR = ROOT / "data" / "fashion-product-images-small"
IMAGE_SIZE = (80, 60)      # height, width of the images we load
TRANSFER_SIZE = 128        # size the pretrained ResNet gets to see


def load_product_images(top_n=10, per_class=600):
    """10 biggest article types, up to 600 images each. Returns X, y, class_names, paths."""
    styles = pd.read_csv(DATA_DIR / "styles.csv", on_bad_lines="skip")
    top_types = styles["articleType"].value_counts().head(top_n).index
    styles = styles[styles["articleType"].isin(top_types)]
    styles = styles.sample(frac=1, random_state=42).groupby("articleType").head(per_class)

    images, labels, paths = [], [], []
    for _, row in styles.iterrows():
        path = DATA_DIR / "images" / (str(row["id"]) + ".jpg")
        if not path.exists():
            continue
        img = keras.utils.load_img(path, target_size=IMAGE_SIZE)
        images.append(keras.utils.img_to_array(img))
        labels.append(row["articleType"])
        paths.append(path)

    X = np.array(images, dtype="uint8")
    class_names = sorted(set(labels))
    y = np.array([class_names.index(name) for name in labels])
    return X, y, class_names, paths


def split_indices(y):
    """Same 80/20 split as Day 6, returned as index arrays."""
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
