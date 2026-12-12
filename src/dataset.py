
"""Load and prepare images from the TrashNet dataset."""

import os
import numpy as np
from PIL import Image


def load_dataset(dataset_path, image_size=64):

    images = []
    labels = []

    classes = sorted([
        folder for folder in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, folder))
    ])

    for class_index, category in enumerate(classes):

        folder = os.path.join(dataset_path, category)

        for image_name in os.listdir(folder):

            image_path = os.path.join(folder, image_name)

            try:
                img = Image.open(image_path).convert("RGB")
                img = img.resize((image_size, image_size))

                images.append(np.array(img))
                labels.append(class_index)

            except Exception:
                print("Skipped:", image_path)

    X = np.array(images)
    y = np.array(labels)

    return X, y, classes
