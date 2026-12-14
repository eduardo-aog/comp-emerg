import os
import numpy as np
import keras
from keras import layers
from tensorflow import data as tf_data
import matplotlib.pyplot as plt

num_skipped = 0
for folder_name in ("angry", "happy", "sad", "surprised"):
    folder_path = os.path.join("Emotions", folder_name)
    for fname in os.listdir(folder_path):
        fpath = os.path.join(folder_path, fname)
        try:
            with open(fpath, "rb") as fobj:
                header = fobj.read(10)
            is_valid = header.startswith(b"\x89PNG\r\n\x1a\n") or (b"JFIF" in header)
        except OSError:
            is_valid = False

        if not is_valid:
            num_skipped += 1
            # Delete corrupted image
            os.remove(fpath)

print(f"Deleted {num_skipped} images.")
