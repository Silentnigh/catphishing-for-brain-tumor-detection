"""
CATphishing Pipeline - data_setup.py

"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split



DATA_ROOT = "data"

# ─────────────────────────────────────────
# CPU-OPTIMIZED CONFIG
# Key changes vs GPU version:
#   IMG_SIZE        64  (not 128) — 4× fewer pixels per image
#   LATENT_DIM     128  (not 256) — 2× smaller latent
#   NOISE_STEPS    100  (not 500) — 5× faster generation
#   EPOCHS_LDM      40  (not 100) — enough for CPU convergence
#   BATCH_SIZE      16  — fits CPU RAM comfortably
# ─────────────────────────────────────────
IMG_SIZE             = 64    # CPU sweet spot — still captures MRI structure
NUM_CLASSES          = 2
NUM_CENTERS          = 3
LATENT_DIM           = 128   # enough expressiveness for MRI
NOISE_STEPS          = 100   # 100 steps → good quality, fast on CPU
SYNTHETIC_PER_CENTER = 300   # 300 × 3 centers = 900 total synthetic images
EPOCHS_LDM           = 40    # 15 VAE warmup + 25 joint
EPOCHS_CLF           = 20
BATCH_SIZE           = 16
RANDOM_SEED          = 42

CLASS_MAP = {
    "healthy": 0,
    "glioma":   1,
    "Ependimoma":1
    
}
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# CPU threading — use all available cores
tf.config.threading.set_intra_op_parallelism_threads(0)  # 0 = auto
tf.config.threading.set_inter_op_parallelism_threads(0)

os.makedirs("saved_models",   exist_ok=True)
os.makedirs("synthetic_data", exist_ok=True)


def load_images_from_folder(folder, label, img_size=IMG_SIZE):
    images, labels = [], []
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")

    if not os.path.exists(folder):
        print(f"  ⚠️  Not found: {folder} — skipping.")
        return np.array([]), np.array([])

    files = [f for f in os.listdir(folder) if f.lower().endswith(valid_exts)]
    if not files:
        print(f"  ⚠️  No images in: {folder}")
        return np.array([]), np.array([])

    for fname in files:
        try:
            img = load_img(os.path.join(folder, fname),
                           color_mode="grayscale",
                           target_size=(img_size, img_size))
            arr = img_to_array(img) / 255.0
            images.append(arr.astype(np.float32))
            labels.append(label)
        except Exception as e:
            print(f"  ⚠️  Skipping {fname}: {e}")

    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)


def load_center_data(center_folder, img_size=IMG_SIZE):
    all_X, all_y = [], []
    for class_name, label in CLASS_MAP.items():
        X, y = load_images_from_folder(
            os.path.join(center_folder, class_name), label, img_size)
        if len(X):
            all_X.append(X); all_y.append(y)

    if not all_X:
        raise ValueError(f"No images loaded from: {center_folder}")

    X = np.concatenate(all_X)
    y = np.concatenate(all_y)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


def load_all_centers():
    center_folders = sorted([
        d for d in os.listdir(DATA_ROOT)
        if os.path.isdir(os.path.join(DATA_ROOT, d)) and d.startswith("center_")
    ])

    if not center_folders:
        raise FileNotFoundError(
            f"\n❌ No center_* folders in: {os.path.abspath(DATA_ROOT)}\n"
            f"   Expected: data/center_1/tumor/  and  data/center_1/healthy/\n"
        )

    print("=" * 55)
    print(f"  MRI Data Root : {os.path.abspath(DATA_ROOT)}")
    print(f"  Image Size    : {IMG_SIZE}×{IMG_SIZE}")
    print(f"  Noise Steps   : {NOISE_STEPS}  (CPU optimized)")
    print(f"  LDM Epochs    : {EPOCHS_LDM}")
    print("=" * 55)

    centers = {}
    for i, folder_name in enumerate(center_folders):
        X, y = load_center_data(os.path.join(DATA_ROOT, folder_name))
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)
        centers[i] = {
            "X_train": X_train, "y_train": y_train,
            "X_val":   X_val,   "y_val":   y_val,
            "name":    folder_name
        }
        n = len(X)
        print(f"  {folder_name:12s} │ {n:4d} imgs │ "
              f"tumor={int(y.sum()):4d} healthy={n-int(y.sum()):4d} │ "
              f"train={len(X_train)} val={len(X_val)}")

    print("=" * 55)
    print(f"  ✅ {len(centers)} centers loaded.\n")
    return centers


if __name__ == "__main__":
    c = load_all_centers()
    X0 = c[0]["X_train"]
    print(f"Shape={X0.shape}  range=[{X0.min():.3f}, {X0.max():.3f}]")
    print("✅ Data OK.")
