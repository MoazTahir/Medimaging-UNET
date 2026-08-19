"""
Shared low-level helpers for the hybrid biomedical image-analysis pipeline.

Responsibilities kept in this module (kept separate from run_pipeline.py so
that dataset I/O, classical image processing and plotting stay reusable and
independently testable):

- dataset path resolution and file listing
- image / mask loading with the required 256x256 preprocessing
- Otsu thresholding + connected-component region features
- small plotting utilities used by the EDA and evaluation stages
- generic JSON / figure saving helpers
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage import measure
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_DATASET_DIR = Path(__file__).resolve().parents[2] / 'nuclei_dataset'
DATASET_DIR = PROJECT_ROOT / 'nuclei_dataset'
if not DATASET_DIR.exists():
    DATASET_DIR = LEGACY_DATASET_DIR

OUTPUT_DIR = PROJECT_ROOT / 'outputs'
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Assignment brief requires resizing every image to a common 256x256 size.
# This also keeps every image compatible with the U-Net, which downsamples
# by a factor of 16 (256 / 16 = 16, an exact integer at every level).
IMG_SIZE = 256


def ensure_dataset_exists():
    """Fail fast with a clear message if the dataset folder is missing."""
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f'Dataset directory not found at {DATASET_DIR}. '
            'Place the nuclei_dataset/ folder (with train/val/test subfolders) '
            'either inside the project root or one level above it.'
        )
    for split in ('train', 'val', 'test'):
        images, masks = list_dataset_files(split)
        if not images or not masks:
            raise FileNotFoundError(
                f'Expected images and masks in {DATASET_DIR / split}, found '
                f'{len(images)} images and {len(masks)} masks.'
            )


def load_image(path, size=IMG_SIZE):
    """Load a microscopy image as grayscale, resized to size x size, in [0, 1].

    Bilinear resampling is used because it is the standard choice for
    continuous-valued intensity images (as opposed to label/mask images,
    which must use nearest-neighbour resampling instead, see load_mask).
    """
    img = Image.open(path).convert('L')
    img = img.resize((size, size), resample=Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def load_mask(path, size=IMG_SIZE):
    """Load a binary segmentation mask, resized to size x size.

    Nearest-neighbour resampling is used so the mask stays strictly binary
    (bilinear/bicubic resampling would introduce fractional grey values at
    object boundaries).
    """
    mask = Image.open(path).convert('L')
    mask = mask.resize((size, size), resample=Image.Resampling.NEAREST)
    arr = np.asarray(mask, dtype=np.uint8)
    return (arr > 0).astype(np.uint8)


def list_dataset_files(split):
    split_dir = DATASET_DIR / split
    images_dir = split_dir / 'images'
    masks_dir = split_dir / 'masks'
    return sorted(images_dir.glob('*.png')), sorted(masks_dir.glob('*.png'))


def save_json(path, payload):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / name, dpi=200)
    plt.close(fig)


def otsu_segmentation(image):
    """Classical baseline segmentation: Otsu threshold + morphological cleanup."""
    image_arr = image.astype(np.float32)
    thresh = threshold_otsu(image_arr)
    binary = image_arr > thresh
    binary = remove_small_objects(binary.astype(bool), min_size=20)
    binary = remove_small_holes(binary, area_threshold=50)
    return binary.astype(np.uint8)


def extract_region_features(image, mask):
    """Connected-component labeling + regionprops feature table.

    Single source of truth for per-object region features, used by both the
    Task 2 classical-feature step and the Task 4 hybrid pipeline so the two
    stages stay numerically consistent and there is no duplicated logic.

    Returns a pandas DataFrame with one row per detected object.
    """
    labeled = measure.label(mask > 0)
    props = measure.regionprops_table(
        labeled,
        intensity_image=image,
        properties=(
            'label', 'area', 'eccentricity', 'solidity',
            'mean_intensity', 'bbox_area', 'extent',
        ),
    )
    return pd.DataFrame(props)


def summarise_region_features(df):
    """Reduce a region-feature DataFrame to the numbers-only summary dict
    that is handed to the text-only LLM (it never sees the image)."""
    if df.empty:
        return {
            'n_objects': 0,
            'mean_area': 0.0,
            'mean_eccentricity': 0.0,
            'mean_solidity': 0.0,
            'mean_intensity': 0.0,
        }
    return {
        'n_objects': int(len(df)),
        'mean_area': float(df['area'].mean()),
        'mean_eccentricity': float(df['eccentricity'].mean()),
        'mean_solidity': float(df['solidity'].mean()),
        'mean_intensity': float(df['mean_intensity'].mean()),
    }


def plot_sample_images(split='train', n=6):
    files, _ = list_dataset_files(split)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, img_path in zip(axes.flat, files[:n]):
        img = load_image(img_path) * 255.0
        ax.imshow(img.astype(np.uint8), cmap='gray')
        ax.set_title(img_path.stem)
        ax.axis('off')
    for ax in axes.flat[n:]:
        ax.axis('off')
    return fig


def plot_intensity_histogram(split='train', bins=30):
    files, _ = list_dataset_files(split)
    values = []
    for img_path in files:
        img = load_image(img_path) * 255.0
        values.extend(img.ravel())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=bins, range=(0, 255), color='steelblue', alpha=0.8)
    ax.set_title('Image intensity histogram (post-resize, 256x256)')
    ax.set_xlabel('Pixel intensity')
    ax.set_ylabel('Frequency')
    return fig