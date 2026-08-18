import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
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


def ensure_dataset_exists():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f'Dataset directory not found at {DATASET_DIR}')


def load_image(path):
    img = Image.open(path).convert('L')
    return np.asarray(img, dtype=np.float32) / 255.0


def load_mask(path):
    mask = Image.open(path).convert('L')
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
    image_arr = image.astype(np.float32)
    thresh = threshold_otsu(image_arr)
    binary = image_arr > thresh
    binary = remove_small_objects(binary.astype(bool), min_size=20)
    binary = remove_small_holes(binary, area_threshold=50)
    return binary.astype(np.uint8)


def extract_regionprops(image, mask):
    labeled = measure.label(mask > 0)
    props = measure.regionprops_table(
        labeled,
        intensity_image=image,
        properties=(
            'label', 'area', 'bbox-0', 'bbox-1', 'bbox-2', 'bbox-3',
            'eccentricity', 'solidity', 'mean_intensity', 'intensity_mean',
            'filled_area', 'extent', 'image_intensity_mean', 'inertia_tensor_eigvals-0'
        )
    )
    return props


def plot_sample_images(split='train', n=6):
    files, _ = list_dataset_files(split)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, img_path in zip(axes.flat, files[:n]):
        img = np.asarray(Image.open(img_path).convert('L'), dtype=np.uint8)
        ax.imshow(img, cmap='gray')
        ax.set_title(img_path.stem)
        ax.axis('off')
    for ax in axes.flat[n:]:
        ax.axis('off')
    return fig


def plot_intensity_histogram(split='train', bins=30):
    files, _ = list_dataset_files(split)
    values = []
    for img_path in files:
        img = np.asarray(Image.open(img_path).convert('L'), dtype=np.uint8)
        values.extend(img.ravel())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=bins, range=(0, 255), color='steelblue', alpha=0.8)
    ax.set_title('Image intensity histogram')
    ax.set_xlabel('Pixel intensity')
    ax.set_ylabel('Frequency')
    return fig
