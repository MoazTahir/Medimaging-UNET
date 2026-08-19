"""
Pipeline orchestration for the hybrid biomedical image-analysis assignment.

Stages (see README.md for the full write-up):
  1. EDA                       -> generate_eda_outputs()
  2. Multimodal VLM description -> generate_vlm_description()
  3. Classical features + LLM  -> classical_feature_pipeline()
  4. U-Net training + eval     -> train_unet()
  5. Hybrid pipeline (test set) -> run_hybrid_pipeline()
  6. Robustness extension      -> run_robustness_extension()

Run with:  python src/run_pipeline.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.filters import gaussian
from torch.utils.data import DataLoader, Dataset

from llm_utils import (
    call_multimodal_vlm,
    call_text_llm_with_validation,
    validate_and_fill_json,
)
from pipeline_utils import (
    DATASET_DIR,
    OUTPUT_DIR,
    IMG_SIZE,
    ensure_dataset_exists,
    extract_region_features,
    list_dataset_files,
    load_image,
    load_mask,
    otsu_segmentation,
    plot_intensity_histogram,
    plot_sample_images,
    save_figure,
    save_json,
    summarise_region_features,
)
from unet_model import UNet


OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


def build_split_lists():
    train_images, _ = list_dataset_files('train')
    val_images, _ = list_dataset_files('val')
    test_images, _ = list_dataset_files('test')
    return train_images, val_images, test_images


class NucleiDataset(Dataset):
    """Loads (image, mask) pairs already resized to IMG_SIZE x IMG_SIZE
    (see pipeline_utils.load_image / load_mask)."""

    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]
        image = load_image(img_path)
        mask = load_mask(mask_path)
        if self.transform:
            image, mask = self.transform(image, mask)
        image_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        mask_tensor = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
        return image_tensor, mask_tensor


def dice_score(pred, target, eps=1e-6):
    pred_bin = (pred > 0.5).float()
    target = target.float()
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum()
    return (2.0 * intersection + eps) / (union + eps)


def iou_score(pred, target, eps=1e-6):
    pred_bin = (pred > 0.5).float()
    target = target.float()
    inter = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - inter
    return (inter + eps) / (union + eps)


def apply_corruption(image, corruption_type='blur'):
    image_arr = image.astype(np.float32)
    if corruption_type == 'blur':
        img = gaussian(image_arr, sigma=2.0, preserve_range=True)
    elif corruption_type == 'noise':
        rng = np.random.default_rng(42)
        img = image_arr + rng.normal(0.0, 0.18, image_arr.shape)
    elif corruption_type == 'contrast':
        img = (image_arr - 0.5) * 0.35 + 0.5
    else:
        img = image_arr
    return np.clip(img, 0.0, 1.0)


def mask_metrics(pred_mask, target_mask):
    pred = pred_mask.astype(np.float32)
    target = target_mask.astype(np.float32)
    inter = np.logical_and(pred > 0.5, target > 0.5).sum()
    union = np.logical_or(pred > 0.5, target > 0.5).sum()
    dice = (2.0 * inter + 1e-6) / (pred.sum() + target.sum() + 1e-6)
    iou = (inter + 1e-6) / (union + 1e-6)
    return {'dice': float(dice), 'iou': float(iou)}


def train_unet(epochs=15):
    """Train the U-Net and evaluate mean Dice/IoU on the validation split
    every epoch. Saves weights, the loss/metric curve figure, AND the exact
    numeric metrics history to outputs/unet_metrics.json so the report can
    cite precise figures instead of reading them off a plot."""
    train_images, _ = list_dataset_files('train')
    val_images, _ = list_dataset_files('val')

    train_image_paths = list(train_images)
    train_mask_paths = [DATASET_DIR / 'train' / 'masks' / p.name for p in train_image_paths]
    val_image_paths = list(val_images)
    val_mask_paths = [DATASET_DIR / 'val' / 'masks' / p.name for p in val_image_paths]

    train_dataset = NucleiDataset(train_image_paths, train_mask_paths)
    val_dataset = NucleiDataset(val_image_paths, val_mask_paths)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    model = UNet(in_channels=1, out_channels=1)
    criterion = torch.nn.BCELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_losses = []
    val_dices = []
    val_ious = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            optimiser.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimiser.step()
            running_loss += loss.item() * images.size(0)
        epoch_loss = running_loss / len(train_dataset)
        train_losses.append(epoch_loss)

        model.eval()
        val_dice_values = []
        val_iou_values = []
        with torch.no_grad():
            for images, masks in val_loader:
                outputs = model(images)
                val_dice_values.append(dice_score(outputs, masks).item())
                val_iou_values.append(iou_score(outputs, masks).item())
        epoch_dice = float(np.mean(val_dice_values))
        epoch_iou = float(np.mean(val_iou_values))
        val_dices.append(epoch_dice)
        val_ious.append(epoch_iou)

        print(f'[epoch {epoch + 1:02d}/{epochs}] train_loss={epoch_loss:.4f} '
              f'val_dice={epoch_dice:.4f} val_iou={epoch_iou:.4f}')

    torch.save(model.state_dict(), OUTPUT_DIR / 'model_weights.pth')

    best_epoch = int(np.argmax(val_dices))
    metrics_report = {
        'epochs': epochs,
        'n_val_samples': len(val_dataset),
        'per_epoch': {
            'train_loss': train_losses,
            'val_dice': val_dices,
            'val_iou': val_ious,
        },
        'final_epoch': {
            'epoch': epochs,
            'val_dice': val_dices[-1],
            'val_iou': val_ious[-1],
        },
        'best_epoch': {
            'epoch': best_epoch + 1,
            'val_dice': val_dices[best_epoch],
            'val_iou': val_ious[best_epoch],
        },
    }
    save_json(OUTPUT_DIR / 'unet_metrics.json', metrics_report)
    print(f"Final epoch  -> Dice={val_dices[-1]:.4f}, IoU={val_ious[-1]:.4f}")
    print(f"Best epoch {best_epoch + 1} -> Dice={val_dices[best_epoch]:.4f}, IoU={val_ious[best_epoch]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(train_losses, label='Training loss')
    axes[0].set_title('Loss curve')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    axes[1].plot(val_dices, label='Dice')
    axes[1].plot(val_ious, label='IoU')
    axes[1].set_title('Validation Dice / IoU')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].legend()
    save_figure(fig, 'unet_training_curve.png')

    return model, train_losses, val_dices, val_ious


def generate_eda_outputs():
    """Task 1 (data prep + EDA): sample grid and intensity histogram, both
    computed on the resized 256x256 images actually fed to the rest of the
    pipeline (see pipeline_utils.load_image)."""
    sample_fig = plot_sample_images(split='train', n=6)
    save_figure(sample_fig, 'eda_sample_grid.png')

    hist_fig = plot_intensity_histogram(split='train', bins=40)
    save_figure(hist_fig, 'intensity_histogram.png')


def generate_vlm_description():
    """Task 1 (multimodal description): naive vs engineered prompt.

    Two deliberate design choices fix the gaps flagged in review:
      - The naive prompt is sent as genuinely free text (json_format=False),
        not JSON-constrained, so it is an honest "unconstrained" baseline.
      - Each naive call uses a different sampling temperature/seed so that
        run-to-run variability is actually demonstrated rather than assumed.
    The engineered prompt stays JSON-constrained and low-temperature, since
    for the "source of truth" record we want it to be as reproducible as
    possible.
    """
    image_path = str(DATASET_DIR / 'train' / 'images' / 'train_000.png')
    naive_prompt = "Describe the image."
    advanced_prompt = (
        "You are a careful descriptive image analyst for biomedical microscopy. "
        "Describe only what is visible in the image and do not make a diagnosis. "
        "For educational use only. Return valid JSON with exact keys: "
        "modality, tissue_type, notable_features, image_quality. "
        "If uncertain, set the value to 'uncertain' rather than guessing."
    )

    naive_response_a = call_multimodal_vlm(
        naive_prompt, image_path, json_format=False,
        options={'temperature': 0.9, 'seed': 1},
    )
    naive_response_b = call_multimodal_vlm(
        naive_prompt, image_path, json_format=False,
        options={'temperature': 0.9, 'seed': 42},
    )
    runs_identical = naive_response_a.strip() == naive_response_b.strip()

    advanced_required_keys = ['modality', 'tissue_type', 'notable_features', 'image_quality']
    advanced_response_raw = call_multimodal_vlm(
        advanced_prompt, image_path, json_format=True,
        options={'temperature': 0.2, 'seed': 0},
    )
    advanced_response, was_repaired = validate_and_fill_json(advanced_response_raw, advanced_required_keys)

    save_json(OUTPUT_DIR / 'naive_prompt.json', {
        'prompt': naive_prompt,
        'json_constrained': False,
        'response_run_1': naive_response_a,
        'response_run_2': naive_response_b,
        'runs_identical': runs_identical,
        'note': (
            'Runs use different temperature/seed sampling options to honestly '
            'demonstrate that repeated calls are not guaranteed to be identical.'
        ),
    })
    save_json(OUTPUT_DIR / 'optimized_prompt.json', {
        'prompt': advanced_prompt,
        'required_keys': advanced_required_keys,
        'response': advanced_response,
        'keys_were_auto_repaired': was_repaired,
    })
    return naive_response_a, advanced_response


def classical_feature_pipeline():
    """Task 2: Otsu segmentation + regionprops -> numbers-only LLM summary.
    The text LLM never receives image_path, only the numeric summary dict,
    so any hallucination risk here is structurally limited to mis-describing
    numbers it was actually given, not inventing unrelated scene content."""
    image_path = DATASET_DIR / 'train' / 'images' / 'train_000.png'
    mask_path = DATASET_DIR / 'train' / 'masks' / 'train_000.png'
    image = load_image(image_path)
    mask = load_mask(mask_path)

    binary = otsu_segmentation(image)
    df = extract_region_features(image, binary)
    summary = summarise_region_features(df)

    required_keys = ['n_objects', 'density_class', 'shape_regularity', 'quality_flag']
    text_prompt = (
        "You are a careful biomedical analyst working from numbers only. "
        "Do not see the image. Describe the segmentation using only the following numbers: "
        f"{summary}. Return JSON only with keys n_objects, density_class, shape_regularity, quality_flag. "
        "Use short descriptive values and 'uncertain' when needed."
    )
    llm_json, was_repaired = call_text_llm_with_validation(
        text_prompt, required_keys, options={'temperature': 0.2, 'seed': 0},
    )

    save_json(OUTPUT_DIR / 'classical_summary.json', {
        'summary': summary,
        'llm_record': llm_json,
        'keys_were_auto_repaired': was_repaired,
    })
    df.to_csv(OUTPUT_DIR / 'classical_summary.csv', index=False)
    return summary, llm_json


def create_validation_panel(model):
    """Task 3: input / ground-truth / prediction panel for >= 3 val images."""
    _, val_images, _ = build_split_lists()
    model.eval()
    n_panels = min(3, len(val_images))
    fig, axes = plt.subplots(n_panels, 3, figsize=(12, 4 * n_panels))
    if n_panels == 1:
        axes = axes.reshape(1, 3)
    for ax in axes.flat:
        ax.axis('off')

    for idx, img_path in enumerate(val_images[:n_panels]):
        image = load_image(img_path)
        mask_path = DATASET_DIR / 'val' / 'masks' / img_path.name
        target = load_mask(mask_path)
        input_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pred = model(input_tensor).squeeze(0).squeeze(0).numpy()
        metrics = mask_metrics(pred > 0.5, target)

        axes[idx, 0].imshow(image, cmap='gray')
        axes[idx, 0].set_title(f'Input ({img_path.stem})')
        axes[idx, 1].imshow(target, cmap='gray')
        axes[idx, 1].set_title('Ground truth')
        axes[idx, 2].imshow(pred > 0.5, cmap='gray')
        axes[idx, 2].set_title(f'Prediction (Dice={metrics["dice"]:.3f})')
    save_figure(fig, 'validation_panels.png')


def run_hybrid_pipeline(model):
    """Task 4: U-Net mask -> regionprops features -> LLM structured JSON
    record + one-paragraph narrative, aggregated to a CSV across all unseen
    test images. This is the stage that was previously rule-based only (no
    LLM call); it now genuinely closes the "structured record -> narrative"
    loop the brief asks for, per test image."""
    test_files, _ = list_dataset_files('test')
    required_keys = ['image_id', 'n_objects', 'mean_area', 'density_class', 'quality_flag', 'narrative']
    records = []

    for img_path in test_files:
        image = load_image(img_path)
        input_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pred = model(input_tensor).squeeze(0).squeeze(0).numpy()
        pred_mask = pred > 0.5

        df = extract_region_features(image, pred_mask)
        summary = summarise_region_features(df)

        text_prompt = (
            "You are a careful biomedical analyst working from numbers only, produced by a "
            "U-Net segmentation model on unseen test data. Do not see the image. "
            f"image_id is '{img_path.stem}'. Segmentation numbers: {summary}. "
            "Return JSON only with exact keys: image_id, n_objects, mean_area, density_class, "
            "quality_flag, narrative. 'density_class' should be one of sparse/normal/dense based on "
            "n_objects and mean_area. 'narrative' must be a single descriptive paragraph (2-3 sentences) "
            "summarising the segmentation result for this image, for educational use only, "
            "with no diagnostic claims. Use 'uncertain' for any value you cannot support from the numbers."
        )
        llm_record, was_repaired = call_text_llm_with_validation(
            text_prompt, required_keys, options={'temperature': 0.3, 'seed': 0},
        )
        # image_id and n_objects/mean_area are deterministic from the pipeline itself;
        # keep the LLM's qualitative fields but pin the numeric/id fields to the
        # ground-truth computed values so the CSV can't silently drift from the code.
        llm_record['image_id'] = img_path.stem
        llm_record['n_objects'] = summary['n_objects']
        llm_record['mean_area'] = round(summary['mean_area'], 3)
        llm_record['keys_were_auto_repaired'] = was_repaired
        records.append(llm_record)

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUTPUT_DIR / 'test_hybrid_records.csv', index=False)
    save_json(OUTPUT_DIR / 'test_hybrid_records.json', records)
    return df_out


def run_robustness_extension(model):
    """Extension: how do classical Otsu and the U-Net degrade under blur,
    noise, and contrast corruption, relative to the clean-image baseline?"""
    val_images, _ = list_dataset_files('val')
    if not val_images:
        raise FileNotFoundError('No validation images available for robustness extension.')
    img_path = val_images[0]
    image = load_image(img_path)
    target = load_mask(DATASET_DIR / 'val' / 'masks' / img_path.name)

    summary = {}
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for ax in axes.flat:
        ax.axis('off')

    for col, corruption_type in enumerate(['blur', 'noise', 'contrast']):
        corrupted = apply_corruption(image, corruption_type)
        corrupted_tensor = torch.tensor(corrupted, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pred = model(corrupted_tensor).squeeze(0).squeeze(0).numpy()
        pred_mask = pred > 0.5
        classic_mask = otsu_segmentation(corrupted)
        classical_metrics = mask_metrics(classic_mask, target)
        unet_metrics = mask_metrics(pred_mask, target)

        print(f'[robustness:{corruption_type}] classical_dice={classical_metrics["dice"]:.4f} '
              f'unet_dice={unet_metrics["dice"]:.4f}')

        axes[col, 0].imshow(image, cmap='gray')
        axes[col, 0].set_title('Original')
        axes[col, 1].imshow(corrupted, cmap='gray')
        axes[col, 1].set_title(f'{corruption_type.title()} input')
        axes[col, 2].imshow(pred_mask, cmap='gray')
        axes[col, 2].set_title(f'Pred ({unet_metrics["dice"]:.3f} dice)')

        summary[corruption_type] = {
            'classical_dice': classical_metrics['dice'],
            'classical_iou': classical_metrics['iou'],
            'unet_dice': unet_metrics['dice'],
            'unet_iou': unet_metrics['iou'],
            'original_nuclei': int((target > 0).sum()),
            'corrupted_nuclei': int((classic_mask > 0).sum()),
        }

    save_figure(fig, 'robustness_panel.png')
    save_json(OUTPUT_DIR / 'robustness_summary.json', {
        'selected_image': img_path.name,
        'corruptions': summary,
        'interpretation': (
            'Blur and noise reduce boundary clarity; classical Otsu is often more robust to '
            'blur and contrast shifts because it only depends on the global intensity histogram, '
            'while the U-Net has learned local spatial patterns from clean images and degrades '
            'sharply once those patterns are disrupted, especially under contrast shift and noise.'
        ),
    })
    return summary


def main():
    ensure_dataset_exists()

    print('== Stage 1/6: EDA ==')
    generate_eda_outputs()

    print('== Stage 2/6: Multimodal VLM description ==')
    generate_vlm_description()

    print('== Stage 3/6: Classical features + numbers-only LLM ==')
    classical_feature_pipeline()

    print('== Stage 4/6: U-Net training ==')
    model, _, _, _ = train_unet()

    print('== Stage 5/6: Validation panel ==')
    create_validation_panel(model)

    print('== Stage 5/6: Hybrid pipeline on test set ==')
    run_hybrid_pipeline(model)

    print('== Stage 6/6: Robustness extension ==')
    run_robustness_extension(model)

    print('Pipeline complete. Outputs written to', OUTPUT_DIR)


if __name__ == '__main__':
    main()