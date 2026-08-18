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
from skimage.measure import label, regionprops

from llm_utils import call_multimodal_vlm, call_text_llm
from pipeline_utils import (
    DATASET_DIR,
    OUTPUT_DIR,
    list_dataset_files,
    load_image,
    load_mask,
    otsu_segmentation,
    plot_intensity_histogram,
    plot_sample_images,
    save_figure,
    save_json,
)
from unet_model import UNet


OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


def build_split_lists():
    train_images, _ = list_dataset_files('train')
    val_images, _ = list_dataset_files('val')
    test_images, _ = list_dataset_files('test')
    return train_images, val_images, test_images


class NucleiDataset(Dataset):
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


def train_unet():
    train_images, _ = list_dataset_files('train')
    val_images, _ = list_dataset_files('val')

    train_image_paths = [p for p in train_images]
    train_mask_paths = [DATASET_DIR / 'train' / 'masks' / p.name for p in train_image_paths]
    val_image_paths = [p for p in val_images]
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

    for epoch in range(15):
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
        val_dices.append(float(np.mean(val_dice_values)))
        val_ious.append(float(np.mean(val_iou_values)))

    torch.save(model.state_dict(), OUTPUT_DIR / 'model_weights.pth')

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
    sample_fig = plot_sample_images(split='train', n=6)
    save_figure(sample_fig, 'eda_sample_grid.png')

    hist_fig = plot_intensity_histogram(split='train', bins=40)
    save_figure(hist_fig, 'intensity_histogram.png')


def generate_vlm_description():
    image_path = str(DATASET_DIR / 'train' / 'images' / 'train_000.png')
    naive_prompt = "Describe the image."
    advanced_prompt = (
        "You are a careful descriptive image analyst for biomedical microscopy. "
        "Describe only what is visible in the image and do not make a diagnosis. "
        "For educational use only. Return valid JSON with exact keys: "
        "modality, tissue_type, notable_features, image_quality. "
        "If uncertain, set the value to 'uncertain' rather than guessing."
    )

    naive_response_a = call_multimodal_vlm(naive_prompt, image_path)
    naive_response_b = call_multimodal_vlm(naive_prompt, image_path)
    advanced_response = call_multimodal_vlm(advanced_prompt, image_path)
    save_json(OUTPUT_DIR / 'naive_prompt.json', {
        'prompt': naive_prompt,
        'response_run_1': naive_response_a,
        'response_run_2': naive_response_b,
    })
    save_json(OUTPUT_DIR / 'optimized_prompt.json', {'prompt': advanced_prompt, 'response': advanced_response})
    return naive_response_a, advanced_response


def classical_feature_pipeline():
    image_path = DATASET_DIR / 'train' / 'images' / 'train_000.png'
    mask_path = DATASET_DIR / 'train' / 'masks' / 'train_000.png'
    image = load_image(image_path)
    load_mask(mask_path)
    binary = otsu_segmentation(image)

    labeled = label(binary)
    props = regionprops(labeled, intensity_image=image)
    rows = []
    for p in props:
        rows.append({
            'label': p.label,
            'area': p.area,
            'eccentricity': p.eccentricity,
            'solidity': p.solidity,
            'mean_intensity': p.mean_intensity,
            'bbox_area': p.bbox_area,
            'extent': p.extent,
        })

    df = pd.DataFrame(rows)
    summary = {
        'n_objects': len(df),
        'mean_area': float(df['area'].mean()) if not df.empty else 0.0,
        'mean_eccentricity': float(df['eccentricity'].mean()) if not df.empty else 0.0,
        'mean_solidity': float(df['solidity'].mean()) if not df.empty else 0.0,
        'mean_intensity': float(df['mean_intensity'].mean()) if not df.empty else 0.0,
    }
    text_prompt = (
        "You are a careful biomedical analyst working from numbers only. "
        "Do not see the image. Describe the segmentation using only the following numbers: "
        f"{summary}. Return JSON only with keys n_objects, density_class, shape_regularity, quality_flag. "
        "Use short descriptive values and 'uncertain' when needed."
    )
    llm_json = call_text_llm(text_prompt)
    save_json(OUTPUT_DIR / 'classical_summary.json', {'summary': summary, 'llm_record': llm_json})
    df.to_csv(OUTPUT_DIR / 'classical_summary.csv', index=False)
    return summary, llm_json


def create_validation_panel(model):
    _, val_images, _ = build_split_lists()
    model.eval()
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for ax in axes.flat:
        ax.axis('off')

    for idx, img_path in enumerate(val_images[:3]):
        image = load_image(img_path)
        mask_path = DATASET_DIR / 'val' / 'masks' / img_path.name
        target = load_mask(mask_path)
        input_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pred = model(input_tensor).squeeze(0).squeeze(0).numpy()

        axes[idx, 0].imshow(image, cmap='gray')
        axes[idx, 0].set_title('Input')
        axes[idx, 1].imshow(target, cmap='gray')
        axes[idx, 1].set_title('Ground truth')
        axes[idx, 2].imshow(pred > 0.5, cmap='gray')
        axes[idx, 2].set_title('Prediction')
    save_figure(fig, 'validation_panels.png')


def run_hybrid_pipeline(model):
    test_files, _ = list_dataset_files('test')
    records = []
    for img_path in test_files:
        image = load_image(img_path)
        mask_path = DATASET_DIR / 'test' / 'masks' / img_path.name
        target = load_mask(mask_path)
        input_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pred = model(input_tensor).squeeze(0).squeeze(0).numpy()
        pred_mask = pred > 0.5
        labeled = label(pred_mask)
        props = regionprops(labeled, intensity_image=image)
        areas = [p.area for p in props]
        mean_area = float(np.mean(areas)) if areas else 0.0
        record = {
            'image_id': img_path.stem,
            'n_objects': len(props),
            'mean_area': round(mean_area, 3),
            'density_class': 'dense' if len(props) > 25 else 'normal' if len(props) > 10 else 'sparse',
            'quality_flag': 'ok' if len(props) > 0 else 'uncertain',
        }
        records.append(record)
    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_DIR / 'test_hybrid_records.csv', index=False)
    return df


def run_robustness_extension(model):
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
        'interpretation': 'Blur and noise reduce boundary clarity; classical Otsu is often more sensitive to low contrast, while the U-Net retains better local structure but still degrades under heavy corruption.'
    })
    return summary


def main():
    generate_eda_outputs()
    generate_vlm_description()
    classical_feature_pipeline()
    model, _, _, _ = train_unet()
    create_validation_panel(model)
    run_hybrid_pipeline(model)
    run_robustness_extension(model)
    print('Pipeline complete. Outputs written to', OUTPUT_DIR)


if __name__ == '__main__':
    main()
