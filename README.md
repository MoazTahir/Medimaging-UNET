# Medimaging-UNET
This project implements a hybrid biomedical image-analysis pipeline for synthetic nuclei microscopy dataset. The workflow follows the step by step structure of:

1. Data preparation (grayscale conversion, resize to 256x256) and exploratory analysis
2. Direct multimodal VLM description using a local Ollama model
3. Classical image segmentation with Otsu thresholding and region features, interpreted by a numbers-only LLM
4. U-Net training and validation
5. End-to-end hybrid inference on unseen test images, producing structured JSON records and a per-image narrative

The goal is to combine a descriptive multimodal model, classical image-analysis methods, and a small neural network into an auditable pipeline that produces structured results rather than free-text guesses.

## Model choice: Qwen2.5-VL instead of Llama3.2-Vision

The brief asks for `llama3.2-vision`. Since that model is having issues being utilized, this project uses:

- **`qwen2.5vl:7b`** (falling back to `qwen2.5vl:3b`) as the multimodal vision-language model for Task 1
- **`qwen2.5:3b`** as the text-only model for Task 2 (numbers-only interpretation) and Task 4 (hybrid narrative)

This substitution is recorded here and in `src/llm_utils.py` so it is explicit and auditable, and is stated plainly in the report rather than left implicit.

## Project structure

- `src/run_pipeline.py`: full pipeline orchestration (all 5 tasks + robustness extension)
- `src/pipeline_utils.py`: dataset loading (with the required 256x256 resize), classical segmentation, region-feature extraction, and plotting
- `src/llm_utils.py`: local Ollama calls for the VLM and text LLM, including sampling-option control and JSON key validation/repair
- `src/unet_model.py`: compact U-Net implementation
- `outputs/`: generated figures, model weights, and structured records
- `requirements.txt`: Python dependencies

## Setup

1. Create or activate the project environment (Python 3.10+ recommended).
2. Install dependencies:
   `pip install -r requirements.txt`
3. Install and start [Ollama](https://ollama.com) locally, then pull the required models:
   ```
   ollama pull qwen2.5vl:7b
   ollama pull qwen2.5:3b
   ```
   If `qwen2.5vl:7b` is too large for your machine, the pipeline automatically falls back to `qwen2.5vl:3b` (see `VISION_MODELS` in `src/llm_utils.py`).

## Dataset

The dataset is stored inside the project repository at:

- `nuclei_dataset/`

with `train/`, `val/`, and `test/` subfolders, each containing `images/` and `masks/`. The script automatically loads these splits and resizes every image and mask to 256x256 (`pipeline_utils.IMG_SIZE`) before any further processing. Images are resized with bilinear interpolation, masks with nearest-neighbour interpolation to keep them strictly binary. It also keeps a fallback to the old sibling-location path for compatibility if the dataset folder is moved.

Run `ensure_dataset_exists()` failure messages will tell you exactly what's missing if the dataset isn't where the script expects it.

## Run the pipeline

From the project root:

`python src/run_pipeline.py`

This prints a stage-by-stage log (including per-epoch U-Net training/validation metrics and per-corruption-type robustness Dice/IoU) and writes all generated artefacts to `outputs/`.

## Generated outputs

- `outputs/eda_sample_grid.png`: sample train images (post-resize)
- `outputs/intensity_histogram.png`: intensity distribution (post-resize)
- `outputs/naive_prompt.json`: two free-text runs of the naive prompt (different sampling temperature/seed per run), with a `runs_identical` flag showing whether variability was actually observed
- `outputs/optimized_prompt.json`: the engineered, JSON-constrained prompt and its validated response
- `outputs/classical_summary.csv` / `outputs/classical_summary.json`: region feature table, numeric summary, and the validated numbers-only LLM interpretation
- `outputs/unet_metrics.json`: **exact** per-epoch train loss / val Dice / val IoU, plus the final-epoch and best-epoch metrics (no need to eyeball the plot)
- `outputs/unet_training_curve.png`: loss and validation metric curves
- `outputs/validation_panels.png`: input / ground-truth / prediction visualisation with per-image Dice
- `outputs/model_weights.pth`: trained U-Net weights
- `outputs/test_hybrid_records.csv` / `outputs/test_hybrid_records.json`: aggregated per-image structured records (image_id, n_objects, mean_area, density_class, quality_flag) **and** an LLM-generated one-paragraph narrative per test image
- `outputs/robustness_panel.png` / `outputs/robustness_summary.json`: Dice/IoU for classical vs U-Net segmentation under blur, noise, and contrast corruption

## Design choices worth noting

- **Resize to 256x256** happens once, centrally, in `pipeline_utils.load_image` / `load_mask`, so every downstream stage (EDA, classical segmentation, U-Net, hybrid inference) sees images at a consistent size, and the U-Net's four downsampling steps divide evenly into 256.
- **Naive vs engineered prompt** are now genuinely different in kind, not just in wording: the naive prompt is unconstrained free text with varied sampling settings per run (showing real run-to-run variability and letting the model hallucinate a totally different scene, e.g. a night sky), while the engineered prompt is JSON-constrained, low-temperature, and validated against the required key set.
- **JSON key validation/repair** (`llm_utils.validate_and_fill_json` / `call_text_llm_with_validation`) checks every structured LLM response against the assignment's required key list and fills any missing key with the pipeline's explicit `'uncertain'` convention rather than silently submitting an incomplete record — every repaired record is flagged with `keys_were_auto_repaired` so this is auditable.
- **Task 4 hybrid records now include an LLM-generated narrative**, not just rule-based fields: the LLM receives only the U-Net's regionprops summary (never the image) and returns a structured record plus a short descriptive paragraph, closing the "record -> narrative" step the brief asks for. The `image_id`, `n_objects`, and `mean_area` fields are pinned to the values computed directly from the code (not the LLM's numbers) so the CSV can never silently drift from the underlying segmentation.
- The outputs are intended for educational use only and are not clinically approved.

## Notes

- The VLM pipeline intentionally uses descriptive, non-diagnostic prompts and allows `uncertain` in JSON fields to reduce over-confident hallucination.
- The outputs are intended for educational use only and are not clinically approved.
- The project is structured so that each stage can be rerun independently and the results remain auditable.