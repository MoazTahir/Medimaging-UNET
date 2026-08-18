# Medimaging-UNET

This project implements a compact hybrid biomedical image-analysis pipeline for a synthetic nuclei microscopy dataset. The workflow follows the assignment structure:

1. Data preparation and exploratory analysis
2. Direct multimodal VLM description using a local Ollama model
3. Classical image segmentation with Otsu thresholding and region features
4. U-Net training and validation
5. End-to-end hybrid inference producing structured JSON outputs and a per-image narrative

The goal is to combine a descriptive multimodal model, classical image-analysis methods, and a small neural network into an auditable pipeline that produces structured results rather than free-text guesses.

## Project structure

- `src/run_pipeline.py` — full pipeline orchestration
- `src/pipeline_utils.py` — dataset loading, segmentation helpers, plotting, and JSON saving
- `src/llm_utils.py` — local Ollama calls for VLM and text generation
- `src/unet_model.py` — compact U-Net implementation
- `outputs/` — generated figures, model weights, and structured records
- `requirements.txt` — Python dependencies

## Setup

1. Create or activate the project environment.
2. Install dependencies:
   `pip install -r requirements.txt`
3. Start Ollama locally and ensure the required Qwen models are available:
   `ollama pull qwen2.5vl:7b`
   `ollama pull qwen2.5:3b`

The project uses the Qwen vision model for image input and the Qwen text model for the structured text-only analysis step in the pipeline.

## Dataset

The dataset is stored inside the project repository at:

- `nuclei_dataset/`

The script automatically loads the image/mask splits from `train`, `val`, and `test` folders. It also keeps a fallback to the old sibling-location path for compatibility if the dataset is moved again.

## Run the pipeline

From the project root:

`python src/run_pipeline.py`

This generates the outputs in the `outputs/` folder.

## Generated outputs

The pipeline saves the following key artifacts:

- `outputs/eda_sample_grid.png` — sample train images
- `outputs/intensity_histogram.png` — intensity distribution
- `outputs/naive_prompt.json` — repeated direct VLM description with a naive prompt
- `outputs/optimized_prompt.json` — structured prompt and VLM response
- `outputs/classical_summary.csv` and `outputs/classical_summary.json` — region feature summary and LLM interpretation
- `outputs/unet_training_curve.png` — loss and validation metric curves
- `outputs/validation_panels.png` — input, ground-truth, and prediction visualisation
- `outputs/model_weights.pth` — trained U-Net weights
- `outputs/test_hybrid_records.csv` — aggregated structured records for unseen test images

## Notes

- The VLM pipeline intentionally uses descriptive, non-diagnostic prompts and allows `uncertain` in JSON fields to reduce over-confident hallucination.
- The outputs are intended for educational use only and are not clinically approved.
- The project is structured so that each stage can be rerun independently and the results remain auditable.
