"""
Local Ollama wrappers for the multimodal (VLM) and text-only LLM stages.

Model choice note: the assignment brief asks for llama3.2-vision, but per the
module's published third-submission-attempt guidance ("if you have difficulty
installing Llama3.2-Vision ... use an alternative comparable model"), this
project uses Qwen2.5-VL as the multimodal model and Qwen2.5:3b as the
text-only model, both served locally through Ollama. This is recorded here
and in the README so the substitution is explicit and auditable.
"""

import base64
import json

import requests

OLLAMA_URL = 'http://localhost:11434/api/generate'
VISION_MODELS = ['qwen2.5vl:7b', 'qwen2.5vl:3b']
TEXT_MODEL = 'qwen2.5:3b'


def encode_image_to_base64(image_path):
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def _parse_json_response(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return json.loads(text.replace("'", '"'))
        except Exception:
            return {'raw_response': text}


def call_ollama_model(prompt, model=TEXT_MODEL, image_path=None, json_format=True, options=None):
    """Low-level call to the Ollama /api/generate endpoint.

    `options` is passed straight through to Ollama (e.g. {'temperature': 0.9,
    'seed': 7}) and is what lets us deliberately show run-to-run variability
    for the naive prompt, while keeping the structured prompts low-temperature
    and reproducible.
    """
    payload = {
        'model': model,
        'prompt': prompt,
        'stream': False,
    }
    if options:
        payload['options'] = options
    if json_format:
        payload['format'] = 'json'
    if image_path is not None:
        payload['images'] = [encode_image_to_base64(image_path)]

    resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
    if resp.status_code != 200:
        raise RuntimeError(f'Ollama request failed with status {resp.status_code}: {resp.text}')

    data = resp.json()
    text = data.get('response', '')
    if not text:
        raise ValueError('Ollama returned empty response')

    if json_format:
        return _parse_json_response(text)
    return text


def call_multimodal_vlm(prompt, image_path, model=None, json_format=True, options=None):
    """Call the local vision-language model with an image + text prompt.

    Falls back across VISION_MODELS in case only one of the pulled Qwen
    vision checkpoints is available on the machine running the pipeline.
    """
    candidates = [model] if model else VISION_MODELS
    last_error = None
    for candidate in candidates:
        try:
            return call_ollama_model(
                prompt, model=candidate, image_path=image_path,
                json_format=json_format, options=options,
            )
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f'No working multimodal Ollama model was available. Last error: {last_error}')


def call_text_llm(prompt, model=TEXT_MODEL, json_format=True, options=None):
    """Call the text-only model (used for numbers-only interpretation and
    for the per-image hybrid narrative/JSON record). Never receives an image."""
    return call_ollama_model(prompt, model=model, image_path=None, json_format=json_format, options=options)


def validate_and_fill_json(record, required_keys, default='uncertain'):
    """Ensure a structured LLM response actually contains every key the
    assignment rubric requires. Local Ollama models occasionally drop a key
    (especially under low temperature / small model sizes); rather than
    silently submitting an incomplete record, we detect the gap and fill it
    with the pipeline's explicit 'uncertain' convention, and flag that this
    happened so it's auditable in the saved JSON.

    Returns (record, was_repaired: bool).
    """
    if not isinstance(record, dict):
        record = {'raw_response': record}
    repaired = False
    for key in required_keys:
        if key not in record or record[key] in (None, ''):
            record[key] = default
            repaired = True
    record = {key: record[key] for key in required_keys}
    return record, repaired


def call_text_llm_with_validation(prompt, required_keys, model=TEXT_MODEL, options=None, max_attempts=2):
    """Call the text LLM and guarantee the required keys are present,
    retrying once with a stricter reminder prompt before falling back to
    filling missing keys with 'uncertain'."""
    last_record = None
    for attempt in range(max_attempts):
        active_prompt = prompt
        if attempt > 0:
            active_prompt += (
                f"\n\nYour previous JSON response was missing required keys. "
                f"You MUST return a single JSON object with exactly these keys: {required_keys}."
            )
        record = call_text_llm(active_prompt, model=model, json_format=True, options=options)
        record, repaired = validate_and_fill_json(dict(record) if isinstance(record, dict) else record, required_keys)
        last_record = record
        if not repaired:
            return record, False
    return last_record, True