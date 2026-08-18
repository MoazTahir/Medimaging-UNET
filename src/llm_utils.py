import base64
import json

import requests

OLLAMA_URL = 'http://localhost:11434/api/generate'
VISION_MODELS = ['qwen2.5vl:7b', 'qwen2.5vl:3b']


def encode_image_to_base64(image_path):
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def call_ollama_model(prompt, model='qwen2.5:3b', image_path=None, json_format=True):
    payload = {
        'model': model,
        'prompt': prompt,
        'stream': False,
    }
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
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            try:
                return json.loads(text.replace("'", '"'))
            except Exception:
                return {'raw_response': text}
    return text


def call_multimodal_vlm(prompt, image_path, model=None):
    candidates = [model] if model else VISION_MODELS
    last_error = None
    for candidate in candidates:
        try:
            return call_ollama_model(prompt, model=candidate, image_path=image_path, json_format=True)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f'No working multimodal Ollama model was available. Last error: {last_error}')


def call_text_llm(prompt, model='qwen2.5:3b'):
    payload = {
        'model': model,
        'prompt': prompt,
        'stream': False,
        'format': 'json',
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
    if resp.status_code != 200:
        raise RuntimeError(f'Ollama text request failed with status {resp.status_code}: {resp.text}')

    data = resp.json()
    text = data.get('response', '')
    if not text:
        raise ValueError('Ollama text output was empty')
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return json.loads(text.replace("'", '"'))
        except Exception:
            return {'raw_response': text}
