"""Load the frozen encoder and the trained emotion head for CPU inference."""

import json
from threading import Lock


def load_model(bundle_dir):
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    config = json.loads((bundle_dir / 'model_config.json').read_text(encoding='utf-8'))
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    head = nn.Sequential(
        nn.Linear(768, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, len(config['labels'])),
    )
    weights = torch.load(bundle_dir / 'emotion_head.pt', map_location='cpu', weights_only=True)
    head.load_state_dict(weights)
    head.eval()

    revision = config['encoder_revision']
    tokenizer = AutoTokenizer.from_pretrained(config['encoder'], revision=revision)
    encoder = AutoModel.from_pretrained(
        config['encoder'], revision=revision, use_safetensors=True,
    ).cpu().eval()
    return config, tokenizer, encoder, head, Lock()


def predict_emotions(model, texts, on_progress):
    import torch

    config, tokenizer, encoder, head, lock = model
    predictions = []
    batch_size = 16
    with lock, torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(
                texts[start:start + batch_size], padding=True, truncation=True,
                max_length=config['max_tokens'], return_tensors='pt',
            )
            hidden = encoder(**tokens).last_hidden_state.float()
            mask = tokens['attention_mask'].unsqueeze(-1)
            vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            ids = head(vectors).argmax(dim=1).tolist()
            predictions.extend(config['labels'][index] for index in ids)
            on_progress(len(predictions), len(texts))
    return predictions
