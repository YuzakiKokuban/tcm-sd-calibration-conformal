"""Bidirectional encoder (~100M) with zero-truncation sliding-window chunk pooling and FP32 class head."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


def chunk_token_ids(token_ids, cls_id, sep_id, window_size=512, stride=384):
    """Split raw content token IDs into overlapping [CLS] ... [SEP] windows with zero truncation."""
    if window_size < 4 or stride < 1:
        raise ValueError("Invalid window_size or stride")
    body_cap = window_size - 2
    if stride > body_cap:
        raise ValueError("stride must not exceed window_size - 2")
    ids = list(token_ids)
    if len(ids) <= body_cap:
        return [[cls_id, *ids, sep_id]]
    windows = []
    start = 0
    n = len(ids)
    while start < n:
        end = min(start + body_cap, n)
        windows.append([cls_id, *ids[start:end], sep_id])
        if end >= n:
            break
        start += stride
    return windows


def encode_chunked_input(tokenizer, text, window_size=512, stride=384):
    """Tokenize text without truncation and split into overlapping encoder windows."""
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("Encoder tokenizer must define cls_token_id and sep_token_id")
    raw_ids = tokenizer.encode(text, add_special_tokens=False)
    windows = chunk_token_ids(
        raw_ids,
        cls_id=int(tokenizer.cls_token_id),
        sep_id=int(tokenizer.sep_token_id),
        window_size=window_size,
        stride=stride,
    )
    return {
        "windows": windows,
        "n_tokens": len(raw_ids) + 2,
        "n_windows": len(windows),
        "truncated": False,
    }


def collate_chunked_records(records, pad_id, device):
    """Flatten multi-window records into a single right-padded batch tensor plus window counts."""
    if not records:
        raise ValueError("Nonempty records are required")
    flat_windows = []
    window_counts = []
    for row in records:
        wins = row["windows"]
        if not wins or any(not w for w in wins):
            raise ValueError("Every record must contain at least one nonempty window")
        window_counts.append(len(wins))
        flat_windows.extend(wins)
    width = max(len(w) for w in flat_windows)
    ids = torch.full((len(flat_windows), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for idx, win in enumerate(flat_windows):
        length = len(win)
        ids[idx, :length] = torch.tensor(win, dtype=torch.long)
        mask[idx, :length] = 1
    return {
        "input_ids": ids.to(device),
        "attention_mask": mask.to(device),
        "window_counts": window_counts,
    }


def pool_window_hidden(hidden, attention_mask, window_counts):
    """Attention-masked mean pooling per window, then unweighted mean across windows of each record."""
    if hidden.ndim != 3 or hidden.shape[:2] != attention_mask.shape:
        raise ValueError("Aligned hidden and attention_mask tensors are required")
    if sum(window_counts) != hidden.shape[0] or any(c < 1 for c in window_counts):
        raise ValueError("window_counts must sum to batch window dimension")
    weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
    denom = weights.sum(dim=1).clamp(min=1.0)
    win_repr = (hidden * weights).sum(dim=1) / denom
    # Aggregate windows belonging to the same record
    pooled = []
    offset = 0
    for count in window_counts:
        chunk = win_repr[offset : offset + count]
        pooled.append(chunk.mean(dim=0))
        offset += count
    return torch.stack(pooled, dim=0)


class EncoderClassifier(nn.Module):
    def __init__(self, encoder, n_classes):
        super().__init__()
        self.encoder = encoder
        hidden_size = int(encoder.config.hidden_size)
        self.dropout = nn.Dropout(getattr(encoder.config, "hidden_dropout_prob", 0.1))
        self.head = nn.Linear(hidden_size, n_classes, dtype=torch.float32)

    def forward(self, input_ids, attention_mask, window_counts):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = pool_window_hidden(outputs.last_hidden_state, attention_mask, window_counts)
        return self.head(self.dropout(pooled.float()))

    @classmethod
    def fresh(cls, model_dir, n_classes, device="cuda:0"):
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        model = cls(encoder, n_classes)
        with torch.no_grad():
            model.head.weight.normal_(0.0, 0.02)
            model.head.bias.zero_()
        return model.to(device)

    def save_weights(self, folder):
        from safetensors.torch import save_file

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(folder / "encoder", safe_serialization=True)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.head.state_dict().items()},
            str(folder / "head.safetensors"),
        )

    def restore_weights(self, folder):
        from safetensors.torch import load_file
        from transformers import AutoModel

        folder = Path(folder)
        device = next(self.head.parameters()).device
        restored = AutoModel.from_pretrained(folder / "encoder", local_files_only=True, trust_remote_code=False)
        self.encoder.load_state_dict(restored.state_dict(), strict=True)
        self.encoder.to(device)
        self.head.load_state_dict(load_file(str(folder / "head.safetensors")), strict=True)
        self.head.to(device)


def seal_encoder_bundle(folder):
    folder = Path(folder)
    hashes = {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "bundle_sha256.json"
    }
    (folder / "bundle_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")


def verify_encoder_bundle(folder):
    folder = Path(folder).resolve()
    hashes = json.loads((folder / "bundle_sha256.json").read_text(encoding="utf-8"))
    for name, digest in hashes.items():
        p = (folder / name).resolve()
        if not p.is_relative_to(folder) or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Encoder bundle integrity mismatch")
    required = {
        "head.safetensors",
        "labels.json",
        "postprocessors.json",
        "inference_config.json",
        "encoder/model.safetensors",
    }
    if not required <= hashes.keys():
        raise ValueError("Incomplete encoder inference bundle")
