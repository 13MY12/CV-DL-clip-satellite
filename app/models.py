"""The "sensors" of SkySearch: the image-text models the app can use, all through open_clip.

Add a model = add one entry to SENSORS. P3's fine-tuned model appears in the app as soon as its weights
are saved at checkpoints/clip_b32_finetuned.pt, with:  torch.save(model.state_dict(), "checkpoints/clip_b32_finetuned.pt")
"""
import hashlib
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FAKE = os.environ.get("SKYSEARCH_FAKE_MODEL") == "1"          # tests only: no torch needed

SENSORS = {
    "CLIP ViT-B/32 · zero-shot": {"arch": "ViT-B-32-quickgelu", "pretrained": "openai"},
    "RemoteCLIP ViT-B/32 · remote sensing": {"arch": "ViT-B-32", "hf_repo": "chendelong/RemoteCLIP",
                                             "hf_file": "RemoteCLIP-ViT-B-32.pt"},
    "CLIP ViT-B/32 · fine-tuned (ours)": {"arch": "ViT-B-32-quickgelu",
                                         "checkpoint": "checkpoints/clip_b32_finetuned.pt"},
}


def available_sensors():
    """The models that can be used now (the fine-tuned one only once its weights exist)."""
    out = []
    for name, cfg in SENSORS.items():
        if "checkpoint" in cfg and not (ROOT / cfg["checkpoint"]).exists():
            continue
        out.append(name)
    return out


class Sensor:
    """One loaded model: encode_images(list of JPEG bytes) and encode_text(list of str), both L2-normalized."""

    def __init__(self, name):
        self.name = name
        if FAKE:
            self.device = "cpu"
            return
        import open_clip
        import torch
        cfg = SENSORS[name]
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if "pretrained" in cfg:
            model, _, preprocess = open_clip.create_model_and_transforms(cfg["arch"], pretrained=cfg["pretrained"])
        else:
            model, _, preprocess = open_clip.create_model_and_transforms(cfg["arch"])
            if "hf_repo" in cfg:
                from huggingface_hub import hf_hub_download
                path = hf_hub_download(cfg["hf_repo"], cfg["hf_file"])
            else:
                path = ROOT / cfg["checkpoint"]
            state = torch.load(path, map_location="cpu")
            state = state.get("state_dict", state) if isinstance(state, dict) else state
            state = {k.removeprefix("module."): v for k, v in state.items()}
            model.load_state_dict(state)
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(cfg["arch"])

    def _fake(self, keys):
        vecs = [np.random.default_rng(int(hashlib.md5(k).hexdigest()[:8], 16)).normal(size=512) for k in keys]
        vecs = np.asarray(vecs, dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def encode_images(self, jpegs, batch_size=32, progress=None):
        if FAKE:
            if progress:
                progress(len(jpegs), len(jpegs))
            return self._fake(jpegs)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(jpegs), batch_size):
                imgs = [self.preprocess(Image.open(io.BytesIO(b)).convert("RGB")) for b in jpegs[i:i + batch_size]]
                emb = self.model.encode_image(self.torch.stack(imgs).to(self.device)).float()
                out.append(self.torch.nn.functional.normalize(emb, dim=-1).cpu().numpy())
                if progress:
                    progress(min(i + batch_size, len(jpegs)), len(jpegs))
        return np.concatenate(out)

    def encode_text(self, texts):
        if FAKE:
            return self._fake([t.encode() for t in texts])
        with self.torch.no_grad():
            emb = self.model.encode_text(self.tokenizer(texts).to(self.device)).float()
            return self.torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()
