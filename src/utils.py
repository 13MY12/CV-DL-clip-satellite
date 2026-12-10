"""Shared helpers: configuration, seeds, timers and the common embedding format.

Written by P1. Everyone imports from here instead of re-writing paths or seeds.
"""
import json
import os
import random
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.yaml"
_CONFIG = None


# ----------------------------------------------------------------------------- configuration
def load_config(path=None):
    """Read configs/default.yaml once and keep it in memory."""
    global _CONFIG
    if path is not None:
        with open(path) as f:
            return yaml.safe_load(f)
    if _CONFIG is None:
        with open(CONFIG_PATH) as f:
            _CONFIG = yaml.safe_load(f)
    return _CONFIG


def get_path(key):
    """Absolute path of an entry of `paths` in the config (results, embeddings, metrics, figures)."""
    return ROOT / load_config()["paths"][key]


# ----------------------------------------------------------------------------- seeds and timers
def set_seed(seed=None):
    """Fix every source of randomness we use (Python, NumPy, PyTorch if installed)."""
    seed = load_config()["seed"] if seed is None else seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed


class Timer:
    """with Timer("encode images") as t: ...   ->  prints the time, and t.seconds keeps it."""

    def __init__(self, name="", verbose=True):
        self.name, self.verbose, self.seconds = name, verbose, None

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
        if self.verbose:
            print(f"[time] {self.name}: {self.seconds:.2f} s")


# ----------------------------------------------------------------------------- common embedding format
def to_numpy(x):
    """Accept a NumPy array, a PyTorch tensor or a list, return a float32 NumPy array."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def l2_normalize(x, eps=1e-12):
    x = to_numpy(x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def embedding_paths(dataset, split, method):
    folder = get_path("embeddings") / dataset / split
    return folder / f"{method}_img.npy", folder / f"{method}_txt.npy"


def check_format(img_emb, txt_emb, n_images=None):
    """Raise a clear error if the embeddings do not follow CONTRACT.md."""
    per_image = load_config()["captions_per_image"]
    if img_emb.ndim != 2 or txt_emb.ndim != 2:
        raise ValueError(f"Embeddings must be 2-D, got {img_emb.shape} and {txt_emb.shape}")
    if img_emb.shape[1] != txt_emb.shape[1]:
        raise ValueError(f"Image and text vectors must have the same size, got {img_emb.shape[1]} and {txt_emb.shape[1]}")
    if txt_emb.shape[0] != per_image * img_emb.shape[0]:
        raise ValueError(f"Expected {per_image} captions per image: {img_emb.shape[0]} images -> "
                         f"{per_image * img_emb.shape[0]} text vectors, got {txt_emb.shape[0]}")
    if n_images is not None and img_emb.shape[0] != n_images:
        raise ValueError(f"The split has {n_images} images, but there are {img_emb.shape[0]} image vectors")
    for name, x in (("image", img_emb), ("text", txt_emb)):
        if not np.isfinite(x).all():
            raise ValueError(f"The {name} embeddings contain NaN or infinite values")


def save_embeddings(img_emb, txt_emb, dataset, split, method, n_images=None, info=None):
    """Save the embeddings of one method in the common format (L2-normalized float32 .npy files).

    img_emb: (n_images, d), row i = image i of the split
    txt_emb: (5 * n_images, d), row 5*i + j = caption j of image i
    info: optional dict saved next to the vectors (model name, checkpoint, prompt...)
    """
    cfg = load_config()
    if method not in cfg["methods"]:
        warnings.warn(f"'{method}' is not in the official method list of configs/default.yaml: "
                      f"add it there so that the result tables find it")
    img_emb, txt_emb = l2_normalize(img_emb), l2_normalize(txt_emb)
    check_format(img_emb, txt_emb, n_images)
    img_path, txt_path = embedding_paths(dataset, split, method)
    img_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(img_path, img_emb)
    np.save(txt_path, txt_emb)
    meta = {"dataset": dataset, "split": split, "method": method, "n_images": int(img_emb.shape[0]),
            "dim": int(img_emb.shape[1]), "saved": datetime.now().isoformat(timespec="seconds"), **(info or {})}
    with open(img_path.parent / f"{method}_info.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {method}: {img_emb.shape[0]} images, {txt_emb.shape[0]} captions, d={img_emb.shape[1]} -> {img_path.parent}")
    return img_path, txt_path


def load_embeddings(dataset, split, method):
    img_path, txt_path = embedding_paths(dataset, split, method)
    if not img_path.exists():
        raise FileNotFoundError(f"No embeddings for method '{method}' on {dataset}/{split}: {img_path} is missing")
    img_emb, txt_emb = np.load(img_path), np.load(txt_path)
    check_format(img_emb, txt_emb)
    return img_emb, txt_emb
