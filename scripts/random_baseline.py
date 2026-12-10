"""Chance level: random vectors in the common format, evaluated like every other method.

Written by P1. It is also the smallest example of the full workflow of CONTRACT.md:
load a split -> make one vector per image and per caption -> save_embeddings -> evaluate -> save_metrics.

    python scripts/random_baseline.py                 # demo dataset (UCM), test split
    python scripts/random_baseline.py --dataset rsicd
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so that "src" can be imported

import numpy as np

from src.data import load_split
from src.evaluate import evaluate, format_metrics, save_metrics
from src.utils import load_config, save_embeddings, set_seed

if __name__ == "__main__":
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=cfg["demo_dataset"], choices=list(cfg["datasets"]))
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--dim", type=int, default=512)
    a = p.parse_args()

    seed = set_seed()
    split = load_split(a.dataset, a.split)
    rng = np.random.default_rng(seed)
    img_emb = rng.normal(size=(len(split), a.dim))
    txt_emb = rng.normal(size=(len(split.texts), a.dim))

    save_embeddings(img_emb, txt_emb, a.dataset, a.split, "random", n_images=len(split), info={"seed": seed})
    m = evaluate(img_emb, txt_emb, categories=split.categories)
    print(f"\nrandom on {a.dataset}/{a.split}\n" + format_metrics(m))
    save_metrics(m, a.dataset, a.split, "random")
