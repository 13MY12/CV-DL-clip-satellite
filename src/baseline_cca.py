"""Classical baseline: hand-made image features + TF-IDF + CCA (method name: cca_baseline).

Written by P2. No deep learning anywhere, so it shows what the course's "era 4-5" methods (CLIP) bring.

    image  -> HSV color histogram (sqrt) and/or HOG  -> standardize -> PCA        -> x
    text   -> TF-IDF (words + pairs of words)        -> truncated SVD (LSA)       -> y
    CCA    -> projections A, B that make A.x and B.y of the same pair as correlated as possible
    search -> cosine similarity between A.x and B.y (each dimension weighted by its canonical correlation ** p)

Everything is fitted on the train split only. The options (which features, number of CCA components,
regularization, weighting) are chosen by a grid search on the val split, so that the baseline is fair
(rule 1 of CONTRACT.md). The grid is in configs/default.yaml (cca_baseline.grid).

    python -m src.baseline_cca --dataset ucm                          # grid on val, then val + test
    python -m src.baseline_cca --dataset rsicd
    python -m src.baseline_cca --dataset nwpu --train-dataset rsicd   # trained on RSICD, tested on NWPU

Why our own CCA and not sklearn.cross_decomposition.CCA: sklearn's CCA is iterative (NIPALS, one component
at a time) and has no regularization. On 8,734 x 512 features it is slow and unstable, and a grid search
would need dozens of fits. We solve the same problem in closed form (whitening + SVD, Hardoon et al. 2004),
which gives every component at once, plus a ridge term to tune. With reg = 0 it is the same CCA as sklearn's:
tests/test_baseline_cca.py checks that the canonical correlations match.
"""
import argparse
import hashlib
import itertools
import json

import joblib
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils import Timer, get_path, l2_normalize, load_config, save_embeddings, set_seed

METHOD = "cca_baseline"


def _cfg():
    return load_config()["cca_baseline"]


# ----------------------------------------------------------------------------- image features
def image_features(img, cfg=None):
    """One PIL image -> {"hist": HSV color histogram (sqrt, sums to 1 before sqrt), "hog": HOG descriptor}."""
    from skimage.feature import hog
    c = (cfg or _cfg())["image"]
    img = img.convert("RGB").resize((c["size"], c["size"]), Image.BILINEAR)
    hsv = np.asarray(img.convert("HSV")).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=c["hsv_bins"], range=[(0, 256)] * 3)
    hist = np.sqrt(hist.ravel() / hist.sum())                     # Hellinger: histograms compare better after sqrt
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    h = c["hog"]
    hog_vec = hog(gray, orientations=h["orientations"], pixels_per_cell=(h["pixels_per_cell"],) * 2,
                  cells_per_block=(h["cells_per_block"],) * 2, block_norm="L2-Hys", feature_vector=True)
    return {"hist": hist.astype(np.float32), "hog": hog_vec.astype(np.float32)}


def split_image_features(split, cfg=None, cache=True):
    """Features of every image of a split, in the contract order. Cached in results/embeddings/_cache (not in git)."""
    cfg = cfg or _cfg()
    key = hashlib.md5(json.dumps(cfg["image"], sort_keys=True).encode()).hexdigest()[:8]
    path = get_path("embeddings") / "_cache" / f"cca_features_{split.dataset}_{split.split}_{len(split)}_{key}.npz"
    if cache and path.exists():
        f = np.load(path)
        return {"hist": f["hist"], "hog": f["hog"]}
    feats = {"hist": [], "hog": []}
    with Timer(f"image features {split.dataset}/{split.split} ({len(split)} images)"):
        for _, batch in split.iter_images(256):
            for img in batch:
                f = image_features(img, cfg)
                feats["hist"].append(f["hist"])
                feats["hog"].append(f["hog"])
    feats = {k: np.stack(v) for k, v in feats.items()}
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **feats)
    return feats


# ----------------------------------------------------------------------------- the two views
class ImageView:
    """Chosen feature blocks -> standardized, each block with the same total weight -> PCA (fitted on train)."""

    def __init__(self, features="hist+hog", pca_dim=512, seed=42):
        self.blocks = features.split("+")
        self.pca_dim, self.seed = pca_dim, seed

    def _stack(self, feats, fit=False):
        parts = []
        for b in self.blocks:
            x = feats[b].astype(np.float64)
            if fit:
                setattr(self, f"_{b}_mean", x.mean(0))
                setattr(self, f"_{b}_std", x.std(0) + 1e-6)
            x = (x - getattr(self, f"_{b}_mean")) / getattr(self, f"_{b}_std")
            parts.append(x / np.sqrt(x.shape[1]))                 # same weight for the histogram and HOG blocks
        return np.hstack(parts)

    def fit(self, feats):
        x = self._stack(feats, fit=True)
        self.pca = PCA(n_components=min(self.pca_dim, *x.shape), random_state=self.seed).fit(x)
        return self

    def transform(self, feats):
        return self.pca.transform(self._stack(feats)).astype(np.float32)


class TextView:
    """TF-IDF of words and pairs of words -> truncated SVD (latent semantic analysis), fitted on train."""

    def __init__(self, ngram_max=2, min_df=2, svd_dim=512, seed=42):
        self.tfidf = TfidfVectorizer(ngram_range=(1, ngram_max), min_df=min_df, sublinear_tf=True)
        self.svd_dim, self.seed = svd_dim, seed

    def fit(self, texts):
        x = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(self.svd_dim, x.shape[1] - 1), random_state=self.seed).fit(x)
        return self

    def transform(self, texts):
        return self.svd.transform(self.tfidf.transform(texts)).astype(np.float32)


# ----------------------------------------------------------------------------- CCA (closed form, regularized)
def _inv_sqrt(c):
    w, v = np.linalg.eigh(c)
    return (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T


def fit_cca(x, y_mean, y_all, reg=0.01):
    """Regularized CCA between images and captions, with every image paired with each of its 5 captions.

    x: (n, dx) image features; y_all: (5n, dy) caption features (row 5i+j = caption j of image i);
    y_mean: (n, dy) mean of the 5 caption features of each image.
    Pairing an image with its 5 captions gives Cxx from the images, Cyy from all captions and
    Cxy = x^T y_mean / n, so the 5 copies of each image are never built.
    reg: ridge added to Cxx and Cyy, relative to their mean variance (scale-free).
    Returns the means, the projections A (dx, k) and B (dy, k) and the canonical correlations (k,), sorted.
    """
    x = x.astype(np.float64)
    y_all = y_all.astype(np.float64)
    mx, my = x.mean(0), y_all.mean(0)
    xc, yc = x - mx, y_all - my
    n = len(x)
    cxx = xc.T @ xc / n
    cyy = yc.T @ yc / len(y_all)
    cxy = xc.T @ (y_mean.astype(np.float64) - my) / n
    cxx += reg * np.trace(cxx) / len(cxx) * np.eye(len(cxx))
    cyy += reg * np.trace(cyy) / len(cyy) * np.eye(len(cyy))
    wx, wy = _inv_sqrt(cxx), _inv_sqrt(cyy)
    u, s, vt = np.linalg.svd(wx @ cxy @ wy, full_matrices=False)
    return {"mx": mx, "my": my, "A": wx @ u, "B": wy @ vt.T, "corr": s}


def cca_project(z, mean, w, corr, k, power):
    """Project centered features on the first k canonical directions, weighted by corr ** power."""
    return ((z - mean) @ w[:, :k]) * (corr[:k] ** power)


# ----------------------------------------------------------------------------- the full baseline
class CCABaseline:
    """The fitted baseline: encode_images(PIL list) and encode_texts(str list), like the CLIP encoders."""

    def __init__(self, features="hist+hog", n_components=128, reg=0.01, corr_power=1, cfg=None, seed=None):
        cfg = cfg or _cfg()
        seed = load_config()["seed"] if seed is None else seed
        self.params = {"features": features, "n_components": int(n_components), "reg": float(reg),
                       "corr_power": float(corr_power)}
        self.cfg = cfg
        self.image_view = ImageView(features, cfg["image"]["pca_dim"], seed)
        self.text_view = TextView(cfg["text"]["ngram_max"], cfg["text"]["min_df"], cfg["text"]["svd_dim"], seed)

    def fit(self, img_feats, captions, text_view=None):
        """img_feats: split_image_features() of the train split; captions: the train captions (5 per image)."""
        per_image = load_config()["captions_per_image"]
        self.image_view.fit(img_feats)
        if text_view is not None:                                 # already fitted (grid search): reuse it
            self.text_view = text_view
        else:
            self.text_view.fit(captions)
        x = self.image_view.transform(img_feats)
        y = self.text_view.transform(captions)
        y_mean = y.reshape(len(x), per_image, -1).mean(1)
        self.cca = fit_cca(x, y_mean, y, self.params["reg"])
        return self

    def transform_image_features(self, img_feats):
        c, p = self.cca, self.params
        return l2_normalize(cca_project(self.image_view.transform(img_feats), c["mx"], c["A"], c["corr"],
                                        p["n_components"], p["corr_power"]))

    def encode_texts(self, texts):
        c, p = self.cca, self.params
        return l2_normalize(cca_project(self.text_view.transform(list(texts)), c["my"], c["B"], c["corr"],
                                        p["n_components"], p["corr_power"]))

    def encode_images(self, images):
        feats = [image_features(im, self.cfg) for im in images]
        return self.transform_image_features({k: np.stack([f[k] for f in feats]) for k in ("hist", "hog")})

    def encode_split(self, split, img_feats=None):
        """Common format: (n, k) image vectors and (5n, k) caption vectors, in the contract order."""
        img_feats = img_feats if img_feats is not None else split_image_features(split, self.cfg)
        return self.transform_image_features(img_feats), self.encode_texts(split.texts)

    def save(self, train_dataset):
        path = get_path("embeddings") / "_models" / f"{METHOD}_{train_dataset}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path


def load_cca_baseline(train_dataset="rsicd"):
    """The baseline fitted by `python -m src.baseline_cca --train-dataset ...` (for the demo / failure analysis)."""
    return joblib.load(get_path("embeddings") / "_models" / f"{METHOD}_{train_dataset}.joblib")


# ----------------------------------------------------------------------------- grid search on val
def grid_search(train_split, train_feats, val_split, val_feats, grid=None, cfg=None):
    """Try every option of the grid, fitted on train and scored by mR on val. Returns (best params, all rows)."""
    from src.evaluate import evaluate
    cfg = cfg or _cfg()
    grid = grid or cfg["grid"]
    text_view = TextView(cfg["text"]["ngram_max"], cfg["text"]["min_df"], cfg["text"]["svd_dim"],
                         load_config()["seed"]).fit(train_split.texts)
    rows = []
    for features, reg in itertools.product(grid["features"], grid["reg"]):
        # one fit per (features, reg): the number of components and the weighting only change the projection
        model = CCABaseline(features, max(grid["n_components"]), reg, 0, cfg).fit(train_feats, train_split.texts, text_view)
        for k, power in itertools.product(grid["n_components"], grid["corr_power"]):
            model.params.update(n_components=int(k), corr_power=float(power))
            img_emb, txt_emb = model.encode_split(val_split, val_feats)
            m = evaluate(img_emb, txt_emb, categories=val_split.categories)
            rows.append({**model.params, "val_mR": m["mR"], "val_t2i_R@1": m["t2i_R@1"], "val_i2t_R@1": m["i2t_R@1"]})
        best = max(rows[-len(grid["n_components"]) * len(grid["corr_power"]):], key=lambda r: r["val_mR"])
        print(f"  {features:<9s} reg={reg:<6g} -> best val mR = {best['val_mR']:.2f} "
              f"(k={best['n_components']}, power={best['corr_power']:g})")
    best = max(rows, key=lambda r: r["val_mR"])
    params = {k: best[k] for k in ("features", "n_components", "reg", "corr_power")}
    return params, rows


# ----------------------------------------------------------------------------- command line
def main():
    from src.data import load_split
    from src.evaluate import evaluate, format_metrics, save_metrics

    cfg = load_config()
    p = argparse.ArgumentParser(description="Classical baseline: color histogram + HOG + TF-IDF + CCA")
    p.add_argument("--dataset", default=cfg["demo_dataset"], choices=list(cfg["datasets"]),
                   help="dataset whose splits are encoded and evaluated")
    p.add_argument("--train-dataset", default=None, choices=list(cfg["datasets"]),
                   help="dataset used to fit and tune the baseline (default: the same as --dataset)")
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    p.add_argument("--no-grid", action="store_true", help="skip the grid search, use the middle of the grid")
    p.add_argument("--limit", type=int, default=None, help="first n images of each split, for a quick check (nothing saved)")
    a = p.parse_args()
    train_ds = a.train_dataset or a.dataset

    seed = set_seed()
    train = load_split(train_ds, "train", limit=a.limit)
    val = load_split(train_ds, "val", limit=a.limit)
    cache = a.limit is None
    train_feats = split_image_features(train, cache=cache)
    val_feats = split_image_features(val, cache=cache)

    grid = cfg["cca_baseline"]["grid"]
    if a.no_grid:
        params = {k: values[len(values) // 2] for k, values in grid.items()}
        rows = []
    else:
        print(f"Grid search on {train_ds}/val (fitted on {train_ds}/train):")
        with Timer("grid search"):
            params, rows = grid_search(train, train_feats, val, val_feats)
    print(f"Chosen on {train_ds}/val: {params}")

    with Timer("fit on train"):
        model = CCABaseline(**params).fit(train_feats, train.texts)
    if a.limit is None:
        model.save(train_ds)
        if rows:
            out = get_path("results") / "ablations" / f"cca_grid_{train_ds}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                json.dump({"train_dataset": train_ds, "selected_on": f"{train_ds}/val", "best": params,
                           "rows": rows}, f, indent=2)
            print(f"Saved {out.relative_to(get_path('results').parent)}")

    info = {"train_dataset": train_ds, "params": params, "seed": seed,
            "dim": params["n_components"], "image_features": cfg["cca_baseline"]["image"],
            "text_features": cfg["cca_baseline"]["text"]}
    for s in a.splits:
        split = val if (s == "val" and a.dataset == train_ds) else load_split(a.dataset, s, limit=a.limit)
        feats = val_feats if split is val else split_image_features(split, cache=cache)
        with Timer(f"encode {a.dataset}/{s}"):
            img_emb, txt_emb = model.encode_split(split, feats)
        m = evaluate(img_emb, txt_emb, categories=split.categories)
        print(f"\n{METHOD} on {a.dataset}/{s} (trained on {train_ds}/train)\n" + format_metrics(m))
        if a.limit is None:
            save_embeddings(img_emb, txt_emb, a.dataset, s, METHOD, n_images=len(split), info=info)
            save_metrics(m, a.dataset, s, METHOD, extra={"info": info})


if __name__ == "__main__":
    main()
