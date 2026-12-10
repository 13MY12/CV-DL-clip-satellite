"""Evaluation of every method, the same way for everyone (see CONTRACT.md).

Written by P1.

From Python:
    from src.evaluate import evaluate
    metrics = evaluate(img_emb, txt_emb, categories=split.categories)

From the terminal (reads the saved embeddings, writes results/metrics/{dataset}/{split}/{method}.json):
    python -m src.evaluate --dataset rsicd --split test --method clip_b32_zeroshot
    python -m src.evaluate --selftest

Metrics
    text -> image  R@1, R@5, R@10   % of captions whose correct image is in the top K
    image -> text  R@1, R@5, R@10   % of images with at least one of their 5 captions in the top K
    mR                              mean of the 6 recalls (the usual summary in remote sensing papers)
    MRR                             mean of 1 / rank of the correct answer (both directions)
    MedR                            median rank of the correct answer (both directions, 1 = perfect)
    scene P@5                       text -> image: % of the top 5 images of the same scene category
                                    as the correct image (images of unknown category are left out)
Ties are counted in favor of the correct answer (rank = 1 + number of strictly better candidates).
"""
import argparse
import json
from datetime import datetime

import numpy as np

from src.utils import get_path, l2_normalize, load_config, check_format, load_embeddings

UNKNOWN = "unknown"


# ----------------------------------------------------------------------------- ranks
def ranks_text_to_image(img_emb, txt_emb, per_image=5, chunk=4096):
    """Rank (1 = best) of the correct image for every caption."""
    gt = np.arange(len(txt_emb)) // per_image
    ranks = np.empty(len(txt_emb), dtype=np.int64)
    for s in range(0, len(txt_emb), chunk):
        sim = txt_emb[s:s + chunk] @ img_emb.T                       # (chunk, n_images)
        correct = sim[np.arange(len(sim)), gt[s:s + chunk]]
        ranks[s:s + chunk] = (sim > correct[:, None]).sum(axis=1) + 1
    return ranks


def ranks_image_to_text(img_emb, txt_emb, per_image=5, chunk=2048):
    """Rank (1 = best) of the best of the 5 correct captions for every image."""
    ranks = np.empty(len(img_emb), dtype=np.int64)
    for s in range(0, len(img_emb), chunk):
        sim = img_emb[s:s + chunk] @ txt_emb.T                       # (chunk, n_captions)
        rows = np.arange(len(sim))[:, None]
        cols = (np.arange(s, s + len(sim))[:, None] * per_image) + np.arange(per_image)
        best_correct = sim[rows, cols].max(axis=1)
        ranks[s:s + chunk] = (sim > best_correct[:, None]).sum(axis=1) + 1
    return ranks


def recall_at_k(ranks, k):
    return float(100.0 * np.mean(ranks <= k))


# ----------------------------------------------------------------------------- scene categories
def scene_precision_at_k(img_emb, txt_emb, categories, k=5, per_image=5, chunk=4096):
    """Text -> image: share of the top k images that have the same category as the correct image."""
    cats = np.asarray(categories)
    known = cats != UNKNOWN
    if known.sum() == 0:
        return None
    gt = np.arange(len(txt_emb)) // per_image
    queries = np.where(known[gt])[0]                                 # captions of images with a known category
    cand = np.where(known)[0]                                        # candidate images with a known category
    k = min(k, len(cand))
    precisions = []
    for s in range(0, len(queries), chunk):
        q = queries[s:s + chunk]
        sim = txt_emb[q] @ img_emb[cand].T
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        precisions.append((cats[cand][top] == cats[gt[q]][:, None]).mean(axis=1))
    return float(100.0 * np.concatenate(precisions).mean())


def evaluate_class_queries(img_emb, class_emb, class_names, categories, k=10):
    """The "search by category, captions hidden" test.

    class_emb: one text vector per class, e.g. the encoding of "a satellite image of an airport".
    Returns the precision@k and the average precision (AP) of every class, and their means.
    Images of unknown category are left out.
    """
    img_emb, class_emb = l2_normalize(img_emb), l2_normalize(class_emb)
    cats = np.asarray(categories)
    keep = cats != UNKNOWN
    img_emb, cats = img_emb[keep], cats[keep]
    sim = class_emb @ img_emb.T                                      # (n_classes, n_images)
    per_class = {}
    for c, name in enumerate(class_names):
        order = np.argsort(-sim[c])
        hits = cats[order] == name
        n_pos = hits.sum()
        if n_pos == 0:
            continue
        precision_curve = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        per_class[name] = {"P@k": float(100.0 * hits[:k].mean()),
                           "AP": float(100.0 * precision_curve[hits].mean()),
                           "n_images": int(n_pos)}
    return {"k": k,
            "mean_P@k": float(np.mean([v["P@k"] for v in per_class.values()])),
            "mAP": float(np.mean([v["AP"] for v in per_class.values()])),
            "per_class": dict(sorted(per_class.items(), key=lambda kv: -kv[1]["AP"]))}


# ----------------------------------------------------------------------------- main function
def evaluate(img_emb, txt_emb, categories=None, ks=None, category_k=None):
    """All the metrics of the project for one method on one split. Returns a dict (values in %, except ranks)."""
    cfg = load_config()
    per_image = cfg["captions_per_image"]
    ks = ks or cfg["evaluation"]["recall_ks"]
    category_k = category_k or cfg["evaluation"]["category_k"]
    img_emb, txt_emb = l2_normalize(img_emb), l2_normalize(txt_emb)
    check_format(img_emb, txt_emb, len(categories) if categories is not None else None)

    r_t2i = ranks_text_to_image(img_emb, txt_emb, per_image)
    r_i2t = ranks_image_to_text(img_emb, txt_emb, per_image)
    m = {"n_images": int(len(img_emb)), "n_captions": int(len(txt_emb)),
         "chance_R@1_t2i": float(100.0 / len(img_emb))}
    for k in ks:
        m[f"t2i_R@{k}"] = recall_at_k(r_t2i, k)
    for k in ks:
        m[f"i2t_R@{k}"] = recall_at_k(r_i2t, k)
    m["mR"] = float(np.mean([m[f"t2i_R@{k}"] for k in ks] + [m[f"i2t_R@{k}"] for k in ks]))
    m["t2i_MRR"] = float(100.0 * np.mean(1.0 / r_t2i))
    m["i2t_MRR"] = float(100.0 * np.mean(1.0 / r_i2t))
    m["t2i_MedR"] = float(np.median(r_t2i))
    m["i2t_MedR"] = float(np.median(r_i2t))
    if categories is not None:
        m[f"scene_P@{category_k}"] = scene_precision_at_k(img_emb, txt_emb, categories, category_k, per_image)
    return m


def format_metrics(m):
    keys = [k for k in m if k.startswith(("t2i_R", "i2t_R"))] + ["mR", "t2i_MRR", "i2t_MRR", "t2i_MedR", "i2t_MedR"]
    keys += [k for k in m if k.startswith("scene_")]
    lines = [f"{m['n_images']} images, {m['n_captions']} captions (chance R@1 = {m['chance_R@1_t2i']:.2f} %)"]
    lines += [f"  {k:<10s} {m[k]:7.2f}" for k in keys if m.get(k) is not None]
    return "\n".join(lines)


def save_metrics(metrics, dataset, split, method, extra=None):
    """Write results/metrics/{dataset}/{split}/{method}.json (read later by scripts/make_tables.py)."""
    path = get_path("metrics") / dataset / split / f"{method}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"dataset": dataset, "split": split, "method": method,
           "date": datetime.now().isoformat(timespec="seconds"), "metrics": metrics, **(extra or {})}
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {path.relative_to(get_path('results').parent)}")
    return path


# ----------------------------------------------------------------------------- self-test
def selftest(verbose=True):
    """Checks that the metrics behave as expected on cases where we know the answer."""
    rng = np.random.default_rng(0)
    n, d = 200, 64

    # 1. perfect embeddings: every caption is exactly its image -> 100 % everywhere, ranks of 1
    img = rng.normal(size=(n, d))
    txt = np.repeat(img, 5, axis=0)
    m = evaluate(img, txt)
    assert m["t2i_R@1"] == 100 and m["i2t_R@1"] == 100 and m["mR"] == 100, m
    assert m["t2i_MedR"] == 1 and m["t2i_MRR"] == 100, m

    # 2. random embeddings -> around chance level (R@10 close to 10 / n)
    m = evaluate(rng.normal(size=(n, d)), rng.normal(size=(5 * n, d)))
    assert m["t2i_R@10"] < 15 and m["t2i_MedR"] > n / 4, m

    # 3. a tiny case computed by hand: 2 images, caption 0 points to image 1 (wrong), the others are right
    img = np.array([[1.0, 0.0], [0.0, 1.0]])
    txt = np.array([[0.0, 1.0]] + [[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 5)
    r = ranks_text_to_image(l2_normalize(img), l2_normalize(txt))
    assert r.tolist() == [2, 1, 1, 1, 1, 1, 1, 1, 1, 1], r
    assert ranks_image_to_text(l2_normalize(img), l2_normalize(txt)).tolist() == [1, 1]

    # 4. scene precision: two well separated categories -> 100 %
    img = np.vstack([rng.normal(loc=5, size=(10, d)), rng.normal(loc=-5, size=(10, d))])
    txt = np.repeat(img, 5, axis=0) + rng.normal(scale=0.1, size=(100, d))
    cats = ["a"] * 10 + ["b"] * 10
    assert evaluate(img, txt, categories=cats)["scene_P@5"] == 100

    # 5. class queries: the query of class "a" points to the images of class "a"
    q = evaluate_class_queries(img, np.vstack([img[:10].mean(0), img[10:].mean(0)]), ["a", "b"], cats, k=5)
    assert q["mean_P@k"] == 100 and q["mAP"] == 100, q
    if verbose:
        print("selftest OK: perfect = 100 %, random = chance level, hand-made case, scene precision, class queries")
    return True


# ----------------------------------------------------------------------------- command line
def main():
    p = argparse.ArgumentParser(description="Evaluate saved embeddings (common format of CONTRACT.md)")
    p.add_argument("--dataset", choices=list(load_config()["datasets"]))
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--method", help="name of the method, as in configs/default.yaml")
    p.add_argument("--no-categories", action="store_true", help="skip the scene-type metric (no dataset download)")
    p.add_argument("--selftest", action="store_true", help="check the metrics on known cases")
    a = p.parse_args()
    if a.selftest:
        selftest()
        return
    if not (a.dataset and a.method):
        p.error("--dataset and --method are required (or use --selftest)")
    img_emb, txt_emb = load_embeddings(a.dataset, a.split, a.method)
    categories = None
    if not a.no_categories:
        from src.data import load_split
        categories = load_split(a.dataset, a.split).categories
    m = evaluate(img_emb, txt_emb, categories=categories)
    print(f"\n{a.method} on {a.dataset}/{a.split}\n" + format_metrics(m))
    save_metrics(m, a.dataset, a.split, a.method)


if __name__ == "__main__":
    main()
