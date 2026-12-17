"""Ablation "prompt wording" (required, P2): the only thing that changes is the template around the captions.

Written by P2. Same model, same images, same split, same metrics; the captions are encoded as they are
("raw") or inside a template ("a satellite image of {}", "an aerial photo of {}", ...; see `prompts` in
configs/default.yaml). The image vectors are computed once per model and shared by every prompt.
We also report the "search by category" test with the same template ("a satellite image of an airport").

It runs on the val split by default: the prompt of the main table (encoding.default_prompt) is chosen here,
never on test (rule 1 of CONTRACT.md).

    python scripts/ablation_prompt.py --dataset ucm                                  # quick, demo dataset
    python scripts/ablation_prompt.py --dataset rsicd                                # zero-shot CLIP + RemoteCLIP
    python scripts/ablation_prompt.py --dataset rsicd --methods clip_b32_finetuned   # then on P3's model

Writes results/ablations/prompt_{dataset}_{split}.json and .md, and figures/ablation_prompt_{dataset}_{split}.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so that "src" can be imported

import numpy as np

from src.data import load_split
from src.encoders import Encoder, apply_prompt, class_query_metrics
from src.evaluate import evaluate
from src.utils import ROOT, get_path, load_config, set_seed


def default_methods():
    methods = ["clip_b32_zeroshot", "remoteclip_b32"]
    if (ROOT / load_config()["encoders"]["clip_b32_finetuned"]["checkpoint"]).exists():
        methods.append("clip_b32_finetuned")
    return methods


def markdown_table(rows, dataset, split):
    lines = [f"Prompt wording ablation on {dataset}/{split} (mR = mean of the 6 recalls, in %; "
             "class mAP = search by category, captions hidden).", "",
             "| Model | Prompt | Example | t2i R@1 | i2t R@1 | mR | class mAP |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        best = " **(best)**" if r["best_for_model"] else ""
        cls = f"{r['class_mAP']:.1f}" if r["class_mAP"] is not None else "—"
        lines.append(f"| {r['method']} | `{r['prompt']}`{best} | {r['example']} | {r['t2i_R@1']:.1f} | "
                     f"{r['i2t_R@1']:.1f} | {r['mR']:.1f} | {cls} |")
    return "\n".join(lines) + "\n"


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = list(dict.fromkeys(r["method"] for r in rows))
    prompts = list(dict.fromkeys(r["prompt"] for r in rows))
    width = 0.8 / len(prompts)
    fig, ax = plt.subplots(figsize=(1.8 + 2.2 * len(methods), 3.6))
    for j, p in enumerate(prompts):
        vals = [next((r["mR"] for r in rows if r["method"] == m and r["prompt"] == p), np.nan) for m in methods]
        x = np.arange(len(methods)) + (j - (len(prompts) - 1) / 2) * width
        bars = ax.bar(x, vals, width, label=p)
        ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks(np.arange(len(methods)), methods)
    ax.set_ylabel("mR (%)")
    ax.set_title("Prompt wording ablation")
    ax.legend(title="prompt", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default=cfg["demo_dataset"], choices=list(cfg["datasets"]))
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--methods", nargs="+", default=None, choices=list(cfg["encoders"]))
    p.add_argument("--prompts", nargs="+", default=list(cfg["prompts"]), choices=list(cfg["prompts"]))
    p.add_argument("--limit", type=int, default=None, help="first n images only (quick check, nothing saved)")
    a = p.parse_args()

    set_seed()
    split = load_split(a.dataset, a.split, limit=a.limit)
    rows = []
    for method in a.methods or default_methods():
        enc = Encoder(method)
        img_emb, _ = enc.encode_split_images(split)
        for prompt in a.prompts:
            txt_emb, _ = enc.encode_split_texts(split, prompt)
            m = evaluate(img_emb, txt_emb, categories=split.categories)
            cls = class_query_metrics(enc, img_emb, split, prompt)
            rows.append({"method": method, "prompt": prompt, "example": apply_prompt(split.texts[:1], prompt)[0],
                         **{k: m[k] for k in m if k.startswith(("t2i_", "i2t_", "scene_")) or k == "mR"},
                         "class_mAP": cls["mAP"] if cls else None,
                         "class_mean_P@k": cls["mean_P@k"] if cls else None})
            print(f"{method:<20s} {prompt:<20s} mR = {m['mR']:6.2f}" + (f"   class mAP = {cls['mAP']:6.2f}" if cls else ""))
        del enc
    for method in dict.fromkeys(r["method"] for r in rows):
        best = max((r for r in rows if r["method"] == method), key=lambda r: r["mR"])
        for r in rows:
            if r["method"] == method:
                r["best_for_model"] = r is best
        print(f"Best prompt for {method} on {a.dataset}/{a.split}: '{best['prompt']}' (mR = {best['mR']:.2f})")

    table = markdown_table(rows, a.dataset, a.split)
    print("\n" + table)
    if a.limit is not None:
        print(f"(--limit {a.limit}: nothing saved)")
        return
    out = get_path("results") / "ablations" / f"prompt_{a.dataset}_{a.split}"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".json"), "w") as f:
        json.dump({"dataset": a.dataset, "split": a.split, "n_images": len(split),
                   "templates": {p: cfg["prompts"][p] for p in a.prompts}, "rows": rows}, f, indent=2)
    out.with_suffix(".md").write_text(table, encoding="utf-8")
    fig_path = get_path("figures") / f"ablation_prompt_{a.dataset}_{a.split}.png"
    plot(rows, fig_path)
    print(f"Saved {out.with_suffix('.json').relative_to(ROOT)}, {out.with_suffix('.md').relative_to(ROOT)}, "
          f"{fig_path.relative_to(ROOT)}")
    if a.split == "val":
        print(f"-> set encoding.default_prompt in configs/default.yaml to the best prompt above "
              f"(now: '{cfg['encoding']['default_prompt']}'), then compute the test numbers.")


if __name__ == "__main__":
    main()
