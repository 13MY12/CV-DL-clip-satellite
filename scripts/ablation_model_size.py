"""Ablation "model size" (extra, P2): CLIP ViT-B/32 against ViT-L/14 (and RemoteCLIP B/32 against L/14).

Written by P2. Same weights family, same prompt, same split, same metrics: only the size of the model changes.
We compare accuracy with cost: number of parameters, time per image and per caption, peak GPU memory.

The numbers come from the metrics files written by `python -m src.encoders` (they keep the speed and memory
of the run); `--run` computes the missing ones first. Time and memory depend on the GPU: compare rows
measured on the same machine only (the GPU name is in the table).

    python scripts/ablation_model_size.py --dataset rsicd --run
    python scripts/ablation_model_size.py --dataset rsicd --run --remoteclip     # + RemoteCLIP B/32 vs L/14

Writes results/ablations/model_size_{dataset}_{split}.json and .md, and figures/ablation_model_size_{dataset}_{split}.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so that "src" can be imported

from src.utils import ROOT, get_path, load_config

PAIRS = {"clip": ["clip_b32_zeroshot", "clip_l14_zeroshot"], "remoteclip": ["remoteclip_b32", "remoteclip_l14"]}


def read_metrics(dataset, split, method):
    path = get_path("metrics") / dataset / split / f"{method}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def row(res):
    m, info = res["metrics"], res.get("info", {})
    sp = info.get("speed", {})
    cls = res.get("class_queries") or {}
    return {"method": res["method"], "model": info.get("model"), "params_M": (info.get("n_params") or 0) / 1e6,
            "dim": info.get("dim"), "prompt": info.get("prompt"), "t2i_R@1": m["t2i_R@1"], "i2t_R@1": m["i2t_R@1"],
            "mR": m["mR"], "class_mAP": cls.get("mAP"), "img_ms_per_image": sp.get("img_ms_per_image"),
            "txt_ms_per_caption": sp.get("txt_ms_per_caption"), "peak_gpu_mb": sp.get("peak_gpu_mb"),
            "device": sp.get("gpu") or info.get("device")}


def fmt(x, spec=".1f"):
    return "—" if x is None else format(x, spec)


def markdown_table(rows, dataset, split):
    lines = [f"Model size ablation on {dataset}/{split} (time includes image decoding and preprocessing).", "",
             "| Model | Params (M) | Dim | t2i R@1 | i2t R@1 | mR | class mAP | ms / image | ms / caption | peak GPU (MB) | Device |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['params_M']:.0f} | {r['dim']} | {r['t2i_R@1']:.1f} | {r['i2t_R@1']:.1f} | "
                     f"{r['mR']:.1f} | {fmt(r['class_mAP'])} | {fmt(r['img_ms_per_image'], '.2f')} | "
                     f"{fmt(r['txt_ms_per_caption'], '.2f')} | {fmt(r['peak_gpu_mb'], '.0f')} | {r['device']} |")
    return "\n".join(lines) + "\n"


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for r in rows:
        if r["img_ms_per_image"] is None:
            continue
        ax.scatter(r["img_ms_per_image"], r["mR"], s=20 + r["params_M"])
        ax.annotate(r["method"], (r["img_ms_per_image"], r["mR"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("time per image (ms, log scale)")
    ax.set_ylabel("mR (%)")
    ax.set_title("Model size: accuracy against cost (point size = parameters)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default=cfg["demo_dataset"], choices=list(cfg["datasets"]))
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--remoteclip", action="store_true", help="also compare RemoteCLIP B/32 and L/14")
    p.add_argument("--run", action="store_true", help="compute the missing metrics with src.encoders first")
    p.add_argument("--force", action="store_true", help="with --run: recompute every model (same machine for all times)")
    a = p.parse_args()

    methods = PAIRS["clip"] + (PAIRS["remoteclip"] if a.remoteclip else [])
    if a.run:
        from src.encoders import run
        for method in methods:
            if a.force or read_metrics(a.dataset, a.split, method) is None:
                run(method, a.dataset, a.split)
    rows = []
    for method in methods:
        res = read_metrics(a.dataset, a.split, method)
        if res is None:
            print(f"missing: results/metrics/{a.dataset}/{a.split}/{method}.json (use --run)")
            continue
        rows.append(row(res))
    if not rows:
        sys.exit("Nothing to compare.")
    devices = {r["device"] for r in rows}
    if len(devices) > 1:
        print(f"Warning: the rows were measured on different devices {devices}: times are not comparable (use --run --force)")

    table = markdown_table(rows, a.dataset, a.split)
    print("\n" + table)
    out = get_path("results") / "ablations" / f"model_size_{a.dataset}_{a.split}"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".json"), "w") as f:
        json.dump({"dataset": a.dataset, "split": a.split, "rows": rows}, f, indent=2)
    out.with_suffix(".md").write_text(table, encoding="utf-8")
    fig_path = get_path("figures") / f"ablation_model_size_{a.dataset}_{a.split}.png"
    plot(rows, fig_path)
    print(f"Saved {out.with_suffix('.json').relative_to(ROOT)}, {out.with_suffix('.md').relative_to(ROOT)}, "
          f"{fig_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
