"""CLIP without training and RemoteCLIP behind one encode() function (see CONTRACT.md).

Written by P2. Every model of `configs/default.yaml: encoders` is loaded with open_clip, so CLIP ViT-B/32,
CLIP ViT-L/14, RemoteCLIP and P3's fine-tuned CLIP all go through exactly the same code: only the weights change.

From Python:
    from src.encoders import Encoder, encode
    enc = Encoder("clip_b32_zeroshot")                   # loads the model once (GPU if available)
    img_emb, txt_emb, info = encode(enc, split)          # common format, + speed and memory in info
    enc.encode_texts(["a satellite image of a harbor"])  # any sentence, L2-normalized (n, d)

From the terminal (saves the embeddings and results/metrics/{dataset}/{split}/{method}.json):
    python -m src.encoders --method clip_b32_zeroshot --dataset ucm --split test
    python -m src.encoders --method remoteclip_b32 --dataset rsicd --split test
    python -m src.encoders --method clip_l14_zeroshot --dataset rsicd --split test --limit 50   # quick check, nothing saved

Prompts: the captions can be wrapped in a template ("a satellite image of {}"), see `prompts` in the config.
The main table uses `encoding.default_prompt`, chosen on the val split by scripts/ablation_prompt.py.
"""
# Loading of the RemoteCLIP weights adapted from https://github.com/ChenDelong1999/RemoteCLIP (README, "Load RemoteCLIP")
import argparse
import time

import numpy as np

from src.utils import ROOT, l2_normalize, load_config, save_embeddings, set_seed

UNKNOWN = "unknown"


# ----------------------------------------------------------------------------- prompts
def prompt_template(prompt=None):
    """Template of a prompt name of the config ("satellite" -> "a satellite image of {}"), or a template itself."""
    cfg = load_config()
    prompt = prompt or cfg["encoding"]["default_prompt"]
    template = cfg["prompts"].get(prompt, prompt)
    if template.count("{}") != 1:
        raise ValueError(f"Unknown prompt '{prompt}': use a name of {list(cfg['prompts'])} or a template with one '{{}}'")
    return template


def apply_prompt(texts, prompt=None):
    """Wrap every caption in the prompt template.

    The first letter of the caption is lowered when it continues a sentence ("a satellite image of many
    buildings..."), and kept when the template ends a sentence before it ("a satellite image. Many buildings...").
    """
    template = prompt_template(prompt)
    if template == "{}":
        return list(texts)
    prefix = template.split("{}")[0].rstrip()
    lower = bool(prefix) and not prefix.endswith((".", "!", "?", ":"))
    out = []
    for t in texts:
        t = t.strip()
        if lower and t[:1].isupper() and not t[1:2].isupper():      # keep acronyms ("USA") as they are
            t = t[0].lower() + t[1:]
        out.append(template.format(t))
    return out


def _with_article(words):
    """'airport' -> 'an airport', 'storage tanks' -> 'storage tanks' (plural: no article)."""
    last = words.split()[-1]
    if last.endswith("s") and not last.endswith(("ss", "us", "is")):
        return words
    return ("an " if words[0] in "aeiou" else "a ") + words


def class_prompts(classes, prompt=None):
    """One sentence per scene category, for the "search by category, captions hidden" test."""
    from src.data import readable_category
    template = prompt_template(prompt or load_config()["encoding"]["class_prompt"])
    names = [readable_category(c) for c in classes]
    if template == "{}":
        return names
    return apply_prompt([_with_article(n) for n in names], template)


def dataset_classes(split):
    """The scene categories present in a split (images of unknown category left out)."""
    return sorted(set(split.categories) - {UNKNOWN})


# ----------------------------------------------------------------------------- the encoder
def _device(device=None):
    import torch
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_state_dict(path):
    import torch
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:            # checkpoints saved with extra fields
        state = state["state_dict"]
    return {k.removeprefix("module."): v for k, v in state.items()}  # saved from DataParallel


class Encoder:
    """One model of `configs/default.yaml: encoders`, ready to encode images and texts (L2-normalized NumPy)."""

    def __init__(self, method, device=None):
        import open_clip
        import torch
        specs = load_config()["encoders"]
        if method not in specs:
            raise ValueError(f"Unknown encoder '{method}', choose among {list(specs)} (configs/default.yaml)")
        self.method, self.spec = method, specs[method]
        self.torch = torch
        self.device = _device(device)
        arch = self.spec["arch"]
        if "pretrained" in self.spec:
            model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=self.spec["pretrained"])
            self.weights = f"open_clip:{self.spec['pretrained']}"
        else:
            model, _, preprocess = open_clip.create_model_and_transforms(arch)
            if "hf_repo" in self.spec:
                from huggingface_hub import hf_hub_download
                path = hf_hub_download(self.spec["hf_repo"], self.spec["hf_file"])
                self.weights = f"hf:{self.spec['hf_repo']}/{self.spec['hf_file']}"
            else:
                path = ROOT / self.spec["checkpoint"]
                if not path.exists():
                    raise FileNotFoundError(f"{path} does not exist yet: it is written by P3's training (src/train.py)")
                self.weights = str(self.spec["checkpoint"])
            model.load_state_dict(_load_state_dict(path))   # open_clip's "initialized randomly" message above is expected
            print(f"Loaded the weights of {method} from {self.weights}")
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.n_params = int(sum(p.numel() for p in self.model.parameters()))

    def _sync(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def encode_images(self, images, batch_size=None):
        """images: list of PIL images -> (n, d) L2-normalized float32."""
        batch_size = batch_size or load_config()["encoding"]["image_batch_size"]
        out = []
        with self.torch.inference_mode():
            for s in range(0, len(images), batch_size):
                x = self.torch.stack([self.preprocess(im.convert("RGB")) for im in images[s:s + batch_size]])
                out.append(self.model.encode_image(x.to(self.device)).float().cpu().numpy())
        return l2_normalize(np.concatenate(out))

    def encode_texts(self, texts, batch_size=None):
        """texts: list of str -> (n, d) L2-normalized float32. Longer than 77 tokens: cut by the tokenizer."""
        batch_size = batch_size or load_config()["encoding"]["text_batch_size"]
        out = []
        with self.torch.inference_mode():
            for s in range(0, len(texts), batch_size):
                tokens = self.tokenizer(list(texts[s:s + batch_size])).to(self.device)
                out.append(self.model.encode_text(tokens).float().cpu().numpy())
        return l2_normalize(np.concatenate(out))

    def encode_split_images(self, split):
        """All the images of a split, in the contract order. Returns (img_emb, seconds)."""
        bs = load_config()["encoding"]["image_batch_size"]
        self._sync()
        start = time.perf_counter()
        out = [self.encode_images(batch, bs) for _, batch in split.iter_images(bs)]
        self._sync()
        return np.concatenate(out), time.perf_counter() - start

    def encode_split_texts(self, split, prompt=None):
        """All the captions of a split (row 5*i + j = caption j of image i). Returns (txt_emb, seconds)."""
        texts = apply_prompt(split.texts, prompt)
        self._sync()
        start = time.perf_counter()
        emb = self.encode_texts(texts)
        self._sync()
        return emb, time.perf_counter() - start

    def describe(self):
        return {"model": self.spec["arch"], "weights": self.weights, "n_params": self.n_params, "device": self.device}


def encode(encoder, split, prompt=None):
    """The one encode() function of the project for pre-trained models.

    encoder: an Encoder, or a method name of the config (the model is then loaded here).
    Returns img_emb (n, d), txt_emb (5n, d) in the order of CONTRACT.md, and an info dict with the
    prompt, the model and the speed / memory measurements (used by the model size ablation).
    """
    if isinstance(encoder, str):
        encoder = Encoder(encoder)
    torch = encoder.torch
    if encoder.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    img_emb, img_s = encoder.encode_split_images(split)
    txt_emb, txt_s = encoder.encode_split_texts(split, prompt)
    info = {**encoder.describe(), "dim": int(img_emb.shape[1]),
            "prompt": prompt or load_config()["encoding"]["default_prompt"],
            "template": prompt_template(prompt),
            "speed": {"img_ms_per_image": 1000 * img_s / len(split),
                      "txt_ms_per_caption": 1000 * txt_s / len(split.texts),
                      "img_seconds": img_s, "txt_seconds": txt_s,
                      "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if encoder.device == "cuda" else None,
                      "gpu": torch.cuda.get_device_name() if encoder.device == "cuda" else None}}
    return img_emb, txt_emb, info


def class_query_metrics(encoder, img_emb, split, prompt=None):
    """The "search by category, captions hidden" test for this encoder (None if the split has no category)."""
    from src.evaluate import evaluate_class_queries
    classes = dataset_classes(split)
    if not classes:
        return None
    class_emb = encoder.encode_texts(class_prompts(classes, prompt))
    k = load_config()["evaluation"]["class_query_k"]
    return evaluate_class_queries(img_emb, class_emb, classes, split.categories, k=k)


# ----------------------------------------------------------------------------- full run of one method
def run(method, dataset, split_name, prompt=None, limit=None, encoder=None, save=True):
    """Encode one split with one model, save the embeddings and the metrics (common format), return the metrics.

    With a prompt other than the default one, the results are saved as '{method}_prompt-{prompt}' so that
    they never overwrite the numbers of the main table.
    """
    from src.data import load_split
    from src.evaluate import evaluate, format_metrics, save_metrics

    set_seed()
    split = load_split(dataset, split_name, limit=limit)
    encoder = encoder or Encoder(method)
    img_emb, txt_emb, info = encode(encoder, split, prompt)
    metrics = evaluate(img_emb, txt_emb, categories=split.categories)
    classes = class_query_metrics(encoder, img_emb, split)
    name = method if info["prompt"] == load_config()["encoding"]["default_prompt"] else f"{method}_prompt-{info['prompt']}"

    print(f"\n{name} on {dataset}/{split_name}\n" + format_metrics(metrics))
    if classes:
        print(f"  class queries: mean P@{classes['k']} = {classes['mean_P@k']:.2f}, mAP = {classes['mAP']:.2f}")
    sp = info["speed"]
    print(f"  speed: {sp['img_ms_per_image']:.2f} ms / image, {sp['txt_ms_per_caption']:.2f} ms / caption"
          + (f", peak GPU memory {sp['peak_gpu_mb']:.0f} MB" if sp["peak_gpu_mb"] else "") + f" ({encoder.device})")

    if save and limit is None:
        save_embeddings(img_emb, txt_emb, dataset, split_name, name, n_images=len(split), info=info)
        save_metrics(metrics, dataset, split_name, name, extra={"info": info, "class_queries": classes})
    elif limit is not None:
        print(f"  (--limit {limit}: nothing saved, the numbers are not comparable with the full split)")
    return metrics, info, classes


def main():
    cfg = load_config()
    p = argparse.ArgumentParser(description="Encode a split with a pre-trained model and evaluate it (CONTRACT.md)")
    p.add_argument("--method", required=True, nargs="+", choices=list(cfg["encoders"]))
    p.add_argument("--dataset", default=cfg["demo_dataset"], choices=list(cfg["datasets"]))
    p.add_argument("--split", default="test", nargs="+", choices=["train", "val", "test"])
    p.add_argument("--prompt", default=None, help=f"one of {list(cfg['prompts'])} (default: {cfg['encoding']['default_prompt']})")
    p.add_argument("--limit", type=int, default=None, help="first n images only, for a quick check (nothing saved)")
    a = p.parse_args()
    splits = a.split if isinstance(a.split, list) else [a.split]
    for method in a.method:
        enc = Encoder(method)
        for s in splits:
            run(method, a.dataset, s, prompt=a.prompt, limit=a.limit, encoder=enc)


if __name__ == "__main__":
    main()
