# The common format (read this before writing any code)

Every method of the project (baseline, CLIP without training, RemoteCLIP, fine-tuned CLIP...) ends the same way: **one vector per image and one vector per caption**. If everybody saves them in the same way, nobody needs to read the others' code, and all the numbers are comparable by construction.

## 1. Where and how to save

```
results/embeddings/{dataset}/{split}/{method}_img.npy   # (N_images, d), float32, L2-normalized
results/embeddings/{dataset}/{split}/{method}_txt.npy   # (5 * N_images, d), float32, L2-normalized
```

| Field | Values |
|---|---|
| `dataset` | `rsicd` (main), `ucm` (demo subset), `nwpu` (generalization) |
| `split` | `val` for every choice (learning rate, prompt, threshold...), `test` only for the final numbers |
| `method` | the names of `configs/default.yaml`: `random`, `cca_baseline`, `clip_b32_zeroshot`, `clip_l14_zeroshot`, `remoteclip_b32`, `clip_b32_finetuned` (add yours there) |

**Order (the important part):**

* row `i` of `_img.npy` = image `i` of the split, in the order given by `load_split()`;
* row `5*i + j` of `_txt.npy` = caption `j` (0 to 4) of image `i`, which is `split.texts[5*i + j]`;
* so the correct image of caption `k` is image `k // 5`. No other file is needed.

Never save the files by hand: use `save_embeddings()`. It normalizes the vectors, checks the shapes and the order, and refuses wrong files with a clear message.

## 2. The 4 lines everyone uses

```python
from src.data import load_split
from src.utils import set_seed, save_embeddings
from src.evaluate import evaluate, save_metrics

set_seed()                                     # seed 42, from configs/default.yaml
split = load_split("ucm", "test")              # images, captions, categories, in the contract order
# ... your method: img_emb from split.iter_images(), txt_emb from split.texts ...
save_embeddings(img_emb, txt_emb, "ucm", "test", "clip_b32_zeroshot", n_images=len(split))
save_metrics(evaluate(img_emb, txt_emb, categories=split.categories), "ucm", "test", "clip_b32_zeroshot")
```

Or from the terminal, once the embeddings are saved:

```
python -m src.evaluate --dataset ucm --split test --method clip_b32_zeroshot
```

`notebooks/01_quickstart.ipynb` shows the whole thing on Colab, with CLIP ViT-B/32 as an example.

## 3. The metrics (computed by `src/evaluate.py`, nobody re-codes them)

| Metric | Meaning |
|---|---|
| `t2i_R@1/5/10` | text → image: % of captions whose correct image is in the top 1 / 5 / 10 |
| `i2t_R@1/5/10` | image → text: % of images with at least one of their 5 captions in the top 1 / 5 / 10 |
| `mR` | mean of the 6 recalls (the usual summary number in remote sensing papers) |
| `t2i_MRR`, `i2t_MRR` | mean of 1 / rank of the correct answer, in % |
| `t2i_MedR`, `i2t_MedR` | median rank of the correct answer (1 = perfect) |
| `scene_P@5` | text → image: % of the top 5 images of the same scene category as the correct image |
| `evaluate_class_queries()` | the "search by category, captions hidden" test: P@10 and AP per category |

Check that the metrics work: `python -m src.evaluate --selftest` (or `python -m pytest tests`).

## 4. Team rules

1. **Same data, same split, same metrics** for every method. The test split only gives the final numbers; every choice is made on `val`.
2. **Seed 42** everywhere: call `set_seed()` at the start of every script or notebook.
3. **No path or seed written by hand** in the code: everything comes from `configs/default.yaml`.
4. **Each member commits their own work from their own GitHub account** (the professor reads the commit history).
5. **No data, no weights, no embeddings in git** (`.gitignore` takes care of it). Metrics JSON files and figures are committed.
6. **Code taken from elsewhere:** a comment `# Adapted from <link>` at the top of the file, and a line in README section 11.
7. **Every ablation changes one thing only**, and gets a table or a plot plus 2–3 sentences of explanation.

## 5. Who produces what

| Method name | Owner | Datasets |
|---|---|---|
| `random` | P1 | all (chance level) |
| `cca_baseline` | P2 | rsicd, ucm, nwpu |
| `clip_b32_zeroshot`, `clip_l14_zeroshot` | P2 | rsicd, ucm, nwpu |
| `remoteclip_b32` | P2 | rsicd, ucm, nwpu |
| `clip_b32_finetuned` | P3 | rsicd (trained on rsicd train), then nwpu without retraining |
