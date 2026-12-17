# CLIP from the Sky: Text ↔ Image Retrieval on Satellite Images

Final project of the course *Computer Vision and Deep Learning* (ESILV, A5, Ruiwen HE) — topic 5, **Cross-Modal Retrieval**.

We build a search engine for satellite images in natural language: a sentence returns the aerial images that match it (text → image), and a satellite image returns its best description (image → text). The question behind the project: CLIP learned from photos taken from the ground, so how bad is it from the sky, how much can we fix it, and where does it still fail?

> **Status — milestone of December 20:** group, topic and datasets fixed; datasets checked on December 10 (`notebooks/00_check_datasets.ipynb`). Sections 1 to 3 are written; the other sections are placeholders with their owner.

## Repository structure

```
CV-DL-clip-satellite/
├── README.md
├── CONTRACT.md            # the common format: read it first
├── requirements.txt
├── requirements-app.txt   # extra packages for the demo app
├── run.sh                 # one command to reproduce the main results (to come)
├── configs/               # paths, seed, training settings
├── scripts/               # data download, result tables
├── src/                   # data loading, evaluation, models, training, analysis
├── notebooks/             # 00_check_datasets, 01_quickstart, then one notebook per part
├── app/                   # SkySearch demo app (Streamlit): search a real area of France
├── tests/                 # checks of the metrics
├── results/               # metrics (JSON), ablation tables, failure labels
└── figures/               # plots and failure-case boards
```

Datasets and model weights are not stored in the repository (see section 3).

---

## 1. Project title and group members

**CLIP from the Sky: Text ↔ Image Retrieval on Satellite Images**

| Member | Role | GitHub |
|---|---|---|
| _Name_ | P1 — Data, evaluation and reproducibility | @_ |
| _Name_ | P2 — Baseline, pre-trained models and motivation | @_ |
| _Name_ | P3 — Fine-tuning of CLIP (main improvement) | @_ |
| _Name_ | P4 — Failure analysis (and demo if 4 members) | @_ |
| _Name_ | P5 — Extensions, interactive demo, final quality (if 5 members) | @_ |

---

## 2. Task definition and motivation

### Task

Given a collection of satellite images and a collection of English sentences describing them:

* **text → image:** for each sentence, rank all the images; the correct image should be at the top;
* **image → text:** for each image, rank all the sentences; one of its 5 captions should be at the top.

Every method turns images and sentences into vectors in the same space, and the ranking is done by cosine similarity. Methods are compared on the official test split with Recall@1/5/10 in both directions, mean Recall, MRR and median rank.

### Motivation

* **Real uses.** Satellite archives grow every day and nobody can look at them by hand. Searching them in plain language helps to find flooded areas after a disaster, follow deforestation or support urban planning.
* **A real scientific problem: the domain shift.** CLIP was trained on photos taken from the ground. Seen from above, a parking lot becomes a grid of small rectangles and a forest a green texture. CLIP without training is therefore weak on these images, which gives a clear story: measure the problem, adapt the model, measure the gain, analyze what still fails.

### Link with the course

| Course material | What it says | Where we use it |
|---|---|---|
| Lecture 1, slides 91–95 | Foundation models: large-scale pre-training, then adaptation | Motivation |
| Lecture 1, slides 101–104 | CLIP: linking images and texts, zero-shot classification | Motivation, method |
| Lecture 1, slide 3 | Key notions: pre-training, fine-tuning, zero-shot, embeddings | Method |
| Lecture 2, slides 39–43 | Open vocabulary and CLIP recap | State of the art |
| TD1 and lecture 3 workshop | CLIP zero-shot, similar-image retrieval | Starting point of our code |

_TODO (P2): double-check the slide numbers against the final version of the slides._

---

## 3. Dataset

### The three datasets and their role

| Dataset | Role | Images | Captions | Classes | Split (train / val / test) | Image size | Download |
|---|---|---|---|---|---|---|---|
| **RSICD** | Main dataset: all the main results | 10,921 | 54,605 (5 per image) | 30 | 8,734 / 1,094 / 1,093 | 224 × 224 | [`arampacha/rsicd`](https://huggingface.co/datasets/arampacha/rsicd) (526 MB) |
| **UCM-Captions** | Demo subset: quick runs and the grader's demo | 2,100 | 10,500 (5 per image) | 21 | 1,680 / 210 / 210 | 256 × 256 (224 × 224 in the HF copy) | [`caglarmert/UCM-captions`](https://huggingface.co/datasets/caglarmert/UCM-captions) (54 MB) |
| **NWPU-Captions** | Second dataset: generalization test | 31,500 | 157,500 (5 per image) | 45 | 25,200 / 3,150 / 3,150 | 256 × 256 (224 × 224 in the HF copy) | [`caglarmert/NWPU-captions`](https://huggingface.co/datasets/caglarmert/NWPU-captions) (772 MB) |

All the numbers above and below come from `notebooks/00_check_datasets.ipynb` (run of December 10, 2026; summary in `results/data_report.json`). **The 9 splits have exactly the official sizes**, so our results are comparable with the papers. All images are 224 × 224 RGB in the Hugging Face copies. Total download: about 1.4 GB.

### Why these datasets

* **RSICD** is the reference benchmark of remote sensing image-text retrieval. Published numbers exist, so we can check that our results are consistent. It is small enough to fine-tune CLIP several times on a Colab GPU, which our ablations need.
* **UCM-Captions** is very small (2,100 images): every step of the pipeline runs in a few minutes on it, which makes it our demo subset for development and for the grader.
* **NWPU-Captions** is the largest image-caption dataset written by humans in remote sensing. It has the same short caption style as RSICD, but different images and scene types. **RemoteCLIP was not trained on it**, so it is the fair ground to compare our fine-tuned CLIP with RemoteCLIP.

### What the check notebook found (and what we do about it)

| Finding | Numbers | What we do |
|---|---|---|
| Duplicated captions in RSICD | 63.0 % of the images have fewer than 5 different captions, 5.5 % have the same sentence 5 times; 54 % of the captions are unique | We keep the official data to stay comparable with the papers, and discuss it in the failure cases (limit of the evaluation). |
| Same sentence in train and test | RSICD 6.6 %, UCM 82.4 %, NWPU 62.0 % of the test sentences | On UCM, a fine-tuned model has seen most test sentences word for word: UCM is only our demo subset, conclusions come from RSICD and NWPU. |
| Leakage of images | No test image is in train (3 datasets). NWPU: 7 duplicated images inside a split and 1 validation image also in train (8 out of 31,500) | Negligible, kept as they are (official split). |
| Caption length | 14–15 CLIP tokens on average, 43 at most | No caption goes over CLIP's 77-token limit: nothing is cut. |
| Scene categories | RSICD: in the file name, 30 categories, 921 images without category. UCM and NWPU: no category column in the HF copies | RSICD: the 921 images are left out of the category metrics only. UCM and NWPU: the category is rebuilt from the file number (blocks of 100 and 700 images, one scene type per block, checked against the captions); the rule is in `results/category_rules.json`. |
| RemoteCLIP was pre-trained on the training data of RSICD and UCM-Captions | — | We only evaluate on the official test splits, and we use NWPU-Captions, which RemoteCLIP never saw, for the fair comparison. |

### License and rights

| Dataset | License | Notes |
|---|---|---|
| RSICD | No license stated by the authors | Captions written by the authors; images from Google Earth, Baidu Map, MapABC and Tianditu. Used for non-commercial academic research only, citing Lu et al. (2018). |
| UCM-Captions | No license stated for the captions | Images from the USGS National Map Urban Area Imagery (public domain). Captions by Qu et al. (2016). |
| NWPU-Captions | No license stated by the authors | Images from NWPU-RESISC45 (Google Earth). Captions by Cheng et al. (2022). Non-commercial academic use. |

The datasets are **not** stored in this repository. They are downloaded by the data script (and the check notebook) from Hugging Face.

### Data preparation

_TODO (P1): `python scripts/download_data.py` (downloads the three datasets and builds the demo subset). For now: run `notebooks/00_check_datasets.ipynb`._

---

## 4. Methods: baseline and improvement

Every method ends the same way: one vector per image, one vector per caption, ranked by cosine similarity and scored by the same `src/evaluate.py` (see `CONTRACT.md`). Only the way the vectors are made changes.

### Short state of the art

| Family | Idea | Examples |
|---|---|---|
| Linear correlation of hand-made features | Learn two linear projections that make the image and text vectors of a pair as correlated as possible | CCA (Hotelling, 1936), kernel CCA for images and text (Hardoon et al., 2004), cross-modal multimedia retrieval (Rasiwasia et al., 2010) |
| Contrastive vision-language models | Two encoders trained on 400 M web image-text pairs so that matching pairs are close; zero-shot transfer by writing the classes as sentences | CLIP (Radford et al., 2021), OpenCLIP (Cherti et al., 2023) |
| CLIP adapted to remote sensing | Continue the contrastive training on aerial image-caption pairs | Fine-tuned CLIP on RSICD (our P3), RemoteCLIP (Liu et al., 2024) |
| Specialized remote sensing retrieval models | Architectures built for the task (multi-scale features, local and global information), trained from scratch or from ImageNet features | AMFMN (Yuan et al., 2022), GaLR (Yuan et al., 2022) |

Our project goes down this list: a classical baseline, CLIP as it is, then CLIP adapted to the sky (RemoteCLIP and our own fine-tuning).

### Baseline: color histogram + HOG + TF-IDF + CCA (`src/baseline_cca.py`, method `cca_baseline`)

* **Image:** HSV color histogram (16 × 4 × 4 bins, square root) and HOG (128 × 128 gray image, 9 orientations, 16 px cells, 2 × 2 blocks). Each block is standardized and given the same weight, then reduced to 512 dimensions by PCA.
* **Text:** TF-IDF of words and pairs of words (sublinear term frequency, words seen at least twice), reduced to 512 dimensions by truncated SVD (latent semantic analysis).
* **Link:** regularized CCA between the two, each image paired with each of its 5 captions. Each canonical dimension is weighted by its correlation to the power *p*, then vectors are L2-normalized.
* **Fair by construction:** everything is fitted on the train split only, and the 4 options (feature set `hist` / `hog` / `hist+hog`, number of components 32 to 256, ridge 0.001 to 1, power 0 / 1 / 4: 144 combinations) are chosen on the **val** mean Recall. The whole grid is kept in `results/ablations/cca_grid_{dataset}.json`.
* **Why our own CCA and not scikit-learn's:** `sklearn.cross_decomposition.CCA` is iterative (one component at a time) and has no regularization, so a grid search over thousands of features would be slow and unstable. We solve the same problem in closed form (whitening + SVD). With no ridge it is the same CCA: `tests/test_baseline_cca.py` checks that the canonical correlations match scikit-learn's.

### Pre-trained models (`src/encoders.py`)

One `Encoder` class and one `encode()` function for every CLIP-like model of `configs/default.yaml: encoders`. All are loaded with open_clip, so only the weights change:

| Method | Model | Weights | Trained on aerial images? |
|---|---|---|---|
| `clip_b32_zeroshot` | ViT-B/32 (151 M parameters) | OpenAI CLIP | No: 400 M web image-text pairs |
| `clip_l14_zeroshot` | ViT-L/14 (428 M parameters) | OpenAI CLIP | No |
| `remoteclip_b32` | ViT-B/32 | RemoteCLIP (`chendelong/RemoteCLIP`) | Yes |
| `remoteclip_l14` | ViT-L/14 | RemoteCLIP | Yes (if the GPU allows) |

Captions are encoded as they are by default; the template around them ("a satellite image of …") is the prompt ablation of section 7. The OpenAI weights are loaded with the `-quickgelu` model names (the activation they were trained with).

**What RemoteCLIP has already seen.** According to the paper (section III), RemoteCLIP was pre-trained on 3 retrieval datasets (RSITMD, **RSICD** and **UCM-Captions**), on 10 object detection and 4 segmentation datasets turned into captions, about 165,000 images in total. The paper removes near-duplicate images with a perceptual hash, but it does not say clearly that only the train splits of RSICD and UCM were used. So on RSICD and UCM, RemoteCLIP may have seen our test images or captions: its scores there are an upper bound, not a fair comparison. **NWPU-Captions (and NWPU-RESISC45) is not in its pre-training data**, which is why the fair comparison between RemoteCLIP and our fine-tuned CLIP is made on NWPU (section 3).

_TODO (P3): fine-tuning of CLIP._

## 5. How to run

_Current state (base of P1). Final version with `run.sh` to come._

**Requirements:** Python 3.10+, a GPU for the CLIP models (Colab T4 is enough); the data part runs on CPU.

```bash
pip install -r requirements.txt
python -m src.evaluate --selftest          # checks the metrics on known cases
python -m pytest -q tests                  # same, with pytest
python scripts/random_baseline.py          # chance level on the demo dataset (UCM), downloads it the first time
python -m src.evaluate --dataset ucm --split test --method random
```

**Baseline and pre-trained models (P2)** — the baseline runs on CPU (a few minutes on UCM, about 15 min on RSICD), the CLIP models need a GPU for RSICD and NWPU:

```bash
python -m src.baseline_cca --dataset ucm                                   # grid on val, then val + test
python -m src.baseline_cca --dataset rsicd
python -m src.encoders --dataset rsicd --split test --method clip_b32_zeroshot clip_l14_zeroshot remoteclip_b32
python scripts/ablation_prompt.py --dataset rsicd --split val              # prompt wording, chosen on val
python scripts/ablation_model_size.py --dataset rsicd --run --remoteclip   # B/32 against L/14
```

Add `--limit 50` to `src.encoders`, `src.baseline_cca` or `ablation_prompt.py` for a quick check on 50 images (nothing is saved). `notebooks/02_baseline_pretrained.ipynb` runs all of it on Colab.

* `CONTRACT.md`: the common format every method follows (where to save the vectors, in which order, which names).
* `notebooks/00_check_datasets.ipynb`: the checks of the three datasets (section 3).
* `notebooks/01_quickstart.ipynb`: the whole workflow on Colab, with CLIP ViT-B/32 as an example.
* `configs/default.yaml`: seed, paths, datasets, category rules, method names.

### Demo app: SkySearch (search a real area of France in plain English)

`app/streamlit_app.py` puts the models to work on a real map. You pick an area of France, the app downloads the IGN aerial photos of that area (BD ORTHO, 20 cm), cuts them into tiles, encodes every tile with the chosen model, and marks on the map the tiles that best match a sentence such as *"a satellite image of sports fields"*. OpenStreetMap is then used as ground truth: each marked tile is shown as confirmed (green) or false alarm (red), with Precision@k, Recall@k and Average Precision next to chance level. This tests the models on images they never saw, without changing the datasets of the project.

```bash
pip install -r requirements-app.txt
streamlit run app/streamlit_app.py         # from the repository root, opens http://localhost:8501
```

On Colab (GPU, faster): `notebooks/10_skysearch_colab.ipynb` starts the app and prints a public link.

How to use it: **1.** choose an area (*Jump to*, move the map, or draw a rectangle with ■); **2.** choose the model and press **SCAN AREA**; **3.** choose a target type or write your own query. Models: CLIP ViT-B/32 zero-shot, RemoteCLIP, and our fine-tuned CLIP as soon as `checkpoints/clip_b32_finetuned.pt` exists (saved with `torch.save(model.state_dict(), ...)`). The first scan downloads the weights (~600 MB); a scan is limited to 600 tiles. Code: `app/` (interface, models) and `src/geo.py` (tiles, IGN download, OpenStreetMap labels, metrics), checked by `tests/test_geo.py`.

## 6. Results

_TODO (P1 tables, P3 analysis)._ All methods on the RSICD test split: Recall@1/5/10 (both directions), mean Recall, MRR, median rank, scene-type precision, speed and memory.

## 7. Ablation studies

### Prompt wording (required, P2)

**One factor:** the template around the captions: `raw` (the caption as it is), `satellite` ("a satellite image of …"), `aerial` ("an aerial photo of …") and `satellite_sentence` ("a satellite image. …", the same words without breaking the grammar of the caption). Same model, same image vectors, same split. It is run on the **val** split, because the prompt of the main table is chosen there; then on P3's fine-tuned model. We also report the "search by category" test (captions hidden) with the same template, where the prompt is expected to matter more: a bare word like "airport" is far from the sentences CLIP was trained on.

```bash
python scripts/ablation_prompt.py --dataset rsicd --split val    # -> results/ablations/prompt_rsicd_val.md, figures/ablation_prompt_rsicd_val.png
```

_TODO (P2): table and 2–3 sentences once the RSICD run is done._

### Model size (extra, P2)

**One factor:** the size of the vision transformer, ViT-B/32 against ViT-L/14, with the same weights family (OpenAI CLIP, then RemoteCLIP), the same prompt and the same test split. Accuracy is compared with the cost: parameters, time per image and per caption, peak GPU memory (all measured on the same GPU).

```bash
python scripts/ablation_model_size.py --dataset rsicd --run --remoteclip    # -> results/ablations/model_size_rsicd_test.md
```

_TODO (P2): table and 2–3 sentences once the RSICD run is done._

### Feature set of the baseline (P2, from the val grid search)

The grid search of the baseline also says which hand-made features carry the information: `results/ablations/cca_grid_{dataset}.json` keeps the best val mR for `hist`, `hog` and `hist+hog`. On UCM val: color histogram alone 51.0, HOG alone 38.3, both 57.5 (mR, %).

_TODO (P3: amount of training data, augmentation; P1: FAISS exact vs approximate)._

## 8. Failure cases

_TODO (P4)._ Selection protocol (random sample of failed test queries), at least 5 cases of different types, each with the query, the top 5, the correct image, why it fails and how to fix it.

## 9. Lessons learned

_TODO (P4 compiles, one per member)._

## 10. Individual contributions

_TODO (each member writes their own line)._

## 11. References and third-party code

* X. Lu, B. Wang, X. Zheng, X. Li, *Exploring Models and Data for Remote Sensing Image Caption Generation*, IEEE TGRS, 2018 — RSICD.
* B. Qu, X. Li, D. Tao, X. Lu, *Deep Semantic Understanding of High Resolution Remote Sensing Image*, CITS, 2016 — UCM-Captions.
* Q. Cheng, H. Huang, Y. Xu, Y. Zhou et al., *NWPU-Captions Dataset and MLCA-Net for Remote Sensing Image Captioning*, IEEE TGRS, 2022 — NWPU-Captions.
* Y. Yang, S. Newsam, *Bag-of-Visual-Words and Spatial Extensions for Land-Use Classification*, ACM SIGSPATIAL, 2010 — UC Merced Land Use images.
* F. Liu et al., *RemoteCLIP: A Vision Language Foundation Model for Remote Sensing*, IEEE TGRS, 2024 — [arXiv:2306.11029](https://arxiv.org/abs/2306.11029), [code](https://github.com/ChenDelong1999/RemoteCLIP).
* A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML, 2021.
* M. Cherti et al., *Reproducible Scaling Laws for Contrastive Language-Image Learning* (OpenCLIP), CVPR, 2023.
* H. Hotelling, *Relations Between Two Sets of Variates*, Biometrika, 1936 — CCA.
* D. R. Hardoon, S. Szedmak, J. Shawe-Taylor, *Canonical Correlation Analysis: An Overview with Application to Learning Methods*, Neural Computation, 2004 — regularized CCA in closed form, used by our baseline.
* N. Rasiwasia et al., *A New Approach to Cross-Modal Multimedia Retrieval*, ACM Multimedia, 2010 — CCA for image-text retrieval.
* N. Dalal, B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR, 2005 — HOG.
* Z. Yuan et al., *Exploring a Fine-Grained Multiscale Method for Cross-Modal Remote Sensing Image Retrieval* (AMFMN), IEEE TGRS, 2022.
* Z. Yuan et al., *Remote Sensing Cross-Modal Text-Image Retrieval Based on Global and Local Information* (GaLR), IEEE TGRS, 2022.

* IGN, *BD ORTHO®* aerial photos through the Géoplateforme WMTS service — Licence Ouverte 2.0 (Etalab). OpenStreetMap contributors — data under ODbL, queried with the Overpass API. Used by the demo app only.

_Third-party code used (to be completed by everyone): open_clip, FAISS, Hugging Face `datasets`; for the baseline: scikit-learn (TF-IDF, PCA, truncated SVD), scikit-image (HOG); RemoteCLIP weights loaded as in its README ([code](https://github.com/ChenDelong1999/RemoteCLIP), comment in `src/encoders.py`); for the demo app: Streamlit, folium / Leaflet (with Leaflet.draw and leaflet-control-geocoder), streamlit-folium, shapely._
