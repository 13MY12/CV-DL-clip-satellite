"""Loading of the three datasets, always in the same order (see CONTRACT.md).

Written by P1.

    from src.data import load_split
    split = load_split("rsicd", "test")        # dataset: rsicd | ucm | nwpu, split: train | val | test
    len(split)                                 # number of images
    split.image(0)                             # PIL image (RGB)
    split.captions[0]                          # the 5 captions of image 0
    split.texts                                # the 5 * n captions in the contract order
    split.categories[0]                        # scene category of image 0 ("unknown" if not known)
    readable_category("baseballdiamond")       # "baseball diamond", for the text prompts
    for start, images in split.iter_images(64): ...   # batches of PIL images, for the encoders
"""
import re
from dataclasses import dataclass, field

import numpy as np
from datasets import load_dataset

from src.utils import load_config

UNKNOWN = "unknown"


@dataclass
class SplitData:
    dataset: str
    split: str
    hf: object                      # the Hugging Face Dataset (images are decoded only when asked)
    captions: list                  # captions[i] = the 5 captions of image i
    filenames: list
    categories: list
    _texts: list = field(default=None, repr=False)

    def __len__(self):
        return len(self.captions)

    @property
    def texts(self):
        """All captions in one list: index 5*i + j = caption j of image i."""
        if self._texts is None:
            self._texts = [c for caps in self.captions for c in caps]
        return self._texts

    @property
    def caption_to_image(self):
        """For each caption, the index of its correct image (= index // 5)."""
        per_image = load_config()["captions_per_image"]
        return np.arange(len(self) * per_image) // per_image

    def image(self, i):
        return self.hf[int(i)]["image"].convert("RGB")

    def iter_images(self, batch_size=64):
        """Yield (index of the first image, list of PIL images) in the contract order."""
        for start in range(0, len(self), batch_size):
            rows = self.hf.select(range(start, min(start + batch_size, len(self))))
            yield start, [img.convert("RGB") for img in rows["image"]]

    def subset(self, n):
        """The first n images (and their captions): handy to debug on a few images."""
        n = min(n, len(self))
        return SplitData(self.dataset, self.split, self.hf.select(range(n)),
                         self.captions[:n], self.filenames[:n], self.categories[:n])


# ----------------------------------------------------------------------------- helpers
def _captions(hf):
    cols = hf.column_names
    if "captions" in cols:                                   # RSICD (arampacha): one list column
        rows = list(hf["captions"])
    else:                                                    # UCM / NWPU (caglarmert): caption_1 ... caption_5
        cap_cols = sorted((c for c in cols if re.fullmatch(r"caption_\d+", c)), key=lambda c: int(c.split("_")[1]))
        rows = list(zip(*[list(hf[c]) for c in cap_cols]))
    per_image = load_config()["captions_per_image"]
    out = []
    for i, caps in enumerate(rows):
        caps = [(c or "").strip() for c in caps]
        if len(caps) != per_image or not all(caps):
            raise ValueError(f"Image {i} does not have {per_image} non-empty captions: {caps}")
        out.append(caps)
    return out


def _filenames(hf):
    for col in ("filename", "file_name"):
        if col in hf.column_names:
            return [str(f) for f in hf[col]]
    return [""] * len(hf)


def category_from_filename(fn):
    """RSICD: 'rsicd_images/airport_12.jpg' -> 'airport'. Files named only with a number -> 'unknown'."""
    m = re.search(r"([a-z]+)_\d+\.\w+$", fn.split("/")[-1].lower())
    return m.group(1) if m else UNKNOWN


def category_from_number(fn, rule):
    """UCM / NWPU: the images are stored class by class, so the number in the file name gives the class."""
    m = re.search(r"(\d+)", fn.split("/")[-1])
    if not m:
        return UNKNOWN
    block = (int(m.group(1)) - rule["first_id"]) // rule["block_size"]
    return rule["classes"][block] if 0 <= block < len(rule["classes"]) else UNKNOWN


def _categories(dataset, filenames):
    rule = load_config()["datasets"][dataset]["category"]
    if rule == "from_filename":
        return [category_from_filename(f) for f in filenames]
    return [category_from_number(f, rule) for f in filenames]


# ----------------------------------------------------------------------------- main entry point
def load_split(dataset, split, limit=None):
    """Load one split of one dataset in the order of the Hugging Face copy (the order of CONTRACT.md).

    dataset: "rsicd", "ucm" or "nwpu";  split: "train", "val" or "test";  limit: keep the first n images only.
    """
    cfg = load_config()["datasets"]
    if dataset not in cfg:
        raise ValueError(f"Unknown dataset '{dataset}', choose among {list(cfg)}")
    hf_split = cfg[dataset]["splits"].get(split)
    if hf_split is None:
        raise ValueError(f"Unknown split '{split}', choose among {list(cfg[dataset]['splits'])}")
    hf = load_dataset(cfg[dataset]["hf_id"], split=hf_split)
    if limit is not None:
        hf = hf.select(range(min(limit, len(hf))))
    filenames = _filenames(hf)
    return SplitData(dataset, split, hf, _captions(hf), filenames, _categories(dataset, filenames))


READABLE = {  # category names written in one word in the datasets -> words for the text prompts
    "agricultural": "agricultural land", "bareland": "bare land", "baseballdiamond": "baseball diamond",
    "baseballfield": "baseball field", "denseresidential": "dense residential area",
    "mediumresidential": "medium residential area", "sparseresidential": "sparse residential area",
    "golfcourse": "golf course", "mobilehomepark": "mobile home park", "parkinglot": "parking lot",
    "railwaystation": "railway station", "storagetanks": "storage tanks", "tenniscourt": "tennis court",
    "commercial": "commercial area", "industrial": "industrial area", "center": "city center",
}


def readable_category(name):
    """'baseballdiamond' -> 'baseball diamond', 'golf_course' -> 'golf course' (for text prompts)."""
    return READABLE.get(name, name.replace("_", " "))


def list_categories(dataset):
    """The scene categories of a dataset (for the "search by category" test)."""
    rule = load_config()["datasets"][dataset]["category"]
    if rule == "from_filename":
        raise ValueError("RSICD categories come from the file names: use sorted(set(split.categories) - {'unknown'})")
    return list(rule["classes"])
