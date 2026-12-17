"""Checks of P2's code that need no download and no GPU.   Run with:  python -m pytest tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from PIL import Image

from src.baseline_cca import cca_project, fit_cca, image_features
from src.encoders import apply_prompt, class_prompts
from src.evaluate import evaluate


def _paired_views(n=300, latent=8, dx=40, dy=30, noise=0.3, seed=0):
    """Two views of the same hidden vectors: images (n, dx) and 5 noisy captions per image (5n, dy)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, latent))
    x = z @ rng.normal(size=(latent, dx)) + noise * rng.normal(size=(n, dx))
    y = np.repeat(z, 5, axis=0) @ rng.normal(size=(latent, dy)) + noise * rng.normal(size=(5 * n, dy))
    return x, y


def test_cca_retrieves_paired_views():
    x, y = _paired_views()
    c = fit_cca(x, y.reshape(len(x), 5, -1).mean(1), y, reg=1e-3)
    assert np.all(np.diff(c["corr"]) <= 1e-9)                       # sorted, best first
    assert c["corr"][0] > 0.9
    img = cca_project(x, c["mx"], c["A"], c["corr"], 8, 1)
    txt = cca_project(y, c["my"], c["B"], c["corr"], 8, 1)
    m = evaluate(img, txt)
    assert m["t2i_R@10"] > 90 and m["i2t_R@1"] > 80, m


def test_cca_matches_sklearn():
    """With reg = 0 and one caption per image, our closed form gives the same correlations as sklearn's CCA."""
    from sklearn.cross_decomposition import CCA
    rng = np.random.default_rng(1)
    z = rng.normal(size=(500, 3))
    x = z @ rng.normal(size=(3, 6)) + 0.5 * rng.normal(size=(500, 6))
    y = z @ rng.normal(size=(3, 5)) + 0.5 * rng.normal(size=(500, 5))
    ours = fit_cca(x, y, y, reg=0.0)["corr"][:3]
    xs, ys = CCA(n_components=3, scale=False, max_iter=5000, tol=1e-10).fit(x, y).transform(x, y)
    theirs = [abs(np.corrcoef(xs[:, i], ys[:, i])[0, 1]) for i in range(3)]
    np.testing.assert_allclose(ours, theirs, atol=1e-3)


def test_image_features_shapes():
    pytest.importorskip("skimage")
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, size=(224, 224, 3), dtype=np.uint8))
    f = image_features(img)
    assert f["hist"].shape == (16 * 4 * 4,)
    np.testing.assert_allclose((f["hist"] ** 2).sum(), 1.0, rtol=1e-5)  # sqrt of a histogram that sums to 1
    assert f["hog"].shape == (7 * 7 * 2 * 2 * 9,)                         # 128 px / 16 = 8 cells -> 7 x 7 blocks


def test_prompts():
    caps = ["Many buildings are around a square .", "USA airport"]
    assert apply_prompt(caps, "raw") == caps
    assert apply_prompt(caps, "satellite") == ["a satellite image of many buildings are around a square .",
                                               "a satellite image of USA airport"]
    assert apply_prompt(caps, "satellite_sentence")[0] == "a satellite image. Many buildings are around a square ."
    assert class_prompts(["airport", "storagetanks", "baseballdiamond"], "satellite") == [
        "a satellite image of an airport", "a satellite image of storage tanks", "a satellite image of a baseball diamond"]
    with pytest.raises(ValueError):
        apply_prompt(caps, "no placeholder")


if __name__ == "__main__":
    test_cca_retrieves_paired_views()
    test_cca_matches_sklearn()
    test_image_features_shapes()
    test_prompts()
    print("all tests passed")
