"""Run with:  python -m pytest tests   (no network needed)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.geo import (Tile, bbox_area_km2, count_tiles, lonlat_to_tile, meters_per_pixel, ranking_metrics,
                     tile_labels, tiles_in_bbox, _geometry_to_shapes)


def test_tile_math():
    # the Eiffel Tower is inside the tile we compute for it, and the tile bounds are consistent
    lat, lon = 48.8584, 2.2945
    x, y = lonlat_to_tile(lon, lat, 18)
    s, w, n, e = Tile(18, x, y).bounds
    assert s <= lat <= n and w <= lon <= e
    assert 0.35 < meters_per_pixel(lat, 18) < 0.42          # about 0.4 m per pixel in Paris at zoom 18
    tiles = tiles_in_bbox(48.85, 2.28, 48.86, 2.30, 18)
    assert len(tiles) == count_tiles(48.85, 2.28, 48.86, 2.30, 18) > 0
    assert 1.5 < bbox_area_km2(48.85, 2.28, 48.86, 2.30) < 1.7


def test_labels_and_metrics():
    t = Tile(18, 132700, 90190)
    s, w, n, e = t.bounds
    inside = [{"lon": w + (e - w) * a, "lat": s + (n - s) * b} for a, b in [(.2, .2), (.8, .2), (.8, .8), (.2, .8), (.2, .2)]]
    far = [{"lon": w + 1, "lat": s + 1}, {"lon": w + 1.001, "lat": s + 1}, {"lon": w + 1.001, "lat": s + 1.001},
           {"lon": w + 1, "lat": s + 1}]
    shapes = _geometry_to_shapes(inside, 0.0001) + _geometry_to_shapes(far, 0.0001)
    other = Tile(18, 132710, 90190)
    assert tile_labels([t, other], shapes).tolist() == [True, False]
    m = ranking_metrics(np.array([0, 1]), np.array([True, False]), k=1)
    assert m["P@k"] == 100 and m["R@k"] == 100 and m["AP"] == 100 and m["n_pos"] == 1


if __name__ == "__main__":
    test_tile_math()
    test_labels_and_metrics()
    print("geo tests passed")
