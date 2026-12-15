"""Geographic search engine of the SkySearch app: aerial imagery tiles, OpenStreetMap ground truth, ranking metrics.

Written by P1 (extension of the project). No Streamlit in here, so everything can be tested and reused.

Imagery: IGN BD ORTHO (20 cm aerial photos of France, Licence Ouverte), served as Web Mercator tiles
by the Géoplateforme WMTS service. One map tile = one image given to CLIP.
Ground truth: OpenStreetMap features (sports pitches, parkings, farmland...) fetched with the Overpass API.
"""
import hashlib
import io
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
TILE_CACHE = ROOT / "data" / "geo_tiles"
USER_AGENT = "CV-DL-clip-satellite/1.0 (ESILV student project; text-image retrieval on aerial imagery)"

IGN_WMTS = "https://data.geopf.fr/wmts"
IGN_ORTHO = "ORTHOIMAGERY.ORTHOPHOTOS"
IGN_PLAN = "GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def wmts_url(layer=IGN_ORTHO, fmt="image/jpeg", z="{z}", x="{x}", y="{y}"):
    """URL of one tile (or the {z}/{x}/{y} template used by the map)."""
    return (f"{IGN_WMTS}?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER={layer}&STYLE=normal"
            f"&FORMAT={fmt}&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}")


# ----------------------------------------------------------------------------- Web Mercator tiles
@dataclass(frozen=True)
class Tile:
    z: int
    x: int
    y: int

    @property
    def id(self):
        return f"{self.z}/{self.x}/{self.y}"

    @property
    def bounds(self):
        """(south, west, north, east) in degrees."""
        n = 2 ** self.z
        west = self.x / n * 360.0 - 180.0
        east = (self.x + 1) / n * 360.0 - 180.0
        north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * self.y / n))))
        south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (self.y + 1) / n))))
        return south, west, north, east

    @property
    def center(self):
        s, w, n, e = self.bounds
        return (s + n) / 2, (w + e) / 2


def lonlat_to_tile(lon, lat, z):
    """Tile (x, y) that contains the point (lon, lat) at zoom z."""
    lat = max(min(lat, 85.0511), -85.0511)
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def meters_per_pixel(lat, z, tile_size=256):
    """Ground size of one pixel of a 256 x 256 tile at zoom z (shrinks with cos(latitude))."""
    return 2 * math.pi * 6378137 * math.cos(math.radians(lat)) / (tile_size * 2 ** z)


def bbox_area_km2(south, west, north, east):
    lat = math.radians((south + north) / 2)
    height = (north - south) * 111.32
    width = (east - west) * 111.32 * math.cos(lat)
    return abs(height * width)


def tiles_in_bbox(south, west, north, east, z):
    """All the tiles of zoom z that touch the box."""
    x0, y0 = lonlat_to_tile(west, north, z)
    x1, y1 = lonlat_to_tile(east, south, z)
    return [Tile(z, x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


def count_tiles(south, west, north, east, z):
    x0, y0 = lonlat_to_tile(west, north, z)
    x1, y1 = lonlat_to_tile(east, south, z)
    return (x1 - x0 + 1) * (y1 - y0 + 1)


# ----------------------------------------------------------------------------- imagery download
def _is_empty(img):
    """IGN returns a uniform tile where there is no imagery (outside France, restricted zones)."""
    small = np.asarray(img.convert("L").resize((32, 32)), dtype=np.float32)
    return small.std() < 2.0


def synthetic_tile(tile):
    """Fake but deterministic tile, used only by the tests (SKYSEARCH_FAKE_IMAGERY=1)."""
    rng = np.random.default_rng(int(hashlib.md5(tile.id.encode()).hexdigest()[:8], 16))
    img = Image.new("RGB", (256, 256), tuple(int(v) for v in rng.integers(40, 160, 3)))
    d = ImageDraw.Draw(img)
    for _ in range(6):
        x0, y0 = rng.integers(0, 200, 2)
        w, h = rng.integers(20, 90, 2)
        d.rectangle([x0, y0, x0 + w, y0 + h], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return img


def fetch_tile(tile, session=None, cache_dir=TILE_CACHE, fake=False, retries=2, timeout=15):
    """JPEG bytes of one IGN tile (read from the disk cache if it was already downloaded), or None."""
    if fake:
        buf = io.BytesIO()
        synthetic_tile(tile).save(buf, format="JPEG", quality=90)
        return buf.getvalue()
    path = Path(cache_dir) / str(tile.z) / f"{tile.x}_{tile.y}.jpg"
    if path.exists():
        return path.read_bytes()
    session = session or requests.Session()
    for _ in range(retries + 1):
        try:
            r = session.get(wmts_url(z=tile.z, x=tile.x, y=tile.y), timeout=timeout,
                            headers={"User-Agent": USER_AGENT})
            if r.status_code == 200 and r.headers.get("Content-Type", "").startswith("image"):
                img = Image.open(io.BytesIO(r.content)).convert("RGB")
                if _is_empty(img):
                    return None
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
                return r.content
            if r.status_code in (400, 404):
                return None
        except (requests.RequestException, OSError):
            pass
    return None


def fetch_tiles(tiles, workers=8, fake=False, progress=None):
    """Download many tiles in parallel. Returns {tile: jpeg bytes} (tiles without imagery are left out)."""
    out, done = {}, 0
    if not fake:                                             # the tile cache never goes to GitHub
        TILE_CACHE.mkdir(parents=True, exist_ok=True)
        (TILE_CACHE / ".gitignore").write_text("*\n")
    with requests.Session() as session, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_tile, t, session, fake=fake): t for t in tiles}
        for fut in as_completed(futures):
            data = fut.result()
            if data is not None:
                out[futures[fut]] = data
            done += 1
            if progress:
                progress(done, len(tiles))
    return {t: out[t] for t in tiles if t in out}           # keep the original order


# ----------------------------------------------------------------------------- OpenStreetMap ground truth
# label shown in the app -> (text given to CLIP, OpenStreetMap tags that count as a correct answer)
TARGETS = {
    "Sports fields": ("sports fields", ["leisure=pitch"]),
    "Stadiums": ("a stadium", ["leisure=stadium"]),
    "Parking lots": ("a parking lot with many cars", ["amenity=parking"]),
    "Swimming pools": ("swimming pools", ["leisure=swimming_pool"]),
    "Farmland": ("farmland", ["landuse=farmland"]),
    "Forest": ("a forest", ["landuse=forest", "natural=wood"]),
    "Lakes and ponds": ("a lake", ["natural=water"]),
    "Industrial areas": ("an industrial area", ["landuse=industrial"]),
    "Cemeteries": ("a cemetery", ["landuse=cemetery"]),
    "Golf courses": ("a golf course", ["leisure=golf_course"]),
    "Railway tracks": ("railway tracks", ["railway=rail"]),
    "Airport runways": ("an airport runway", ["aeroway=runway"]),
}


def overpass_query(tags, bbox):
    s, w, n, e = bbox
    parts = []
    for tag in tags:
        k, v = tag.split("=")
        parts.append(f'way["{k}"="{v}"]({s},{w},{n},{e});')
        parts.append(f'relation["{k}"="{v}"]({s},{w},{n},{e});')
    return f"[out:json][timeout:60];({''.join(parts)});out geom;"


def _geometry_to_shapes(coords, line_buffer):
    from shapely.geometry import LineString, Polygon
    pts = [(p["lon"], p["lat"]) for p in coords]
    if len(pts) >= 4 and pts[0] == pts[-1]:
        poly = Polygon(pts)
        return [poly if poly.is_valid else poly.buffer(0)]
    if len(pts) >= 2:                                        # open way (runway, railway): a thin band
        return [LineString(pts).buffer(line_buffer)]
    return []


def fetch_osm_shapes(tags, bbox, line_buffer=0.00015, timeout=90):
    """OpenStreetMap features with these tags in the box, as shapely shapes in (lon, lat)."""
    r = requests.post(OVERPASS_URL, data={"data": overpass_query(tags, bbox)},
                      headers={"User-Agent": USER_AGENT}, timeout=timeout)
    r.raise_for_status()
    shapes = []
    for el in r.json().get("elements", []):
        if el["type"] == "way" and "geometry" in el:
            shapes += _geometry_to_shapes(el["geometry"], line_buffer)
        elif el["type"] == "relation":
            for m in el.get("members", []):
                if m.get("role") in ("outer", "") and "geometry" in m:
                    shapes += _geometry_to_shapes(m["geometry"], line_buffer)
    return [s for s in shapes if not s.is_empty]


def tile_labels(tiles, shapes, min_tile_fraction=0.10, min_object_fraction=0.5):
    """True for the tiles that really contain the target according to OpenStreetMap.

    A tile counts if the target covers at least 10 % of it, or if at least half of a target lies inside it
    (a small target such as a tennis court or a pool fully inside one tile).
    """
    from shapely.geometry import box
    from shapely.strtree import STRtree
    labels = np.zeros(len(tiles), dtype=bool)
    if not shapes:
        return labels
    tree = STRtree(shapes)
    for i, t in enumerate(tiles):
        s, w, n, e = t.bounds
        tb = box(w, s, e, n)
        for j in tree.query(tb):
            shape = shapes[j]
            inter = shape.intersection(tb).area
            if inter <= 0:
                continue
            if inter / tb.area >= min_tile_fraction or (shape.area > 0 and inter / shape.area >= min_object_fraction
                                                        and shape.area >= 0.02 * tb.area):
                labels[i] = True
                break
    return labels


# ----------------------------------------------------------------------------- ranking
def rank_tiles(tile_emb, text_emb):
    """Cosine similarity of every tile with the query (vectors already normalized), best first."""
    scores = tile_emb @ np.asarray(text_emb).reshape(-1)
    return scores, np.argsort(-scores)


def ranking_metrics(order, labels, k):
    """Precision@k, recall@k and average precision of a ranking, given the OSM labels."""
    labels = np.asarray(labels, dtype=bool)
    hits = labels[order]
    n_pos = int(labels.sum())
    if n_pos == 0:
        return {"n_pos": 0, "P@k": None, "R@k": None, "AP": None}
    k = min(k, len(order))
    curve = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return {"n_pos": n_pos,
            "P@k": float(100 * hits[:k].mean()),
            "R@k": float(100 * hits[:k].sum() / n_pos),
            "AP": float(100 * curve[hits].mean()),
            "chance": float(100 * n_pos / len(labels))}
