"""SKYSEARCH — find things on aerial images with words.

Choose an area on the map, scan it (the aerial images are cut into tiles and encoded by CLIP),
then type what you are looking for: the best tiles are marked on the map, and can be checked
against OpenStreetMap.

    streamlit run app/streamlit_app.py

Written by P1 (extension of the project). Imagery: IGN BD ORTHO (Licence Ouverte). Ground truth: OpenStreetMap.
"""
import base64
import io
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import folium
import numpy as np
from branca.element import MacroElement
from jinja2 import Template
import pandas as pd
import streamlit as st
from folium.plugins import Draw, Geocoder, MousePosition
from streamlit_folium import st_folium

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent))
sys.path.insert(0, str(APP))

from src import geo                                   # noqa: E402
from models import Sensor, available_sensors          # noqa: E402

FAKE_IMAGERY = os.environ.get("SKYSEARCH_FAKE_IMAGERY") == "1"      # tests only
MAX_TILES = 600
CUSTOM = "Custom query…"
GREEN, AMBER, RED, KHAKI, CYAN = "#9BE15D", "#E0A526", "#E0533D", "#B5A77A", "#5FD3E0"

PRESETS = {                                            # name -> (lat, lon, map zoom)
    "Paris 16e · Bois de Boulogne": (48.8560, 2.2530, 16),
    "Saint-Denis · Stade de France": (48.9245, 2.3602, 16),
    "La Défense · Pôle Léonard de Vinci": (48.8960, 2.2360, 16),
    "Orly · airport": (48.7262, 2.3652, 16),
    "Plateau de Saclay · farmland": (48.7110, 2.1650, 16),
    "Marseille · Vieux-Port": (43.2951, 5.3700, 16),
}
RESOLUTIONS = {"WIDE · z17 · ~0.8 m/px": 17, "STANDARD · z18 · ~0.4 m/px": 18, "FINE · z19 · ~0.2 m/px": 19}
DEFAULT_PRESET = next(iter(PRESETS))

st.set_page_config(page_title="SKYSEARCH // Tactical Imagery Retrieval", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(f"<style>{(APP / 'style.css').read_text()}</style>", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("center", PRESETS[DEFAULT_PRESET][:2])      # only changes when "Jump to" is used:
ss.setdefault("zoom", PRESETS[DEFAULT_PRESET][2])         # the rest of the time the map is free
ss.setdefault("jumps", 0)
ss.setdefault("scan", None)
ss.setdefault("emb_cache", {})
ss.setdefault("text_cache", {})


# ============================================================================= helpers
@st.cache_resource(show_spinner=False)
def get_sensor(name):
    return Sensor(name)


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def osm_shapes(target, bbox):
    return geo.fetch_osm_shapes(geo.TARGETS[target][1], bbox)


def text_vector(sensor_name, text):
    key = (sensor_name, text)
    if key not in ss.text_cache:
        ss.text_cache[key] = get_sensor(sensor_name).encode_text([text])[0]
    return ss.text_cache[key]


def readouts(items):
    """items: list of (label, value, small text, style) -> one row of HUD boxes."""
    cells = "".join(f'<div class="readout {cls}"><div class="lbl">{lbl}</div><div class="val">{val}'
                    f'{f" <small>{small}</small>" if small else ""}</div></div>' for lbl, val, small, cls in items)
    st.markdown(f'<div class="readouts">{cells}</div>', unsafe_allow_html=True)


def fmt_coord(lat, lon):
    return f"{abs(lat):.4f}°{'N' if lat >= 0 else 'S'} · {abs(lon):.4f}°{'E' if lon >= 0 else 'W'}"


def view_bbox(map_state, fallback_center, fallback_zoom):
    """The area currently shown on the map (or an estimate before the first interaction)."""
    b = (map_state or {}).get("bounds") or {}
    sw, ne = b.get("_southWest") or {}, b.get("_northEast") or {}
    if sw.get("lat") is not None and ne.get("lat") is not None:
        return sw["lat"], sw["lng"], ne["lat"], ne["lng"]
    lat, lon = fallback_center                         # map about 1000 x 640 px before Leaflet reports it
    mpp = geo.meters_per_pixel(lat, fallback_zoom)
    dlat = 320 * mpp / 111320
    dlon = 500 * mpp / (111320 * math.cos(math.radians(lat)))
    return lat - dlat, lon - dlon, lat + dlat, lon + dlon


def drawn_bbox(map_state):
    d = (map_state or {}).get("last_active_drawing") or {}
    geom = d.get("geometry") or {}
    if geom.get("type") != "Polygon":
        return None
    pts = geom["coordinates"][0]
    lons, lats = [p[0] for p in pts], [p[1] for p in pts]
    return min(lats), min(lons), max(lats), max(lons)


class TidyDraw(MacroElement):
    """Keep only the last rectangle drawn, and remove folium's default 'click = alert()' on drawn shapes."""
    _template = Template("""{% macro script(this, kwargs) %}
        {{ this._parent.get_name() }}.on('draw:created', function (e) {
            e.layer.off('click');
            var fg = drawnItems_{{ this.draw.get_name() }};
            fg.eachLayer(function (l) { if (l !== e.layer) { fg.removeLayer(l); } });
        });
    {% endmacro %}""")

    def __init__(self, draw):
        super().__init__()
        self._name = "TidyDraw"
        self.draw = draw


def jump():
    """'Jump to' is a shortcut, not a fixed zone: it moves the map once, then the list goes back to empty."""
    lat, lon, zoom = PRESETS[ss.jump]
    ss.jumps += 1
    # tiny offsets so that jumping twice to the same place still moves the map (the map only reacts to changes)
    ss.center, ss.zoom = (lat + ss.jumps * 1e-9, lon), zoom + ss.jumps * 1e-6
    ss.jump = None


def base_map():
    """The map itself never changes between reruns (so it is never reloaded); results are added as overlays."""
    lat, lon, zoom = PRESETS[DEFAULT_PRESET]
    m = folium.Map(location=[lat, lon], zoom_start=zoom, tiles=None, control_scale=True, max_zoom=19,
                   prefer_canvas=True)
    folium.TileLayer(tiles=geo.wmts_url(), name="IGN ORTHO 20 cm", max_zoom=19, max_native_zoom=19,
                     attr='Imagery © <a href="https://geoservices.ign.fr/">IGN</a> (Licence Ouverte)').add_to(m)
    folium.TileLayer(tiles=geo.wmts_url(layer=geo.IGN_PLAN, fmt="image/png"), name="IGN PLAN", max_zoom=19,
                     max_native_zoom=19, attr="© IGN", show=False).add_to(m)
    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    draw = Draw(position="topleft", export=False,
                draw_options={"polyline": False, "polygon": False, "circle": False, "marker": False,
                              "circlemarker": False,
                              "rectangle": {"shapeOptions": {"color": AMBER, "weight": 2, "fillOpacity": 0.05}}},
                edit_options={"edit": False})
    draw.add_to(m)
    TidyDraw(draw).add_to(m)
    Geocoder(position="topleft", collapsed=True, add_marker=False).add_to(m)
    MousePosition(position="bottomleft", separator=" · ", prefix="POS", num_digits=5).add_to(m)
    m.get_root().header.add_child(folium.Element("""<style>
      .leaflet-container { background:#0A0D08; font-family:'JetBrains Mono',monospace; }
      .leaflet-bar a, .leaflet-control-layers, .leaflet-control-geocoder, .leaflet-control-mouseposition,
      .leaflet-control-scale-line { background-color:#11170D !important; color:#9BE15D !important;
                                    border-color:#2E3A22 !important; }
      .leaflet-bar a:hover { background-color:#1C2614 !important; }
      .leaflet-control-layers-expanded { color:#D7DCC8 !important; }
      .leaflet-control-geocoder-form input { background:#0A0D08 !important; color:#9BE15D !important; }
      .leaflet-tooltip { background-color:#0A0D08 !important; color:#9BE15D !important; border:1px solid #6B7A3A !important;
                         border-radius:0 !important; box-shadow:none !important; font-family:'JetBrains Mono',monospace;
                         font-size:11px; letter-spacing:.08em; }
      .leaflet-tooltip-left::before { border-left-color:#6B7A3A !important; }
      .leaflet-tooltip-right::before { border-right-color:#6B7A3A !important; }
      .leaflet-tooltip-top::before { border-top-color:#6B7A3A !important; }
      .leaflet-tooltip-bottom::before { border-bottom-color:#6B7A3A !important; }
      .leaflet-control-attribution { background:rgba(10,13,8,.75) !important; color:#8C9478 !important; }
      .leaflet-control-attribution a { color:#B5A77A !important; }
      .hud-cross { position:absolute; left:50%; top:50%; width:34px; height:34px; margin:-17px 0 0 -17px;
                   z-index:450; pointer-events:none; opacity:.8; }
      .hud-cross::before { content:""; position:absolute; left:16px; top:0; width:2px; height:34px; background:#9BE15D; }
      .hud-cross::after  { content:""; position:absolute; top:16px; left:0; height:2px; width:34px; background:#9BE15D; }
    </style>"""))
    m.get_root().html.add_child(folium.Element('<div class="hud-cross"></div>'))
    return m


def overlays(scan, results):
    fg = folium.FeatureGroup(name="overlays")
    if scan:
        s, w, n, e = scan["bbox"]
        folium.Rectangle([[s, w], [n, e]], color=KHAKI, weight=2, dash_array="10 6", fill=False,
                         tooltip=f"AREA OF OPERATIONS · {len(scan['tiles'])} tiles").add_to(fg)
    if results:
        for shape in results.get("shapes", [])[:400]:
            for poly in getattr(shape, "geoms", [shape]):
                if poly.geom_type != "Polygon":
                    continue
                pts = [(y, x) for x, y in poly.simplify(0.00002).exterior.coords]
                folium.Polygon(pts, color=CYAN, weight=1, fill=True, fill_opacity=0.08,
                               tooltip="OpenStreetMap ground truth").add_to(fg)
        for r in results["targets"]:
            s, w, n, e = r["tile"].bounds
            if r["ok"] is None:
                color, status = (AMBER, "PRIORITY") if r["rank"] <= 3 else (GREEN, "")
            else:
                color, status = (GREEN, "CONFIRMED") if r["ok"] else (RED, "FALSE ALARM")
            folium.Rectangle([[s, w], [n, e]], color=color, weight=2, fill=True, fill_opacity=0.15,
                             tooltip=f"TGT-{r['rank']:02d} · match {r['match']:.0f}% {('· ' + status) if status else ''}"
                             ).add_to(fg)
    return fg


def run_scan(bbox, z, sensor_name, source, status_box):
    tiles = geo.tiles_in_bbox(*bbox, z)
    with status_box.container():
        bar = st.progress(0.0, text=f"ACQUIRING IMAGERY · 0/{len(tiles)} TILES")
        t0 = time.perf_counter()
        jpegs = geo.fetch_tiles(tiles, fake=FAKE_IMAGERY,
                                progress=lambda d, n: bar.progress(d / n, text=f"ACQUIRING IMAGERY · {d}/{n} TILES"))
        kept = list(jpegs)
        if not kept:
            st.error("No imagery received for this area (outside France, restricted zone, or no connection).")
            return
        with st.spinner("LOADING SENSOR · the first time, the model weights are downloaded (~600 MB)"):
            sensor = get_sensor(sensor_name)
        todo = [t for t in kept if (sensor_name, t.id) not in ss.emb_cache]
        if todo:
            bar.progress(0.0, text=f"ENCODING · 0/{len(todo)} TILES · {sensor.device.upper()}")
            vecs = sensor.encode_images([jpegs[t] for t in todo], progress=lambda d, n: bar.progress(
                d / n, text=f"ENCODING · {d}/{n} TILES · {sensor.device.upper()}"))
            for t, v in zip(todo, vecs):
                ss.emb_cache[(sensor_name, t.id)] = v
        ss.scan = {"bbox": bbox, "z": z, "tiles": kept, "jpegs": [jpegs[t] for t in kept], "source": source,
                   "emb": np.stack([ss.emb_cache[(sensor_name, t.id)] for t in kept]), "sensor": sensor_name,
                   "requested": len(tiles), "seconds": time.perf_counter() - t0,
                   "time": datetime.now(timezone.utc).strftime("%H:%M:%SZ")}
    st.rerun()


def search(scan, query, target, k, verify):
    scores, order = geo.rank_tiles(scan["emb"], text_vector(scan["sensor"], query))
    lo, hi = float(scores.min()), float(scores.max())
    labels, shapes, metrics, osm_error = None, [], None, None
    if verify and target in geo.TARGETS:
        try:
            shapes = osm_shapes(target, tuple(round(v, 5) for v in scan["bbox"]))
            labels = geo.tile_labels(scan["tiles"], shapes)
            metrics = geo.ranking_metrics(order, labels, k)
        except Exception as e:                         # network problem, Overpass busy...
            osm_error = str(e)
    targets = []
    for rank, i in enumerate(order[:k], start=1):
        tile = scan["tiles"][i]
        targets.append({"rank": rank, "tile": tile, "score": float(scores[i]), "jpeg": scan["jpegs"][i],
                        "match": 100 * (scores[i] - lo) / (hi - lo + 1e-9),
                        "ok": None if labels is None else bool(labels[i])})
    return {"targets": targets, "shapes": shapes, "metrics": metrics, "osm_error": osm_error, "query": query}


def target_cards(results):
    html = []
    for r in results["targets"]:
        lat, lon = r["tile"].center
        b64 = base64.b64encode(r["jpeg"]).decode()
        if r["ok"] is None:
            tag = '<span class="tag pri">PRIORITY</span>' if r["rank"] <= 3 else ""
        else:
            tag = '<span class="tag ok">CONFIRMED</span>' if r["ok"] else '<span class="tag ko">FALSE ALARM</span>'
        link = f"https://www.openstreetmap.org/?mlat={lat:.5f}&mlon={lon:.5f}#map=18/{lat:.5f}/{lon:.5f}"
        html.append(f"""<div class="tgt {'top' if r['rank'] <= 3 else ''}">
            <img src="data:image/jpeg;base64,{b64}"/>
            <div><div class="id">TGT-{r['rank']:02d}{tag}</div>
            <div class="meta">MATCH {r['match']:.0f}% · COS {r['score']:.3f}<br/>
            <a href="{link}" target="_blank">{fmt_coord(lat, lon)}</a></div>
            <div class="bar"><div style="width:{max(r['match'], 3):.0f}%"></div></div></div></div>""")
    st.markdown("".join(html), unsafe_allow_html=True)


def results_csv(results):
    rows = []
    for r in results["targets"]:
        lat, lon = r["tile"].center
        rows.append({"rank": r["rank"], "match_pct": round(r["match"], 1), "cosine": round(r["score"], 4),
                     "lat": round(lat, 6), "lon": round(lon, 6), "tile_zxy": r["tile"].id,
                     "osm_confirmed": r["ok"], "query": results["query"]})
    return pd.DataFrame(rows).to_csv(index=False).encode()


# ============================================================================= header
now = datetime.now(timezone.utc).strftime("%Y-%m-%d · %H:%M UTC")
state = "SCAN COMPLETE" if ss.scan else "AWAITING SCAN"
st.markdown(f"""
<div class="classif">EXERCISE · UNCLASSIFIED · OPEN DATA ONLY · IGN BD ORTHO + OPENSTREETMAP</div>
<div class="hud-header">
  <div><div class="title">◆ SKY<b>SEARCH</b></div>
       <div class="sub">TACTICAL IMAGERY RETRIEVAL · TEXT → AERIAL IMAGE SEARCH WITH CLIP</div></div>
  <div class="right"><span class="status"><span class="dot {'' if ss.scan else 'amber'}"></span>{state}</span><br/>{now}</div>
</div>""", unsafe_allow_html=True)

# ============================================================================= sidebar: the 3 steps
with st.sidebar:
    st.markdown('<div class="brand">◆ MISSION CONTROL</div>', unsafe_allow_html=True)

    st.markdown('<div class="sec"><span>01</span>AREA OF OPERATIONS</div>', unsafe_allow_html=True)
    st.selectbox("Jump to (optional)", list(PRESETS), index=None, key="jump", on_change=jump,
                 placeholder="Pick a place…")
    z = RESOLUTIONS[st.radio("Scan resolution", list(RESOLUTIONS), index=1)]
    zone_slot = st.empty()

    st.markdown('<div class="sec"><span>02</span>SENSOR</div>', unsafe_allow_html=True)
    sensors = available_sensors()
    sensor_name = st.selectbox("Model", sensors, help="The fine-tuned model appears once its weights are in checkpoints/.")
    scan_slot = st.empty()

    st.markdown('<div class="sec"><span>03</span>TARGET</div>', unsafe_allow_html=True)
    target = st.selectbox("Target type", list(geo.TARGETS) + [CUSTOM])
    if target == CUSTOM:
        raw = st.text_input("Describe the target (English)", placeholder="e.g. tennis courts next to trees")
    else:
        raw = geo.TARGETS[target][0]
    template = st.toggle("Prefix “a satellite image of”", value=True)
    k = st.slider("Targets to mark", 5, 50, 15, step=5)
    verify = st.toggle("Verify with OpenStreetMap", value=True, disabled=(target == CUSTOM))
    st.markdown('<div class="credits">Imagery © IGN Géoplateforme, BD ORTHO 20 cm, Licence Ouverte 2.0<br/>'
                'Ground truth © OpenStreetMap contributors (ODbL)<br/>CV &amp; DL project · ESILV A5</div>',
                unsafe_allow_html=True)

query = ""
if raw and raw.strip():
    raw = raw.strip()
    query = raw if (not template or raw.lower().startswith("a satellite image")) else f"a satellite image of {raw}"

# ============================================================================= main panel
scan = ss.scan
results = search(scan, query, target, k, verify and target != CUSTOM) if (scan and query) else None

# The row of readouts is always there (dashes before the first scan): if the page above the map changed,
# Streamlit would reload the map and it would jump back to its starting point.
if scan:
    lat_c = (scan["bbox"][0] + scan["bbox"][2]) / 2
    readouts([("Area", f"{geo.bbox_area_km2(*scan['bbox']):.2f}", "km²", ""),
              ("Tiles scanned", f"{len(scan['tiles'])}", f"/ {scan['requested']}", ""),
              ("Ground resolution", f"{geo.meters_per_pixel(lat_c, scan['z']):.2f}", "m / px", ""),
              ("Sensor", scan["sensor"].split(" · ")[0], "", ""),
              ("Scan time", f"{scan['seconds']:.0f}", f"s · {scan['time']}", "")])
else:
    readouts([("Area", "—", "km²", ""), ("Tiles scanned", "—", "", ""), ("Ground resolution", "—", "m / px", ""),
              ("Sensor", "—", "", ""), ("Scan time", "—", "s", "")])

status_box = st.empty()
col_map, col_tgt = st.columns([2.3, 1], gap="medium")

with col_map:
    with st.container(key="mapframe"):
        st.markdown('<div class="panel-title">LIVE FEED · IGN ORTHOIMAGERY<span>■ draw a rectangle · 🔍 search a place</span></div>',
                    unsafe_allow_html=True)
        map_state = st_folium(base_map(), key="map", height=640, use_container_width=True,
                              center=tuple(ss.center), zoom=ss.zoom, feature_group_to_add=overlays(scan, results),
                              returned_objects=["bounds", "last_active_drawing"])

with col_tgt:
    with st.container(key="targets", height=700):
        st.markdown(f'<div class="panel-title">TARGET LIST<span>{len(results["targets"]) if results else 0} MARKED</span></div>',
                    unsafe_allow_html=True)
        if results:
            st.markdown(f'<div class="query-line">QUERY › <b>{results["query"]}</b></div>', unsafe_allow_html=True)
            target_cards(results)
        elif scan:
            st.markdown('<div class="awaiting"><div class="big">NO QUERY</div>Choose a target type<br/>or write a custom query</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="awaiting"><div class="big">AWAITING SCAN</div>'
                        '① move the map or draw a rectangle<br/>② press SCAN AREA<br/>③ choose a target</div>',
                        unsafe_allow_html=True)

# ----------------------------------------------------------------------------- zone selected on the map
drawn = drawn_bbox(map_state)
with zone_slot.container():
    use_drawn = bool(drawn) and st.radio("Zone", ["Drawn rectangle", "Map view"], horizontal=True) == "Drawn rectangle"
    bbox = drawn if use_drawn else view_bbox(map_state, ss.center, ss.zoom)
    source = "drawn rectangle" if use_drawn else "map view"
    n_tiles = geo.count_tiles(*bbox, z)
    too_big = n_tiles > MAX_TILES
    lat_mid = (bbox[0] + bbox[2]) / 2
    info = (f'ZONE · <b>{source.upper()}</b><br/>AREA · <b>{geo.bbox_area_km2(*bbox):.2f} km²</b><br/>'
            f'TILES · <b>{n_tiles}</b> at z{z} ({geo.meters_per_pixel(lat_mid, z):.2f} m/px)')
    if too_big:
        info += f'<br/><span class="warn">▲ TOO LARGE (max {MAX_TILES}): zoom in or draw a smaller rectangle</span>'
    st.markdown(f'<div class="zone-info">{info}</div>', unsafe_allow_html=True)

with scan_slot.container():
    label = "▶ SCAN AREA" if not (scan and scan["sensor"] != sensor_name) else "▶ RE-SCAN WITH NEW SENSOR"
    if st.button(label, type="primary", disabled=too_big, width="stretch"):
        run_scan(bbox, z, sensor_name, source, status_box)
    if scan and scan["sensor"] != sensor_name:
        st.caption("The search still uses the sensor of the last scan.")

# ----------------------------------------------------------------------------- verification and export
if results:
    m = results["metrics"]
    if results["osm_error"]:
        st.warning(f"OpenStreetMap verification unavailable right now ({results['osm_error'][:120]}).")
    elif m is not None and m["n_pos"] == 0:
        st.info(f"OpenStreetMap lists no “{target.lower()}” in this area: nothing to verify.")
    elif m is not None:
        readouts([("OSM targets in area", f"{m['n_pos']}", "tiles", ""),
                  (f"Precision@{k}", f"{m['P@k']:.0f}", "%", "" if m["P@k"] >= 50 else "amber"),
                  (f"Recall@{k}", f"{m['R@k']:.0f}", "%", ""),
                  ("Average precision", f"{m['AP']:.0f}", "%", ""),
                  ("Chance level", f"{m['chance']:.0f}", "%", "amber")])
        st.markdown(f'<div class="note"><b>Precision@{k}</b>: share of the {k} marked tiles that really contain '
                    f'the target according to OpenStreetMap. <b>Chance level</b>: share of all the tiles of the area '
                    f'that contain it (what random marking would give). Green = confirmed, red = false alarm, '
                    f'cyan = OpenStreetMap ground truth.</div>', unsafe_allow_html=True)
    st.download_button("⬇ EXPORT TARGETS (CSV)", results_csv(results), file_name="skysearch_targets.csv",
                       mime="text/csv", width="stretch")
