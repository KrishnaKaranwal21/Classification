"""
Detect FIXED street objects in equirectangular 360 photos (Insta360 X3 exports):

  * ROADSIDE TREES, each one identified by its TRUNK (numbered, with direction angles)
  * street lights (told apart from plain poles), road signs, direction boards, CCTV cameras
  * the road RIGHT-OF-WAY (ROW: carriageway + footpath + verge) and whether the land along
    it is BUILT (buildings, walls, fences) or UNBUILT (trees, grass, fields, open land)

How it works
  * The panorama is cut into 16 flat views (8 directions x 2 tilts).
  * A SegFormer segmentation model (ADE20K) labels every pixel: tree, road, sidewalk, grass,
    building, wall, car, sky ... The labels of all views are stitched back into ONE
    panorama-wide land-use map.
  * TREES: tree pixels are split into individual trees by their TRUNKS. A trunk is a narrow
    vertical stem of the tree mask that stands on the ground (road / footpath / grass / earth).
    Each trunk "owns" the crown above and around it, so touching crowns become separate
    trees. Trees whose trunk is hidden get an inferred trunk (see HIDDEN TRUNKS below,
    trunk_found = 2); trees with neither fall back to crown-shape splitting (trunk_found = 0).
  * ROADSIDE FILTER: a tree is kept only if its base is within --road-gap-deg of the road
    surface (or inside the ROW); see MAIN-ROAD FILTERS below for every ignore reason.
  * STREET LIGHTS vs POLES: a pole is a street light if lamp-head pixels sit on it, or if
    YOLO-World finds a street light on it. Poles without a lamp stay "pole".
  * ROW: carriageway + footpath + the ground verge connected to them, stopping at the first
    built object. The things just OUTSIDE the ROW boundary are classed built / unbuilt, in
    36 azimuth bins, and summarised for the two sides of the road.
  * HIDDEN TRUNKS: people, vehicles, signboards, walls, fences and bushes have their own
    land-use codes and form an "occluder" map; they are never taken as the ground a trunk
    stands on. Every crown region without a visible trunk is checked: going down from the
    crown along its axis (apex for conifers / palms, else the centre of the lowest crown rows)
    until road / footpath / grass / earth is reached (at most --hidden-trunk-drop x the crown
    width). If that drop is mostly occluder pixels, a hidden trunk is inferred there and the
    crown becomes its own tree (trunk_found = 2, trunk_blocked_by = person / vehicle / wall /
    plant / sign). Palm stems that stop above the ground behind a wall / sign / person / bush
    give an inferred trunk at the stem's lowest point, so neighbouring palms are split.
    Regions that each own a trunk (real or inferred) are never merged.
  * NEUTRAL PIXELS: person / vehicle pixels are neither road nor building. The roadside and
    built-up filters look THROUGH them to the ground below a tree's foot.
  * VIEW SEAMS: where two flat views meet, the tree masks of both views are OR-ed in a thin
    band and closed morphologically, so one crown is not cut in two at a view border.
  * MAIN-ROAD FILTERS (trees): a tree is IGNORED (trees_ignored.csv, with the reason) if
      far_from_road       its base is farther than --road-gap-deg from road / footpath and
                          it is outside the ROW
      background_horizon  its foot is less than --min-foot-depr-deg below the horizon
                          (distant background; the next photo along the road sees it closer)
      inside_built        the ground right below its foot is building / wall / fence
      behind_barrier      a wall, building or fence lies between its foot and the road:
                          rays are cast down from the foot to the road and even the clearest
                          one is >= --barrier-tol built pixels (--no-barrier-check = off)
      no_trunk            with --trunk-only, no real or inferred trunk
  * Ignored on purpose: cones, vehicles, people, short/garden lamps.
  * MAIN-ROAD FILTER (street lights): only TALL street lights (--light-min-height-frac) whose
    foot stands on the road corridor (carriageway / footpath / ROW) are kept. Plain poles are
    dropped (--keep-poles brings them back). Objects seen in two overlapping views are counted
    once (seen_in lists the views).
  * BUILT-UP FILTER (trees AND street lights): anything whose foot stands on / behind a
    building, wall or fence (inside a compound) is dropped (--keep-built switches it off,
    --built-tol sets how strict it is).

Prepared for the road-level merge (not done yet)
  * --road-no (or --road-map CSV image,road_no, or file names like R12_xxx.jpg) is stored in
    every CSV row and in every output file name (R12_T1_...).
  * Every photo is processed on its own into its own folder; every object has a stable
    per-photo id (<prefix>_T01 tree, _X01 ignored tree, _L01 street light, _S01 road sign,
    _B01 direction board, _C01 camera, _P01 pole) and its direction angles.
  * Each photo's road axis bearing, GPS / heading (if in EXIF / XMP) and settings go to
    <prefix>_meta.json and images.csv.

Angles: azimuth -180..180 deg, 0 = panorama centre column, +90 = right; elevation +90 up,
0 = horizon (assumes a levelled panorama, as Insta360 exports are).

Setup (inside your venv):
    pip install transformers torch py360convert opencv-python-headless pillow numpy \
                ultralytics truststore scikit-image scipy

Usage:
    python detect_street_objects.py --input T1.jpg --output results/ --insecure --road-no 12
    python detect_street_objects.py --input photos/ --output results/ --insecure \
           --road-map roads.csv --camera-height 2.5 --show-skipped

Outputs: <output>/<prefix>/ per photo (prefix = R<road>_<photo>, or <photo> without a road)
    <prefix>_trees_pano.jpg    panorama, roadside trees T01, T02 .. (real trunks white;
                               inferred hidden trunks dashed yellow, "T02 (hidden)"), street
                               lights L01 ..; with --show-skipped ignored trees outlined and
                               labelled "X03 barrier" in the colour of their reason
    <prefix>_row_pano.jpg      land-use / ROW map with built / unbuilt per bearing strip
    <prefix>_roads_pano.jpg    roads-only map: carriageway, footpath, verge, ROW outline,
                               road axis bearing, sides A / B, street lights
    views/<prefix>_yXX_pYY_det.jpg   the 16 flat views, annotated
    <prefix>_trees.csv         roadside trees (id, angles, size, road gap, in_row, foot angles,
                               barrier share, trunk found 1 real / 2 inferred / 0 none)
    <prefix>_trees_ignored.csv ignored trees, same columns + reason
    <prefix>_detections.csv    street lights, signs, direction boards, cameras (+ poles)
    <prefix>_row_summary.csv   road axis, area shares, frontage per side, widths (m)
    <prefix>_row_frontage.csv  built / unbuilt / mixed per 10 deg bearing bin
    <prefix>_meta.json         road no, road axis, GPS / heading, counts, settings
  <output>/trees.csv, trees_ignored.csv, detections.csv, row_summary.csv, row_frontage.csv,
  images.csv : all photo folders in <output> concatenated (rebuilt on every run)

Tuning
    Roadside filter : --road-gap-deg 10 (keep more) / 3 (only trees at the kerb),
                      --barrier-tol 0.4 (laxer) / 0.15 (stricter), --no-barrier-check,
                      --min-foot-depr-deg 1 (keep farther trees) / 0 (off), --all-trees
    Trunks          : --trunk-merge 2.0 joins forked / multi-stem trunks into one tree,
                      --trunk-only, --no-trunks, --no-infer-trunk, --hidden-trunk-drop 1.5
    ROW             : --row-verge-deg 12, or --camera-height 2.5 --row-verge-m 10
    Crown fallback  : raise --merge-ratio (0.85) if touching trees merge, lower (0.55) if
                      single trees are cut up
"""
# --- silence noisy library warnings: must run BEFORE torch / transformers / ultralytics ---
import os
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.jit.load.*")
warnings.filterwarnings("ignore", message=".*torch.jit.load.*")          # any category
warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
if not os.environ.get("HF_TOKEN") and os.environ.get("HUGGING_FACE_HUB_TOKEN"):
    os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"]

import argparse
import colorsys
import csv
import json
import re
import ssl
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

try:  # use macOS system certificates if possible
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import cv2
import numpy as np
import py360convert
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
YAWS = list(range(-180, 180, 45))
PITCHES = [0, 25]
VIEWS = [(yaw, pitch) for pitch in PITCHES for yaw in YAWS]
FOV = 90
VIEW_SIZE = 1280
SEG_INPUT = 1024
PANO_W, PANO_H = 4096, 2048          # working resolution of the panorama-wide tree map
PAD = 640                            # wrap-around padding (px) so trees at the seam stay whole

TREE_NAMES = {"tree", "palm", "palm tree"}
# --- land-use classes (ADE20K names; the first word or any synonym of a class matches) ---
CARRIAGEWAY_NAMES = {"road"}
FOOTPATH_NAMES = {"sidewalk", "pavement", "path"}
GROUND_NAMES = {"grass", "earth", "field", "sand", "dirt track", "land",
                "hill", "mountain", "rock"}                      # unbuilt ground / verge
WATER_NAMES = {"water", "river", "lake", "sea"}
BUILT_NAMES = {"building", "edifice", "house", "skyscraper", "hovel", "tower",
               "bridge", "booth", "awning", "windowpane", "door"}
WALL_NAMES = {"wall"}
FENCE_NAMES = {"fence"}
BUSH_NAMES = {"plant", "flora", "bush", "shrub"}                # bushes / hedges
PERSON_NAMES = {"person"}
VEHICLE_NAMES = {"car", "truck", "bus", "van", "bicycle", "minibike", "motorbike"}
SIGN_NAMES = {"signboard"}
SKY_NAMES = {"sky"}
PALM_NAMES = {"palm", "palm tree"}
(LU_OTHER, LU_ROAD, LU_FOOTPATH, LU_GROUND, LU_BUILT, LU_TREE, LU_SKY, LU_WATER,
 LU_PERSON, LU_VEHICLE, LU_WALL, LU_FENCE, LU_BUSH, LU_SIGN) = range(14)
BUILT_CODES = (LU_BUILT, LU_WALL, LU_FENCE)            # "built" for ROW / frontage / filters
UNBUILT_CODES = (LU_TREE, LU_GROUND, LU_WATER, LU_BUSH)
MOVER_CODES = (LU_PERSON, LU_VEHICLE)                  # neutral for the tree / light filters
TRUNK_BASE_CODES = (LU_ROAD, LU_FOOTPATH, LU_GROUND)   # what a trunk can stand on
OCC_NAMES = ["", "person", "vehicle", "wall", "plant", "sign"]
OCCLUDER_OF = {LU_PERSON: "person", LU_VEHICLE: "vehicle", LU_WALL: "wall",
               LU_FENCE: "wall", LU_BUSH: "plant", LU_SIGN: "sign"}

DEFAULT_ROAD_GAP_DEG = 6.0           # max angular gap between a tree's base and the road
DEFAULT_ROW_VERGE_DEG = 8.0          # ROW verge limit when the camera height is unknown
ROW_WINDOW_M = 15.0                  # ROW widths use the road within +-this along the axis
DEFAULT_ROW_VERGE_M = 10.0           # ROW verge limit (m beyond footpath) with camera height
FRONT_RING_PX = 30                   # how far outside the ROW edge we look (panorama px)
FRONT_MIN_PX = 300                   # fewer ring pixels than this in a bin -> "none"
FRONT_BINS = 36                      # 10 degrees per bin
ALONG_ROAD_DEG = 15                  # bins this close to the road axis are not "sides"

TRUNK_CONTACT_PX = 6                 # how close to the ground a trunk base must be
TRUNK_MIN_W_PX = 6                   # trunk thickness range (panorama px)
TRUNK_MAX_W_PX = 260
TRUNK_MIN_FILL = 0.6                 # stem must be solid ...
TRUNK_MAX_SIDE_FILL = 0.4            # ... and free of foliage on both sides
TRUNK_VERT_SCALE = 0.3               # crown pixels belong to the trunk below them (x-distance
                                     # counts more than y-distance)
LAMP_REACH_PX = 12                   # lamp-head pixels this close to a pole belong to it
LAMP_MIN_PX = 40
LIGHT_NAMES = {"streetlight", "street lamp", "street light", "lamp post"}
POLE_NAMES = {"pole"}

POLE_MIN_HEIGHT_FRAC = 0.22          # tall poles only
LIGHT_MIN_HEIGHT_FRAC = 0.30         # street lights must be this tall (fraction of a view) to count
LIGHT_ROAD_GAP_DEG = 4.0             # a light's foot must be this close to the road corridor
BUILT_BAND_PX = 20                   # how far below a foot we look for building / wall pixels
BUILT_TOL = 0.30                     # share of built pixels below a foot that marks "inside buildings"
LIGHT_DEDUP_DEG = 2.0                # same light seen in two views: merge within this bearing
POLE_MIN_ASPECT = 3.0                # and thin (height / width)
IGNORE_BELOW_FRAC = 0.88             # ignore blobs in the bottom of a view (road, tripod)

TREE_MIN_AREA_PX = 1200              # smallest tree (in the 4096x2048 panorama)
TREE_MIN_RADIUS_PX = 5               # tree core must be at least this thick

HIDDEN_DROP_FACTOR = 1.5             # max drop below a crown to the ground (x crown width)
HIDDEN_OCC_FRAC = 0.5                # share of occluder pixels on the drop -> trunk is hidden
HIDDEN_MIN_ROWS = 3                  # a drop shorter than this is not a hidden trunk
STEM_MIN_ASPECT = 3.0                # palm / hidden stem: visible height >= this x width
STEM_MAX_ASPECT = 40.0               # how far up a stem is followed (x width)
INFER_MIN_AREA_PX = TREE_MIN_AREA_PX // 2   # smallest crown region that may get a trunk
INFER_MIN_HEIGHT_FRAC = 0.5          # crown height >= this x width (not a flat side lobe)
APEX_TOP_FRAC = 0.35                 # top 15% of the crown narrower than this -> pointed crown
INFER_BAND_FRAC = 0.04               # half-width of the drop column (x crown width)
INFER_MIN_SEP_FRAC = 0.5             # no inferred trunk this close to a known trunk (x width)
INFER_DEDUP_FRAC = 0.35              # inferred trunks this close in one blob are one tree

SEAM_BAND_PX = 10                    # half-width of the band around view borders ...
SEAM_CLOSE_PX = 15                   # ... in which the tree mask is OR-blended and closed

# barrier between a tree's foot and the road (wall / building / fence -> inside a compound)
DEFAULT_BARRIER_TOL = 0.25           # share of built pixels on the clearest path foot -> road
BARRIER_MIN_PX = 4                   # fewer built pixels than this on a path is never a barrier
BARRIER_RAY_DEG = range(-60, 61, 10) # rays cast from the foot (0 = straight down in the image)
BARRIER_MAX_LEN_PX = 700             # rays stop after this many panorama px
# distant background trees: foot must be at least this far below the horizon
DEFAULT_MIN_FOOT_DEPR_DEG = 2.0      # ~70 m at 2.5 m camera height; the next photo covers it
OBJ_DEDUP_DEG = 2.0                  # signs / cameras seen in two views: merge within this

# why a tree was ignored (code -> (name, label on the image, RGB outline colour))
SKIP_REASONS = {
    1: ("far_from_road", "far", (170, 170, 170)),
    2: ("background_horizon", "horizon", (120, 180, 255)),
    3: ("inside_built", "built", (235, 60, 60)),
    4: ("behind_barrier", "barrier", (255, 80, 220)),
    5: ("no_trunk", "no trunk", (240, 240, 240)),
}
SKIP_CODE = {v[0]: k for k, v in SKIP_REASONS.items()}

# object id letters (per image): <prefix>_T01 tree, _X01 ignored tree, _L01 light ...
ID_LETTER = {"street_light": "L", "pole": "P", "road_sign": "S", "direction_sign": "B",
             "camera": "C"}

YOLO_PROMPTS = {
    "road sign":            ("road_sign", 0.20),
    "street light":         ("street_light", 0.20),
    "lamp post":            ("street_light", 0.20),
    "traffic sign":         ("road_sign", 0.20),
    "direction sign board": ("direction_sign", 0.15),
    "cctv camera":          ("camera", 0.15),
    "camera pole":          ("camera", 0.15),
}
YOLO_CLASSES = list(YOLO_PROMPTS.keys())

CARRIAGEWAY_RGB, FOOTPATH_RGB, VERGE_RGB = (70, 120, 255), (255, 215, 0), (0, 200, 200)
HIDDEN_RGB = (255, 230, 0)           # dashed outline of inferred (hidden) trunks

COLORS = {  # RGB
    "street_light": (255, 140, 0), "pole": (0, 130, 200),
    "road_sign": (230, 25, 75), "direction_sign": (145, 30, 180), "camera": (20, 20, 20),
}


def tree_color(i):
    r, g, b = colorsys.hsv_to_rgb((i * 0.61803) % 1.0, 0.75, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


# ----------------------------------------------------------------------------
# Geometry: flat view <-> equirectangular panorama
# ----------------------------------------------------------------------------
def view_axes(yaw, pitch):
    y, p = np.radians(yaw), np.radians(pitch)
    f = np.array([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)])
    r = np.array([np.cos(y), 0.0, -np.sin(y)])
    u = np.array([-np.sin(p) * np.sin(y), np.cos(p), -np.sin(p) * np.cos(y)])
    return f, r, u


def view_to_pano_index(yaw, pitch, size):
    """For every pixel of a flat view: the (column, row) of the same direction in the pano."""
    f, r, u = view_axes(yaw, pitch)
    t = np.tan(np.radians(FOV / 2))
    j = ((np.arange(size) + 0.5) / size * 2 - 1) * t
    i = (1 - (np.arange(size) + 0.5) / size * 2) * t
    X, Y = np.meshgrid(j, i)
    d = f[None, None] + X[..., None] * r + Y[..., None] * u
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    az = np.arctan2(d[..., 0], d[..., 2])
    el = np.arcsin(np.clip(d[..., 1], -1, 1))
    pu = ((az / (2 * np.pi) + 0.5) * PANO_W).astype(np.int32) % PANO_W
    pv = np.clip(((0.5 - el / np.pi) * PANO_H).astype(np.int32), 0, PANO_H - 1)
    return pu, pv


class PanoGrid:
    """Which flat view 'owns' each panorama pixel, and where that pixel sits in the view."""

    def __init__(self):
        az = (np.arange(PANO_W) + 0.5) / PANO_W * 2 * np.pi - np.pi
        el = np.pi / 2 - (np.arange(PANO_H) + 0.5) / PANO_H * np.pi
        AZ, EL = np.meshgrid(az, el)
        d = np.stack([np.cos(EL) * np.sin(AZ), np.sin(EL), np.cos(EL) * np.cos(AZ)], -1)
        d = d.astype(np.float32)
        best = np.full((PANO_H, PANO_W), -2.0, np.float32)
        second = np.full((PANO_H, PANO_W), -2.0, np.float32)
        owner = np.zeros((PANO_H, PANO_W), np.int8)
        owner2 = np.zeros((PANO_H, PANO_W), np.int8)       # second-best view of every pixel
        for k, (yaw, pitch) in enumerate(VIEWS):
            f = view_axes(yaw, pitch)[0].astype(np.float32)
            dot = d @ f
            better = dot > best
            better2 = ~better & (dot > second)
            second = np.where(better, best, np.where(better2, dot, second))
            owner2 = np.where(better, owner, np.where(better2, k, owner2)).astype(np.int8)
            best[better] = dot[better]
            owner[better] = k
        # band around the borders between views (where flat-view labels can disagree)
        border = np.zeros((PANO_H, PANO_W), bool)
        dx = owner[:, :-1] != owner[:, 1:]
        border[:, :-1] |= dx
        border[:, 1:] |= dx
        dy = owner[:-1, :] != owner[1:, :]
        border[:-1, :] |= dy
        border[1:, :] |= dy
        k_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SEAM_BAND_PX + 1,) * 2)
        self.seam_band = cv2.dilate(border.astype(np.uint8), k_) > 0
        t = np.tan(np.radians(FOV / 2))
        self.maps = []       # per view: flat indices into the pano, and (row, col) in the view
        self.maps2 = []      # same, for seam-band pixels where the view is the second best
        self.view_uv = []    # per view: for each view pixel, its pano (u, v)

        def project(sel, f, r, u):
            dk = d[sel]
            zc = dk @ f
            xc, yc = dk @ r, dk @ u
            with np.errstate(divide="ignore", invalid="ignore"):
                col = (xc / zc / t * 0.5 + 0.5) * VIEW_SIZE
                row = (0.5 - yc / zc / t * 0.5) * VIEW_SIZE
            ok = (zc > 0.05) & (col >= 0) & (col < VIEW_SIZE) & (row >= 0) & (row < VIEW_SIZE)
            flat = np.flatnonzero(sel.ravel())[ok]
            return flat, row[ok].astype(np.int32), col[ok].astype(np.int32)

        for k, (yaw, pitch) in enumerate(VIEWS):
            f, r, u = (a.astype(np.float32) for a in view_axes(yaw, pitch))
            self.maps.append(project(owner == k, f, r, u))
            self.maps2.append(project(self.seam_band & (owner2 == k) & (owner != k), f, r, u))
            self.view_uv.append(view_to_pano_index(yaw, pitch, VIEW_SIZE))
        del d, best, second, owner, owner2


# ----------------------------------------------------------------------------
# 360 -> flat views
# ----------------------------------------------------------------------------
def split_panorama(pano):
    for yaw, pitch in VIEWS:
        view = py360convert.e2p(pano, fov_deg=FOV, u_deg=yaw, v_deg=pitch,
                                out_hw=(VIEW_SIZE, VIEW_SIZE), mode="bilinear")
        yield yaw, pitch, view.astype(np.uint8)


# ----------------------------------------------------------------------------
# SSL helper for model downloads (only used with --insecure)
# ----------------------------------------------------------------------------
def disable_ssl_verify():
    ssl._create_default_https_context = ssl._create_unverified_context
    os.environ["CURL_CA_BUNDLE"] = ""


# ----------------------------------------------------------------------------
# Road numbers, per-image ids, angles, photo metadata (for the later road-level merge)
# ----------------------------------------------------------------------------
ROAD_IN_NAME = re.compile(r"(?i)(?:^|[_\-\s])(?:R|road)[_\-]?(\d+[A-Za-z]?)(?=$|[_\-\s])")


def load_road_map(path):
    """CSV with columns image,road_no (image = file name or stem) -> {name: road_no}."""
    out = {}
    if not path:
        return out
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            img = (r.get("image") or "").strip()
            road = (r.get("road_no") or "").strip()
            if img and road:
                out[img] = road
                out[Path(img).stem] = road
    return out


def resolve_road_no(f, args, road_map):
    """Road number of a photo: --road-no > --road-map CSV > file name (R12_..., road-12_...)."""
    def norm(r):               # "R12" / "road-12" / "12" -> "12"; other names kept as given
        r = str(r).strip()
        return re.sub(r"(?i)^r(oad)?[_\-\s]?(?=\d)", "", r)

    if args.road_no:
        return norm(args.road_no)
    if f.name in road_map or f.stem in road_map:
        return norm(road_map.get(f.name, road_map.get(f.stem)))
    m = ROAD_IN_NAME.search(f.stem)
    return m.group(1) if m else ""


def image_prefix(stem, road_no):
    """File / id prefix of one photo: 'R12_T1' with a road number, else 'T1'."""
    if not road_no:
        return stem
    road = re.sub(r"[^A-Za-z0-9\-]+", "-", road_no).strip("-")
    tag = road if re.match(r"(?i)^r(oad)?[_\-]?\d", road) else f"R{road}"
    m = ROAD_IN_NAME.search(stem)
    if m and m.group(1).lower() == re.sub(r"(?i)^r(oad)?[_\-]?", "", road).lower():
        return stem                                     # the file name already carries it
    return f"{tag}_{stem}"


def uv_to_az(u):
    """Panorama column (PANO_W grid) -> azimuth deg, -180..180, 0 = panorama centre."""
    return round(float((u + 0.5) / PANO_W * 360 - 180), 2)


def uv_to_el(v):
    """Panorama row (PANO_H grid) -> elevation deg, +90 up, 0 = horizon."""
    return round(float(90 - (v + 0.5) * 180.0 / PANO_H), 2)


def _rational(x):
    try:
        return float(x)
    except Exception:
        return float(x[0]) / float(x[1]) if x[1] else 0.0


def photo_metadata(f, pil):
    """GPS position / time from EXIF and the panorama heading from XMP (if the camera wrote
    them). Needed later to place each photo on the road map; empty values if absent."""
    meta = {"gps_lat": None, "gps_lon": None, "gps_alt_m": None, "datetime": None,
            "pano_heading_deg": None, "heading_source": None}
    try:
        exif = pil.getexif()
        meta["datetime"] = exif.get(36867) or exif.get(306)
        gps = exif.get_ifd(0x8825)
        if gps and 2 in gps and 4 in gps:
            def dms(v):
                return _rational(v[0]) + _rational(v[1]) / 60 + _rational(v[2]) / 3600
            lat, lon = dms(gps[2]), dms(gps[4])
            if str(gps.get(1, "N")).upper().startswith("S"):
                lat = -lat
            if str(gps.get(3, "E")).upper().startswith("W"):
                lon = -lon
            if abs(lat) < 1e-6 and abs(lon) < 1e-6:
                raise ValueError("no GPS fix (camera wrote 0, 0)")
            meta["gps_lat"], meta["gps_lon"] = round(lat, 7), round(lon, 7)
            if 6 in gps:
                meta["gps_alt_m"] = round(_rational(gps[6]), 1)
            if 17 in gps:                               # GPSImgDirection
                meta["pano_heading_deg"] = round(_rational(gps[17]), 1)
                meta["heading_source"] = "exif_GPSImgDirection"
    except Exception:
        pass
    if meta["pano_heading_deg"] is None:              # GPano XMP (Insta360 / Google)
        try:
            with open(f, "rb") as fh:
                head = fh.read(512 * 1024)
            m = re.search(rb"PoseHeadingDegrees(?:=\"|>)\s*(-?[\d.]+)", head)
            if m:
                meta["pano_heading_deg"] = round(float(m.group(1)), 1)
                meta["heading_source"] = "xmp_GPano_PoseHeadingDegrees"
        except Exception:
            pass
    return meta
    os.environ["REQUESTS_CA_BUNDLE"] = ""
    try:
        import requests
        from huggingface_hub import configure_http_backend

        def factory():
            s = requests.Session()
            s.verify = False
            return s
        configure_http_backend(backend_factory=factory)
    except Exception:
        pass
    try:
        import httpx
        from huggingface_hub import set_client_factory
        set_client_factory(lambda: httpx.Client(verify=False, follow_redirects=True))
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Semantic segmentation
# ----------------------------------------------------------------------------
class Segmenter:
    def __init__(self, model_name, device):
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(device).eval()
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        norm = {i: n.split(",")[0].strip().lower() for i, n in id2label.items()}
        full = {i: [t.strip().lower() for t in n.split(",")] for i, n in id2label.items()}

        def ids_for(names):
            return [i for i in id2label if norm[i] in names or any(t in names for t in full[i])]

        self.tree_ids = ids_for(TREE_NAMES)
        self.light_ids = ids_for(LIGHT_NAMES)
        self.pole_ids = ids_for(POLE_NAMES)
        self.road_ids = ids_for(CARRIAGEWAY_NAMES)
        self.palm_ids = [i for i in ids_for(PALM_NAMES) if i in self.tree_ids]
        # lookup table: ADE20K class id -> land-use code
        lut = np.zeros(max(id2label) + 1, np.int8)
        groups = (("road", LU_ROAD, CARRIAGEWAY_NAMES), ("footpath", LU_FOOTPATH, FOOTPATH_NAMES),
                  ("ground", LU_GROUND, GROUND_NAMES), ("water", LU_WATER, WATER_NAMES),
                  ("built", LU_BUILT, BUILT_NAMES), ("wall", LU_WALL, WALL_NAMES),
                  ("fence", LU_FENCE, FENCE_NAMES), ("bush", LU_BUSH, BUSH_NAMES),
                  ("person", LU_PERSON, PERSON_NAMES), ("vehicle", LU_VEHICLE, VEHICLE_NAMES),
                  ("signboard", LU_SIGN, SIGN_NAMES), ("sky", LU_SKY, SKY_NAMES))
        for gname, code, names in groups:
            ids = ids_for(names)
            lut[ids] = code
            print(f"land-use {gname:9s}->", [norm[i] for i in ids])
        lut[self.tree_ids] = LU_TREE
        self.lu_lut = lut
        print("segmentation classes ->",
              "tree:", [id2label[i] for i in self.tree_ids],
              "| light:", [id2label[i] for i in self.light_ids],
              "| pole:", [id2label[i] for i in self.pole_ids])
        if not self.road_ids:
            raise SystemExit("No road class found in this model; cannot find the road, the "
                             "ROW or roadside trees.")
        if not self.tree_ids or not (self.light_ids or self.pole_ids):
            hits = [n for n in id2label.values()
                    if any(k in n.lower() for k in ("tree", "palm", "pole", "light", "lamp"))]
            raise SystemExit(f"Could not find expected classes in this model. Candidates: {hits}")

    def landuse(self, label_map):
        """ADE20K label map -> land-use codes (LU_*)."""
        return self.lu_lut[label_map]

    def predict(self, view_rgb):
        torch = self.torch
        h, w = view_rgb.shape[:2]
        img = cv2.resize(view_rgb, (SEG_INPUT, SEG_INPUT), interpolation=cv2.INTER_AREA)
        inputs = self.processor(images=img, return_tensors="pt", do_resize=False)
        with torch.no_grad():
            logits = self.model(pixel_values=inputs["pixel_values"].to(self.device)).logits
            logits = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear",
                                                     align_corners=False)
            return logits.argmax(1)[0].cpu().numpy().astype(np.int32)


# ----------------------------------------------------------------------------
# Poles / street lights (per view)
# ----------------------------------------------------------------------------
def extract_poles(label_map, light_ids, pole_ids, size):
    inst = []
    light_mask = np.isin(label_map, light_ids)
    pole_mask = np.isin(label_map, pole_ids) | light_mask
    pole_mask = cv2.morphologyEx(pole_mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                 np.ones((25, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pole_mask, connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 150 or y > IGNORE_BELOW_FRAC * size:
            continue
        if h < POLE_MIN_HEIGHT_FRAC * size or (h / max(w, 1)) < POLE_MIN_ASPECT:
            continue  # short / thick things (garden lamps, bollards, fences) are dropped
        comp = lab == i
        has_lamp = False
        if light_ids:
            # the lamp head is only a small part of a pole, so count lamp pixels on the pole
            # or right next to it (a ratio of the whole pole area would miss most lamps)
            near = light_mask[max(y - LAMP_REACH_PX, 0):y + h + LAMP_REACH_PX,
                              max(x - LAMP_REACH_PX, 0):x + w + LAMP_REACH_PX]
            has_lamp = int(near.sum()) >= LAMP_MIN_PX
        inst.append({"label": "street_light" if has_lamp else "pole",
                     "box": (x, y, x + w, y + h), "area": area, "mask": comp})
    return inst


def reconcile_lights(pole_insts, yolo_insts, size=VIEW_SIZE):
    """A pole with a YOLO street-light box on / beside it becomes a street light. YOLO lights
    that match no pole are kept as street lights when they are tall enough or confident."""
    lights = [d for d in yolo_insts if d["label"] == "street_light"]
    others = [d for d in yolo_insts if d["label"] != "street_light"]
    used = set()
    for p in pole_insts:
        px1, py1, px2, py2 = p["box"]
        for k, l in enumerate(lights):
            lx1, ly1, lx2, ly2 = l["box"]
            if not (lx2 < px1 - 60 or lx1 > px2 + 60 or ly2 < py1 - 40 or ly1 > py2):
                p["label"] = "street_light"
                used.add(k)
    extra = [l for k, l in enumerate(lights) if k not in used
             and ((l["box"][3] - l["box"][1]) >= 0.12 * size or l["conf"] >= 0.35)]
    return pole_insts + extra + others


# ----------------------------------------------------------------------------
# Trees: stitch -> split -> number
# ----------------------------------------------------------------------------
def stitch_map(grid, view_maps, dtype=bool, blend=False):
    """Stitch one map per flat view (mask or label codes) into one panorama-wide map.
    blend=True (masks only): in the thin band along view borders a pixel is set when EITHER
    of the two nearest views says so, so a crown is not cut where two views meet."""
    pano = np.zeros(PANO_H * PANO_W, dtype)
    for (flat, rows, cols), m in zip(grid.maps, view_maps):
        pano[flat] = m[rows, cols]
    if blend and dtype is bool:
        for (flat, rows, cols), m in zip(grid.maps2, view_maps):
            pano[flat] |= m[rows, cols]
    return pano.reshape(PANO_H, PANO_W)


def wrap_pad(a):
    """Pad left/right with the opposite edge so objects on the 360 seam stay whole."""
    return np.concatenate([a[:, -PAD:], a, a[:, :PAD]], axis=1)


def smooth_view_seams(mask, band, k=SEAM_CLOSE_PX):
    """Close small gaps / straight cut lines of a stitched mask, but only near view borders."""
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(wrap_pad(mask).astype(np.uint8), cv2.MORPH_CLOSE, ker)
    closed = closed[:, PAD:PAD + PANO_W] > 0
    return mask | (closed & band)


def occluder_map(lu):
    """Land-use map -> occluder category map (index into OCC_NAMES; 0 = no occluder)."""
    occ = np.zeros(lu.shape, np.int8)
    for code, name in OCCLUDER_OF.items():
        occ[lu == code] = OCC_NAMES.index(name)
    return occ


def run_below(mask):
    """run[y, x] = how many consecutive True pixels follow pixel (y, x) straight below it."""
    run = np.zeros(mask.shape, np.int32)
    for y in range(mask.shape[0] - 2, -1, -1):
        run[y] = np.where(mask[y + 1], run[y + 1] + 1, 0)
    return run


def iter_regions(lab_img):
    """Yield (label, ys, xs) for every label > 0 of a label image."""
    ys_all, xs_all = np.nonzero(lab_img)
    if len(ys_all) == 0:
        return
    labels_all = lab_img[ys_all, xs_all]
    order = np.argsort(labels_all, kind="stable")
    ys_all, xs_all, labels_all = ys_all[order], xs_all[order], labels_all[order]
    bounds = np.flatnonzero(np.diff(labels_all)) + 1
    for lab, ys, xs in zip(labels_all[np.r_[0, bounds]], np.split(ys_all, bounds),
                           np.split(xs_all, bounds)):
        yield int(lab), ys, xs


def region_of(lab_img, t):
    """The region label most of a trunk's seed pixels fall in (0 if none)."""
    v = lab_img[t["ys"], t["xs"]]
    v = v[v > 0]
    return int(np.bincount(v).argmax()) if v.size else 0


def merge_shallow_splits(ws, dist, ratio, protected=None):
    """Merge neighbouring regions whose connecting 'neck' is nearly as wide as the smaller
    crown (= they are really one tree). Scale-independent: works for small and huge trees.
    Two regions that EACH own a trunk (labels in `protected`, real or inferred) are never
    merged; regions without a trunk keep the old behaviour."""
    n = int(ws.max())
    if n < 2:
        return ws
    peak = np.zeros(n + 1, np.float32)
    np.maximum.at(peak, ws.ravel(), dist.ravel())
    pairs_a, pairs_b, sad = [], [], []
    for a, b, da, db in ((ws[:, :-1], ws[:, 1:], dist[:, :-1], dist[:, 1:]),
                         (ws[:-1, :], ws[1:, :], dist[:-1, :], dist[1:, :])):
        m = (a != b) & (a > 0) & (b > 0)
        x, y = a[m], b[m]
        pairs_a.append(np.minimum(x, y)); pairs_b.append(np.maximum(x, y))
        sad.append(np.minimum(da[m], db[m]))
    A, B, S = np.concatenate(pairs_a), np.concatenate(pairs_b), np.concatenate(sad)
    if len(A) == 0:
        return ws
    key = A.astype(np.int64) * (n + 1) + B
    order = np.argsort(key, kind="stable")
    key, S = key[order], S[order]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    saddle = np.maximum.reduceat(S, starts)
    ukey = key[starts]
    parent = np.arange(n + 1)
    has_trunk = np.zeros(n + 1, bool)
    for p in (protected or ()):
        if 0 < p <= n:
            has_trunk[p] = True

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for k, sd in zip(ukey, saddle):
        a, b = int(k // (n + 1)), int(k % (n + 1))
        if sd >= ratio * min(peak[a], peak[b]):
            ra, rb = find(a), find(b)
            if ra == rb or (has_trunk[ra] and has_trunk[rb]):
                continue
            parent[ra] = rb
            has_trunk[rb] |= has_trunk[ra]
    remap = np.array([find(i) for i in range(n + 1)])
    return remap[ws]


def road_distance_map(road_mask):
    """Distance (in panorama px) from every pixel to the nearest road pixel, wrap-padded
    the same way as the tree mask so trees at the seam are measured correctly."""
    r = cv2.morphologyEx(wrap_pad(road_mask).astype(np.uint8), cv2.MORPH_OPEN,
                         np.ones((3, 3), np.uint8))
    if not r.any():
        return np.full(r.shape, 1e6, np.float32)
    return cv2.distanceTransform((1 - r).astype(np.uint8), cv2.DIST_L2, 5)


def unwrap_seam(padded):
    """Cut the wrap-around padding off a padded id map, merging the seam copies."""
    out = padded[:, PAD:PAD + PANO_W].copy()
    left, right = padded[:, :PAD], padded[:, PAD + PANO_W:]
    tgt = out[:, PANO_W - PAD:]
    tgt[tgt == 0] = left[tgt == 0]
    tgt = out[:, :PAD]
    tgt[tgt == 0] = right[tgt == 0]
    return out


def drop_to_ground(lu, occ, tree, x0, x1, y0, max_drop, ws=None, own=None):
    """Walk straight down a column band [x0, x1) from row y0 until the ground (road /
    footpath / grass / earth) fills most of the band, for at most max_drop rows.

    Returns None if the band is empty, else a dict:
      reached   ground was found before another tree and within max_drop
      rows      rows between y0 and the ground
      frac      share of occluder pixels on the way (own tree pixels = visible stem, ignored)
      by        the most common occluder ("person", "vehicle", "wall", "plant", "sign")
      y_ground  first ground row"""
    H, W = lu.shape
    x0, x1 = max(0, int(x0)), min(W, int(x1))
    y1 = min(H, int(y0) + 1 + int(max_drop))
    if x1 <= x0 or y1 <= y0 + 1:
        return None
    sl = (slice(int(y0) + 1, y1), slice(x0, x1))
    sub_lu, sub_occ, sub_t = lu[sl], occ[sl], tree[sl] > 0
    if ws is not None and own is not None:
        own_px = sub_t & (ws[sl] == own)
    else:
        own_px = np.zeros_like(sub_t)
    foreign = sub_t & ~own_px
    ground_row = (np.isin(sub_lu, TRUNK_BASE_CODES) & ~sub_t).mean(1) >= 0.5
    foreign_row = foreign.mean(1) >= 0.5
    if not ground_row.any():
        return {"reached": False, "rows": len(ground_row), "frac": 0.0, "by": "",
                "y_ground": None}
    r = int(np.argmax(ground_row))
    if foreign_row[:r].any():                       # sits on another crown: not a trunk drop
        return {"reached": False, "rows": r, "frac": 0.0, "by": "", "y_ground": None}
    keep = ~own_px[:r]
    path = sub_occ[:r][keep]
    hit = path[path > 0]
    frac = float(hit.size) / max(int(keep.sum()), 1)
    by = OCC_NAMES[int(np.bincount(hit, minlength=len(OCC_NAMES)).argmax())] if hit.size else ""
    return {"reached": True, "rows": r, "frac": frac, "by": by, "y_ground": int(y0) + 1 + r}


def is_hidden(res):
    return bool(res and res["reached"] and res["rows"] >= HIDDEN_MIN_ROWS
                and res["frac"] >= HIDDEN_OCC_FRAC)


def stem_height(mb, x0, x1, yb, w):
    """Height (px) of the solid, foliage-free stem standing on row yb in columns [x0, x1)."""
    top = max(0, yb - int(STEM_MAX_ASPECT * w))
    core = mb[top:yb + 1, x0:x1].mean(1)
    lft = mb[top:yb + 1, max(0, x0 - w):x0]
    rgt = mb[top:yb + 1, x1:x1 + w]
    side = np.zeros_like(core)
    nsd = 0
    for sd in (lft, rgt):
        if sd.shape[1]:
            side += sd.mean(1)
            nsd += 1
    side /= max(nsd, 1)
    ok = ((core >= TRUNK_MIN_FILL) & (side <= TRUNK_MAX_SIDE_FILL))[::-1]   # bottom -> up
    gap_tol, bad, h = max(2, w // 2), 0, 0
    for i, v in enumerate(ok):
        if v:
            bad, h = 0, i + 1
        else:
            bad += 1
            if bad > gap_tol:
                break
    return h


def find_trunks(m, base, merge_factor=1.0, lu=None, occ=None, drop_factor=HIDDEN_DROP_FACTOR):
    """Find tree trunks in the (padded) tree mask m.

    A REAL trunk is a narrow, solid, vertical stem of the tree mask whose lower end touches
    ground pixels (`base`: road, footpath, grass, earth) and which has no foliage right next
    to it. A crown that merely hangs over the road also touches road pixels, but it is wide
    and has foliage on both sides, so it fails the stem test.
    With lu / occ given, a stem whose lower end stops on an OCCLUDER (wall, signboard,
    person, vehicle, bush) is a HIDDEN stem (typically a palm): it must be tall and slender,
    and the drop below it must reach the ground through mostly occluder pixels. Its base is
    the stem's lowest visible point (kind = "inferred").
    Trunks that are closer together than `merge_factor` x their thickness (forked or
    multi-stem trees) are merged into one."""
    mb = m > 0

    def touching(mask):                               # "there is <mask> just below this pixel"
        below = np.zeros_like(mask)
        for dy in range(1, TRUNK_CONTACT_PX + 1):
            below[:-dy] |= mask[dy:]
        return below

    edge = mb.copy()
    edge[:-1] &= ~mb[1:]                           # lowest tree pixel of every column run
    on_ground = edge & touching(base)
    sources = [("real", on_ground)]
    if lu is not None and occ is not None:
        sources.append(("inferred", edge & touching(occ > 0) & ~on_ground))

    cand = []
    for kind, contact in sources:
        contact = cv2.morphologyEx(contact.astype(np.uint8), cv2.MORPH_CLOSE,
                                   np.ones((1, 9), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(contact, connectivity=8)
        for i in range(1, n):
            x, y, w, h, _a = (int(v) for v in stats[i])
            if w < TRUNK_MIN_W_PX or w > TRUNK_MAX_W_PX:
                continue
            yb = y + h - 1                              # row where the trunk meets the ground
            y_lo, y_hi = max(0, yb - int(2.0 * w)), max(0, yb - int(0.5 * w))
            if y_hi - y_lo < 3:
                continue
            if mb[y_lo:y_hi, x:x + w].mean() < TRUNK_MIN_FILL:        # stem must be solid
                continue
            sides = [mb[y_lo:y_hi, max(0, x - w):x], mb[y_lo:y_hi, x + w:x + 2 * w]]
            if np.mean([sd.mean() if sd.size else 0.0 for sd in sides]) > TRUNK_MAX_SIDE_FILL:
                continue                                # foliage on both sides -> not a stem
            info = {"kind": kind, "blocked_by": "", "y_ground": yb}
            if kind == "inferred":
                hs = stem_height(mb, x, x + w, yb, w)
                if hs < STEM_MIN_ASPECT * w:            # tall slender stems only
                    continue
                res = drop_to_ground(lu, occ, mb, x, x + w, yb, drop_factor * max(hs, 4 * w))
                if not is_hidden(res):
                    continue
                info.update(blocked_by=res["by"], y_ground=res["y_ground"])
            ys, xs = np.nonzero(mb[max(0, yb - int(2.0 * w)):yb + 1, x:x + w])
            ys = ys + max(0, yb - int(2.0 * w))
            xs = xs + x
            cand.append({"x0": x, "x1": x + w, "yb": yb, "wmax": w, "ys": ys, "xs": xs,
                         "measured_w": True, **info})

    cand.sort(key=lambda c: c["x0"])
    groups = []
    for c in cand:
        g = groups[-1] if groups else None
        wmax = max(c["wmax"], g["wmax"]) if g else 0
        if g and c["x0"] - g["x1"] < merge_factor * wmax and abs(c["yb"] - g["yb"]) < 2 * wmax:
            g["x1"] = max(g["x1"], c["x1"])
            g["yb"] = max(g["yb"], c["yb"])
            g["wmax"] = wmax
            g["ys"] = np.r_[g["ys"], c["ys"]]
            g["xs"] = np.r_[g["xs"], c["xs"]]
            if c["kind"] == "real" or g["kind"] == "real":
                g.update(kind="real", blocked_by="")
            g["y_ground"] = max(g["y_ground"], c["y_ground"])
        else:
            groups.append(dict(c))
    for g in groups:
        g["w"] = g["x1"] - g["x0"]
        g["y_top"] = int(g["ys"].min()) if len(g["ys"]) else g["yb"]
        if g["kind"] == "real":
            g["y_ground"] = g["yb"]
    return groups


def infer_hidden_trunks(ws, m, lu, occ, trunks, drop_factor=HIDDEN_DROP_FACTOR, palm=None):
    """For every crown region of the watershed `ws` that owns no trunk yet, look for a trunk
    hidden behind people / vehicles / walls / bushes / signboards.

    The crown's vertical axis is its apex (conifers, palms) or the centre of its lowest rows
    (round crowns). From the crown's lowest pixel on that axis we go down until road /
    footpath / grass / earth (at most drop_factor x crown width). If most pixels on the way
    are occluders, an inferred trunk is placed there; its seed is the bottom of the crown
    on that axis, its base the ground row reached."""
    mb = m > 0
    _, comp = cv2.connectedComponents(mb.astype(np.uint8), connectivity=8)
    taken = {t["region"] for t in trunks}
    known = [(comp[t["ys"][0], t["xs"][0]], (t["x0"] + t["x1"]) / 2.0)
             for t in trunks if len(t["ys"])]
    found = []
    for lab, ys, xs in iter_regions(ws):
        if lab in taken or len(ys) < INFER_MIN_AREA_PX:
            continue
        x_lo, x_hi, y_lo, y_hi = xs.min(), xs.max(), ys.min(), ys.max()
        cw, ch = int(x_hi - x_lo + 1), int(y_hi - y_lo + 1)
        if ch < INFER_MIN_HEIGHT_FRAC * cw:
            continue                                   # wide flat lobe, not a crown
        top = ys <= y_lo + max(3, int(0.15 * ch))
        tw = xs[top].max() - xs[top].min() + 1
        is_palm = palm is not None and palm[ys, xs].mean() >= 0.5
        if is_palm or tw <= APEX_TOP_FRAC * cw:
            axis = float(xs[top].mean())               # apex of a conifer / palm
        else:
            low = ys >= y_hi - max(3, int(0.1 * ch))
            axis = float(xs[low].mean())               # centre of the lowest crown rows
        ax = int(round(axis))
        half = max(2, int(round(INFER_BAND_FRAC * cw)))
        band = np.abs(xs - ax) <= half
        if not band.any():
            continue
        y0 = int(ys[band].max())
        res = drop_to_ground(lu, occ, mb, ax - half, ax + half + 1, y0, drop_factor * cw,
                             ws=ws, own=lab)
        if not is_hidden(res):
            continue
        blob = comp[ys[0], xs[0]]
        if any(b == blob and abs(tx - ax) < INFER_MIN_SEP_FRAC * cw for b, tx in known):
            continue                                   # part of a tree whose trunk we know
        seed = band & (ys >= y0 - max(4, 2 * half))
        found.append({"x0": ax - half, "x1": ax + half + 1, "w": 2 * half + 1,
                      "wmax": 2 * half + 1, "yb": res["y_ground"], "y_ground": res["y_ground"],
                      "y_top": y0, "ys": ys[seed], "xs": xs[seed], "kind": "inferred",
                      "blocked_by": res["by"], "region": lab, "crown_w": cw, "blob": blob,
                      "measured_w": False})
    found.sort(key=lambda t: t["x0"])
    out = []
    for t in found:                                    # one hidden trunk per crown
        p = out[-1] if out else None
        if p and p["blob"] == t["blob"] and \
                abs(t["x0"] - p["x0"]) < INFER_DEDUP_FRAC * max(p["crown_w"], t["crown_w"]):
            if t["crown_w"] > p["crown_w"]:
                out[-1] = t
            continue
        out.append(t)
    return out


def apply_trunk_seeds(ws, m, trunks):
    """Re-split every tree blob that contains trunks (real or inferred).

    * A crown region that owns trunks (t["region"]) keeps all its pixels for those trunks
      (split between them by distance if it owns several): it is never absorbed by the
      trunk of a neighbouring region. So a crown with an INFERRED trunk is its own tree.
    * Pixels of regions without any trunk go to the nearest trunk of the blob (a crown is
      mostly ABOVE its trunk, so sideways distance counts more than vertical).
    * Blobs without any trunk keep the crown-shape split.
    Returns (labels, offset): labels > offset are trunk-based, label = offset + index + 1."""
    from scipy import ndimage as ndi
    seed = np.zeros(ws.shape, np.int32)
    for gi, t in enumerate(trunks, start=1):
        seed[t["ys"], t["xs"]] = gi
    offset = int(ws.max())
    out = ws.copy()
    if not trunks:
        return out, offset
    n, comp, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8),
                                                         connectivity=8)
    for c in np.unique(comp[seed > 0]):
        if c == 0:
            continue
        x0, y0, w0, h0 = (int(v) for v in stats[c][:4])
        sl = (slice(y0, y0 + h0), slice(x0, x0 + w0))
        in_c = comp[sl] == c
        sd = np.where(in_c, seed[sl], 0)
        if not sd.any():
            continue
        wsl = ws[sl]
        view = out[sl]
        own = {}
        for gi in np.unique(sd[sd > 0]):
            own.setdefault(trunks[int(gi) - 1].get("region", 0), []).append(int(gi))
        owned = [r for r in own if r > 0]
        free = in_c & ~np.isin(wsl, owned)
        if free.any():
            _, idx = ndi.distance_transform_edt(sd == 0, sampling=(TRUNK_VERT_SCALE, 1.0),
                                                return_indices=True)
            owner = sd[idx[0], idx[1]]
            view[free] = offset + owner[free]
        for r in owned:
            gis = own[r]
            in_r = in_c & (wsl == r)
            if len(gis) == 1:
                view[in_r] = offset + gis[0]
                continue
            sdr = np.where(np.isin(sd, gis), sd, 0)
            _, idx = ndi.distance_transform_edt(sdr == 0, sampling=(TRUNK_VERT_SCALE, 1.0),
                                                return_indices=True)
            owner = sdr[idx[0], idx[1]]
            view[in_r] = offset + owner[in_r]
    return out, offset


def split_trees(pano_mask, split_h, merge_ratio=0.8, road_mask=None, max_road_gap_px=None,
                row_mask=None, base_mask=None, trunk_merge=1.0, require_trunk=False,
                built_mask=None, built_tol=BUILT_TOL, lu_map=None, infer_trunk=True,
                hidden_drop=HIDDEN_DROP_FACTOR, palm_mask=None, barrier_tol=None,
                min_foot_depr_deg=None):
    """Split the tree mask into individual trees.

    Returns (id_map, trees, skipped_map, trunk_map, hidden_map, skipped); ids run 1..N left
    to right, ignored trees separately 1..M left to right, each with its first `reason`:
      far_from_road       base farther than max_road_gap_px from road and not in the ROW
      background_horizon  foot less than min_foot_depr_deg below the horizon
      inside_built        ground right below the foot is building / wall / fence
      behind_barrier      clearest path foot -> road is >= barrier_tol built pixels
      no_trunk            require_trunk and no real / inferred trunk
      * base_mask given  -> trees are split by their trunks (crown shape only as fallback)
      * lu_map given     -> with infer_trunk, trunks hidden behind people / vehicles / walls /
                            bushes / signboards are inferred (hidden_map = their outlines);
                            person / vehicle pixels are neutral for the filters below
      * road_mask given  -> only trees whose base is within max_road_gap_px of the road
                            surface, or inside row_mask, are kept; the rest go to skipped_map
      * require_trunk    -> trees without a real or inferred trunk are skipped as well"""
    from skimage.measure import label as sk_label
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed

    m = wrap_pad(pano_mask).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (0, 0), 2.5)
    peaks = h_maxima(dist, split_h) & (dist > TREE_MIN_RADIUS_PX)
    markers = sk_label(peaks)
    ws = watershed(-dist, markers, mask=m > 0)

    lu_pad = wrap_pad(lu_map) if lu_map is not None else None
    occ_pad = wrap_pad(occluder_map(lu_map)) if lu_map is not None else None
    neutral_pad = np.isin(lu_pad, MOVER_CODES) if lu_pad is not None else None

    # trunks (real + hidden) BEFORE the shallow-split merge, so two crowns that each own a
    # trunk are never fused into one tree
    trunks = []
    if base_mask is not None:
        use_occ = infer_trunk and lu_pad is not None
        trunks = find_trunks(m, wrap_pad(base_mask), trunk_merge,
                             lu_pad if use_occ else None, occ_pad if use_occ else None,
                             hidden_drop)
        for t in trunks:
            t["region"] = region_of(ws, t)
        if use_occ:
            palm_pad = wrap_pad(palm_mask) if palm_mask is not None else None
            trunks += infer_hidden_trunks(ws, m, lu_pad, occ_pad, trunks, hidden_drop,
                                          palm_pad)
    protected = {t["region"] for t in trunks if t["region"] > 0}
    ws = merge_shallow_splits(ws, dist, merge_ratio, protected)
    offset = int(ws.max())
    if trunks:
        for t in trunks:
            t["region"] = region_of(ws, t)
        ws, offset = apply_trunk_seeds(ws, m, trunks)

    road_gap = road_distance_map(road_mask) if road_mask is not None else None
    row_pad = wrap_pad(row_mask) if row_mask is not None else None
    built_pad = wrap_pad(built_mask) if built_mask is not None else None
    nrun = run_below(neutral_pad) if neutral_pad is not None else None
    tree_un = (lu_map == LU_TREE) if lu_map is not None else None
    Hp = ws.shape[0]

    deg_x, deg_y = 360.0 / PANO_W, 180.0 / PANO_H
    trees, skipped = [], []
    for lab, ys, xs in iter_regions(ws):
        if len(ys) < TREE_MIN_AREA_PX:
            continue
        cx = xs.mean()
        if not (PAD <= cx < PAD + PANO_W):   # the seam copy of a tree is counted once
            continue
        trunk = trunks[int(lab) - offset - 1] if lab > offset else None
        # base of the tree = its lowest 20% of rows (trunk / foot of the crown)
        y_lo, y_hi = ys.min(), ys.max()
        base = ys >= y_hi - max(10, 0.2 * (y_hi - y_lo))
        # foot = lowest tree pixel of every column, then THROUGH people / vehicles below it
        cols = np.unique(xs)
        low = np.zeros(ws.shape[1], np.int32)
        np.maximum.at(low, xs, ys)
        lowc = low[cols]
        skip = nrun[lowc, cols] if nrun is not None else 0
        foot = lowc + skip                              # last crown / neutral pixel
        in_row = False
        if row_pad is not None:       # is the ground just below the tree's foot inside the ROW?
            fy = np.minimum(ys[base] + 10, Hp - 1)
            in_row = bool(row_pad[fy, xs[base]].any()) or \
                bool(row_pad[np.minimum(foot + 10, Hp - 1), cols].any())
        gap_px = 0.0
        if road_gap is not None:
            gap_px = min(float(road_gap[ys[base], xs[base]].min()),
                         float(road_gap[np.minimum(foot + 1, Hp - 1), cols].min()))
            if trunk is not None:
                tx = int(np.clip((trunk["x0"] + trunk["x1"]) // 2, 0, ws.shape[1] - 1))
                ty = int(np.clip(trunk["y_ground"], 0, Hp - 1))
                gap_px = min(gap_px, float(road_gap[ty, tx]))
        roadside = road_gap is None or gap_px <= max_road_gap_px or in_row
        inside_built = False
        if built_pad is not None and not in_row:
            # is the ground right below the tree's foot (past any people / vehicles) a
            # building / wall / fence? person / vehicle pixels do not count either way
            fy = np.minimum(foot[:, None] + np.arange(1, BUILT_BAND_PX + 1)[None, :], Hp - 1)
            cc = cols[:, None]
            vals = built_pad[fy, cc]
            if neutral_pad is not None:
                keep = ~neutral_pad[fy, cc]
                vals = vals[keep]
            inside_built = bool(vals.size) and float(vals.mean()) >= built_tol

        # foot point of the tree (padded px): where the barrier path starts, and the ground
        # point whose depression below the horizon tells near from distant background
        if trunk is not None:
            fx = (trunk["x0"] + trunk["x1"]) / 2.0
            if trunk["kind"] == "real":
                start_y = ground_y = float(trunk["yb"])
            else:   # crown bottom: a wall hiding the trunk lies between foot and road
                start_y, ground_y = float(trunk["y_top"]), float(trunk["y_ground"])
        else:
            half = max(2.0, 0.15 * (cols.max() - cols.min()))
            jj = np.flatnonzero(np.abs(cols - cx) <= half)
            j = jj[np.argmax(lowc[jj])] if jj.size else int(np.argmax(lowc))
            fx, start_y, ground_y = float(cols[j]), float(lowc[j]), float(foot[j])
        foot_el = 90 - (ground_y + 0.5) * deg_y
        background = min_foot_depr_deg is not None and -foot_el < min_foot_depr_deg
        b_share = None
        if tree_un is not None and (barrier_tol is not None or road_gap is not None):
            b_share = barrier_share(lu_map, tree_un, (fx - PAD) % PANO_W, start_y)
        behind = (barrier_tol is not None and not in_row and b_share is not None
                  and b_share >= barrier_tol)

        reasons = []
        if not roadside:
            reasons.append("far_from_road")
        if background:
            reasons.append("background_horizon")
        if inside_built:
            reasons.append("inside_built")
        if behind:
            reasons.append("behind_barrier")
        if require_trunk and trunk is None:
            reasons.append("no_trunk")
        t = {"ys": ys, "xs": xs, "cx": cx, "gap_px": gap_px, "in_row": in_row,
             "trunk": trunk, "foot_x": fx, "foot_el": foot_el, "barrier": b_share,
             "reasons": reasons}
        (skipped if reasons else trees).append(t)
    if not trees and not skipped:
        z = np.zeros((PANO_H, PANO_W), np.int32)
        return z, [], z.copy(), z.copy(), z.copy(), []

    def wrap_az(a):
        return round(float((a + 180) % 360 - 180), 1)

    def record(n, t):
        ys, xs, tr = t["ys"], t["xs"], t["trunk"]
        el_rows = 90 - (ys + 0.5) * deg_y
        kind = tr["kind"] if tr is not None else ""
        rec = {
            "id": n,
            "azimuth_deg": wrap_az((xs.mean() - PAD + 0.5) * deg_x - 180),
            "elevation_deg": round(float(90 - (ys.mean() + 0.5) * deg_y), 1),
            "width_deg": round(float((xs.max() - xs.min() + 1) * deg_x), 1),
            "height_deg": round(float((ys.max() - ys.min() + 1) * deg_y), 1),
            "area_deg2": round(float(np.cos(np.radians(el_rows)).sum() * deg_x * deg_y), 1),
            "road_gap_deg": round(t["gap_px"] * deg_x, 1),
            "in_row": t["in_row"],
            "foot_az_deg": wrap_az((t["foot_x"] - PAD + 0.5) * deg_x - 180),
            "foot_el_deg": round(float(t["foot_el"]), 1),
            "barrier_share": "" if t["barrier"] is None else round(float(t["barrier"]), 2),
            "reason": t["reasons"][0] if t["reasons"] else "",
            "all_reasons": ";".join(t["reasons"]),
            "trunk_found": 0 if tr is None else (1 if kind == "real" else 2),
            "trunk_blocked_by": tr["blocked_by"] if kind == "inferred" else "",
            "trunk_az_deg": "", "trunk_width_deg": "",
            "pano_x": float((xs.mean() - PAD) % PANO_W), "pano_y": float(ys.mean()),
        }
        if tr is not None:
            cxt = (tr["x0"] + tr["x1"]) / 2
            rec["trunk_az_deg"] = wrap_az((cxt - PAD + 0.5) * deg_x - 180)
            if tr.get("measured_w", True):
                rec["trunk_width_deg"] = round(tr["w"] * deg_x, 1)
            rec["pano_x"] = float((cxt - PAD) % PANO_W)
            rec["pano_y"] = float(tr["yb"])           # ground / lowest stem point if hidden
        return rec

    trees.sort(key=lambda t: t["cx"])                  # ids left to right
    skipped.sort(key=lambda t: t["cx"])
    padded_ids = np.zeros(ws.shape, np.int32)
    padded_trunk = np.zeros(ws.shape, np.int32)
    padded_hidden = np.zeros(ws.shape, np.int32)
    out = []
    for n, t in enumerate(trees, start=1):
        ys, xs, tr = t["ys"], t["xs"], t["trunk"]
        padded_ids[ys, xs] = n
        if tr is not None:
            if tr["kind"] == "real":
                padded_trunk[tr["ys"], tr["xs"]] = n
            else:                                      # outline: seed down to the ground
                ya = int(max(0, min(tr["y_top"], tr["yb"])))
                yz = int(min(Hp - 1, max(tr["y_ground"], tr["yb"])))
                xa = int(max(0, tr["x0"] - 1))
                xz = int(min(ws.shape[1], max(tr["x1"] + 1, tr["x0"] + 4)))
                padded_hidden[ya:yz + 1, xa:xz] = n
        out.append(record(n, t))
    padded_skip = np.zeros(ws.shape, np.int32)       # value = index of the ignored tree
    skipped_out = []
    for n, t in enumerate(skipped, start=1):
        padded_skip[t["ys"], t["xs"]] = n
        skipped_out.append(record(n, t))
    return (unwrap_seam(padded_ids), out, unwrap_seam(padded_skip),
            unwrap_seam(padded_trunk), unwrap_seam(padded_hidden), skipped_out)


def barrier_share(lu, tree, x0, y0):
    """Is there a wall / building / fence between a tree's foot (x0, y0; panorama px) and the
    road? Rays are cast downwards (BARRIER_RAY_DEG around straight down) until they reach road
    or footpath. For each ray, the share of built pixels on the way is measured (tree, person
    and vehicle pixels do not count). Returns the share on the CLEAREST ray, or None if no ray
    reaches the road."""
    H, W = lu.shape
    t = np.arange(1, BARRIER_MAX_LEN_PX + 1, dtype=np.float32)
    best = None
    for a in BARRIER_RAY_DEG:
        r = np.radians(a)
        ys = np.round(y0 + t * np.cos(r)).astype(np.int32)
        ok = ys < H
        if not ok.any():
            continue
        ys = ys[ok]
        xs = np.round(x0 + t[ok] * np.sin(r)).astype(np.int32) % W
        vals, tp = lu[ys, xs], tree[ys, xs]
        hit = np.isin(vals, (LU_ROAD, LU_FOOTPATH)) & ~tp
        if not hit.any():
            continue
        n = int(np.argmax(hit))
        path, tp = vals[:n], tp[:n]
        valid = ~tp & ~np.isin(path, MOVER_CODES)
        nb = int(np.isin(path[valid], BUILT_CODES).sum())
        share = nb / max(int(valid.sum()), 1) if nb >= BARRIER_MIN_PX else 0.0
        best = share if best is None else min(best, share)
        if best == 0.0:
            break
    return best


def label_anchor(mask):
    """A point well inside a region, for placing its number."""
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.unravel_index(np.argmax(d), d.shape)
    return int(x), int(y)


def put_label(img, text, x, y, scale, color=(255, 255, 255)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(2, int(scale * 2)))
    org = (int(x - tw / 2), int(y + th / 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                max(2, int(scale * 2)) + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                max(2, int(scale * 2)), cv2.LINE_AA)


def draw_dashed_contours(bgr, mask, color, thickness, dash=12, gap=8):
    """Dashed outline of every region of a mask (drawn in place on a BGR image)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    for c in cnts:
        pts = c[:, 0, :]
        if len(pts) < 2:
            continue
        pts = np.vstack([pts, pts[:1]])
        s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        on = (s_ % (dash + gap)) < dash
        for i in range(len(pts) - 1):
            if on[i] and on[i + 1]:
                cv2.line(bgr, (int(pts[i][0]), int(pts[i][1])),
                         (int(pts[i + 1][0]), int(pts[i + 1][1])), color, thickness,
                         cv2.LINE_AA)


def draw_ids(rgb, id_img, scale, trunk_img=None, hidden_img=None, hidden_ids=None):
    """Colour every tree region of id_img on rgb and number it. Real trunks (trunk_img) are
    shown in white, inferred hidden trunks (hidden_img) as a dashed yellow outline, and
    trees in hidden_ids are labelled like "2 (hidden)"."""
    hidden_ids = hidden_ids or set()
    out = rgb.copy()
    ids = [int(i) for i in np.unique(id_img) if i > 0]
    for i in ids:
        m = id_img == i
        col = np.array(tree_color(i), np.float32)
        out[m] = (0.55 * out[m] + 0.45 * col).astype(np.uint8)
    if trunk_img is not None:               # trunks stand out in white
        tm = trunk_img > 0
        out[tm] = (0.25 * out[tm] + 0.75 * 255).astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    for i in ids:
        m = (id_img == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(bgr, cnts, -1, tree_color(i)[::-1], max(2, int(scale * 2)))
    if hidden_img is not None and (hidden_img > 0).any():
        draw_dashed_contours(bgr, hidden_img > 0, HIDDEN_RGB[::-1], max(2, int(scale * 2)),
                             dash=int(10 * scale) + 4, gap=int(6 * scale) + 3)
    out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for i in ids:
        m = id_img == i
        if m.sum() < 60:
            continue
        x, y = label_anchor(m)
        put_label(out, f"T{i:02d} (hidden)" if i in hidden_ids else f"T{i:02d}", x, y, scale)
    return out


def draw_skipped(rgb, skip_img, scale, skipped=None):
    """Outline every ignored tree in the colour of its reason and label it "X3 barrier"
    (skip_img values = index of the ignored tree in `skipped`)."""
    skipped = skipped or []
    by_id = {r["id"]: r for r in skipped}
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ids = [int(i) for i in np.unique(skip_img) if i > 0]
    for i in ids:
        r = by_id.get(i)
        col = SKIP_REASONS[SKIP_CODE[r["reason"]]][2] if r else (170, 170, 170)
        cnts, _ = cv2.findContours((skip_img == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(bgr, cnts, -1, col[::-1], max(1, int(scale * 1.5)))
    out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for i in ids:
        r = by_id.get(i)
        m = skip_img == i
        if r is None or m.sum() < 60:
            continue
        name, short, col = SKIP_REASONS[SKIP_CODE[r["reason"]]]
        x, y = label_anchor(m)
        put_label(out, f"X{i:02d} {short}", x, y, 0.6 * scale, col)
    return out


# ----------------------------------------------------------------------------
# Road right-of-way (ROW) and built / unbuilt frontage
# ----------------------------------------------------------------------------
BUILT_RGB, UNBUILT_RGB, MIXED_RGB, NONE_RGB = (235, 60, 60), (60, 170, 60), (240, 160, 40), (110, 110, 110)


def road_axis_deg(lu):
    """Direction the road runs (0..180 deg azimuth; the road also runs along +180).
    Far road pixels (close to the horizon) vote with more weight than near ones."""
    road = lu == LU_ROAD
    if road.sum() < 500:
        return None
    H, W = road.shape
    top = np.where(road.any(0), road.argmax(0), H)       # farthest road row in every column
    el = np.radians(90 - (top + 0.5) * 180.0 / H)
    ok = (top < H) & (el < -0.01)
    if not ok.any():
        return None
    dist = np.minimum(1.0 / np.tan(-el[ok]), 60.0)       # distance in camera heights
    az = np.radians((np.arange(W)[ok] + 0.5) / W * 360 - 180)
    s_ = np.sum(dist * np.exp(2j * az))
    if abs(s_) < 1e-6:
        return None
    return float((np.degrees(np.angle(s_)) / 2) % 180)


def ground_coords(cam_h, theta):
    """Flat-ground model: for every panorama pixel below the horizon, the sideways offset u
    (metres, + = right-hand side when facing the road axis) and the distance t along the
    road axis. NaN above the horizon."""
    H, W = PANO_H, PANO_W
    el = np.radians(90 - (np.arange(H) + 0.5) * 180.0 / H)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(el < np.radians(-1.5), cam_h / np.tan(-el), np.nan).astype(np.float32)
    rel = np.radians((np.arange(W) + 0.5) / W * 360 - 180 - theta).astype(np.float32)
    return d[:, None] * np.sin(rel)[None, :], d[:, None] * np.cos(rel)[None, :]


def compute_row(lu, verge_deg, ground=None, verge_m=DEFAULT_ROW_VERGE_M):
    """Right-of-way mask = carriageway + footpath + the ground / parked vehicles connected to
    them, up to the first built object. The verge is limited to verge_m beyond the road
    edges when the camera height is known (ground = (u, t)), else to verge_deg of image."""
    core = (lu == LU_ROAD) | (lu == LU_FOOTPATH)
    if not core.any():
        return core
    cand = core | np.isin(lu, (LU_GROUND, LU_BUSH) + MOVER_CODES)
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
    if ground is not None:
        u = ground[0]
        with np.errstate(invalid="ignore"):
            uc = u[core & np.isfinite(u)]
            if uc.size >= 300:
                lo, hi = np.percentile(uc, 0.5), np.percentile(uc, 99.5)
                cand &= core | ((u >= lo - verge_m) & (u <= hi + verge_m))
    else:
        dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
        cand &= core | (dist <= verge_deg / (360.0 / PANO_W))
    n, lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    keep = np.unique(lab[core & cand])
    return np.isin(lab, keep[keep > 0])


def side_of(az_deg, theta):
    """'A' = right-hand side when facing the road axis, 'B' = left-hand side."""
    if theta is None:
        return ""
    rel = (az_deg - theta) % 360
    r180 = rel % 180
    if min(r180, 180 - r180) < ALONG_ROAD_DEG:
        return "along"
    return "A" if rel < 180 else "B"


def frontage_bins(lu, row, theta):
    """What lies just OUTSIDE the ROW boundary, per 10 degrees of bearing: built (buildings,
    walls, fences) or unbuilt (trees, grass, fields, water)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FRONT_RING_PX + 1,) * 2)
    ring = (cv2.dilate(row.astype(np.uint8), k) > 0) & ~row
    built = ring & np.isin(lu, BUILT_CODES)
    unbuilt = ring & np.isin(lu, UNBUILT_CODES)
    edges = np.linspace(0, PANO_W, FRONT_BINS + 1).astype(int)
    bins = []
    for b in range(FRONT_BINS):
        sl = slice(edges[b], edges[b + 1])
        nb, nu = int(built[:, sl].sum()), int(unbuilt[:, sl].sum())
        tot = nb + nu
        if tot < FRONT_MIN_PX:
            label = "none"
        else:
            share = nb / tot
            label = "built" if share >= 0.6 else "unbuilt" if share <= 0.4 else "mixed"
        az0 = b * 360.0 / FRONT_BINS - 180
        bins.append({"az0": az0, "az1": az0 + 360.0 / FRONT_BINS, "built_px": nb,
                     "unbuilt_px": nu, "label": label,
                     "side": side_of(az0 + 180.0 / FRONT_BINS, theta)})
    return bins


def side_summary(bins):
    """% built / % unbuilt frontage (by pixels) for side A, side B and both sides together."""
    res = {}
    for key, sel in (("A", ("A",)), ("B", ("B",)), ("all", ("A", "B"))):
        nb = sum(b["built_px"] for b in bins if b["side"] in sel)
        nu = sum(b["unbuilt_px"] for b in bins if b["side"] in sel)
        res[key] = (round(100.0 * nb / (nb + nu), 1), round(100.0 * nu / (nb + nu), 1)) \
            if nb + nu else ("", "")
    return res


def landuse_shares(lu, row):
    """Share (%) of the classified surroundings, solid-angle weighted."""
    wrow = np.cos(np.radians(90 - (np.arange(lu.shape[0]) + 0.5) * 180.0 / lu.shape[0]))
    core = (lu == LU_ROAD) | (lu == LU_FOOTPATH)
    parts = {"carriageway": lu == LU_ROAD, "footpath": lu == LU_FOOTPATH,
             "row_verge": row & ~core, "built": np.isin(lu, BUILT_CODES),
             "unbuilt": np.isin(lu, UNBUILT_CODES) & ~row}
    areas = {k: float((v.sum(1) * wrow).sum()) for k, v in parts.items()}
    tot = sum(areas.values())
    return {k: (round(100.0 * a / tot, 1) if tot else 0.0) for k, a in areas.items()}


def row_widths(lu, row, ground):
    """Approximate ROW / carriageway widths (m) from the flat-ground model, using the part of
    the road within +-ROW_WINDOW_M along the axis."""
    u, t = ground
    inwin = np.abs(np.nan_to_num(t, nan=1e9)) <= ROW_WINDOW_M
    res = {}

    def extent(mask):
        sel = mask & inwin
        if sel.sum() < 300:
            return None
        uu = u[sel]
        return float(np.percentile(uu, 0.5)), float(np.percentile(uu, 99.5))
    r, c = extent(row), extent(lu == LU_ROAD)
    if r:
        res.update(A=round(max(r[1], 0.0), 1), B=round(max(-r[0], 0.0), 1),
                   width=round(r[1] - r[0], 1))
    if c:
        res["carriageway"] = round(c[1] - c[0], 1)
    return res


def draw_landuse(base, lu, row, bins, theta):
    out = base.copy()
    core = (lu == LU_ROAD) | (lu == LU_FOOTPATH)
    layers = [((lu == LU_ROAD), CARRIAGEWAY_RGB), ((lu == LU_FOOTPATH), FOOTPATH_RGB),
              (row & ~core, VERGE_RGB), (np.isin(lu, BUILT_CODES), BUILT_RGB),
              (np.isin(lu, UNBUILT_CODES) & ~row, UNBUILT_RGB)]
    for mask, col in layers:
        out[mask] = (0.55 * out[mask] + 0.45 * np.array(col, np.float32)).astype(np.uint8)
    cnts, _ = cv2.findContours(row.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 3)
    H, W = lu.shape
    if theta is not None:                        # road axis, both directions
        for az in (theta, theta + 180):
            x = int(((az + 180) % 360) / 360 * W)
            cv2.line(out, (x, 0), (x, H), (255, 255, 255), 2, cv2.LINE_AA)
            put_label(out, "road axis", x, 40, 1.0)
    colors = {"built": BUILT_RGB, "unbuilt": UNBUILT_RGB, "mixed": MIXED_RGB, "none": NONE_RGB}
    bw = W / len(bins)                           # strip: frontage per bearing
    for i, b in enumerate(bins):
        cv2.rectangle(out, (int(i * bw), H - 70), (int((i + 1) * bw) - 2, H - 20),
                      colors[b["label"]], -1)
        if b["side"] in ("A", "B"):
            put_label(out, b["side"], int((i + 0.5) * bw), H - 45, 0.8)
    legend = [("carriageway", CARRIAGEWAY_RGB), ("footpath", FOOTPATH_RGB),
              ("ROW verge", VERGE_RGB), ("built", BUILT_RGB), ("unbuilt", UNBUILT_RGB)]
    for i, (name, col) in enumerate(legend):
        cv2.rectangle(out, (20, 80 + i * 36), (46, 106 + i * 36), col, -1)
        put_label(out, name, 60 + 8 * len(name), 93 + i * 36, 0.8)
    return out


def axis_bearings(theta):
    """Road axis (0..180) -> the two bearings it runs in, as whole degrees."""
    return int(round(theta)) % 360, int(round(theta + 180)) % 360


def draw_roads(base, lu, row, theta, lights, widths=None):
    """Road-only image: carriageway / footpath / ROW verge on the plain panorama, the ROW
    outline, the road axis with its bearing, road sides A / B and the kept street lights.
    No trees, buildings, people or vehicles are drawn."""
    out = base.copy()
    H, W = lu.shape
    core = (lu == LU_ROAD) | (lu == LU_FOOTPATH)
    for mask, col in (((lu == LU_ROAD), CARRIAGEWAY_RGB), ((lu == LU_FOOTPATH), FOOTPATH_RGB),
                      (row & ~core, VERGE_RGB)):
        out[mask] = (0.5 * out[mask] + 0.5 * np.array(col, np.float32)).astype(np.uint8)
    cnts, _ = cv2.findContours(row.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 3, cv2.LINE_AA)

    def az_x(az):
        return int(((az + 180) % 360) / 360 * W) % W

    if theta is not None:
        b1, b2 = axis_bearings(theta)
        for az in (theta, theta + 180):            # road axis, both directions
            x = az_x(az)
            cv2.line(out, (x, 0), (x, H), (255, 255, 255), 3, cv2.LINE_AA)
            put_label(out, f"main road {b1} / {b2} deg", x, 40, 1.0)
        for side, az in (("A", theta + 90), ("B", theta - 90)):   # outer ROW edge per side
            x = az_x(az)
            strip = row[:, max(0, x - 20):x + 21].any(1)
            y = int(np.argmax(strip)) - 45 if strip.any() else H // 2 + 60
            put_label(out, side, x, max(y, 90), 1.8)
    for d in lights:
        u, v = int(d["pano_u"]), int(d["pano_v"])
        cv2.circle(out, (u, v), 14, COLORS["street_light"], -1)
        cv2.circle(out, (u, v), 14, (0, 0, 0), 2)
        put_label(out, d.get("short_id", "L"), u, v - 34, 1.0, COLORS["street_light"])

    lines = [("carriageway", "box", CARRIAGEWAY_RGB), ("footpath", "box", FOOTPATH_RGB),
             ("ROW verge", "box", VERGE_RGB), ("road axis / ROW edge", "line", (255, 255, 255)),
             ("street light", "dot", COLORS["street_light"])]
    widths = widths or {}
    if "width" in widths:
        lines.append((f'ROW width ~{widths["width"]} m', "text", None))
    if "carriageway" in widths:
        lines.append((f'carriageway ~{widths["carriageway"]} m', "text", None))
    x0, y0, dy = 20, 80, 36
    box_h = dy * len(lines) + 16
    sub = out[y0 - 10:y0 - 10 + box_h, x0 - 10:x0 + 400]
    sub[:] = (0.45 * sub).astype(np.uint8)
    for i, (name, kind, col) in enumerate(lines):
        yc = y0 + i * dy + 13
        if kind == "box":
            cv2.rectangle(out, (x0, yc - 13), (x0 + 26, yc + 13), col, -1)
        elif kind == "line":
            cv2.line(out, (x0, yc), (x0 + 26, yc), col, 3, cv2.LINE_AA)
        elif kind == "dot":
            cv2.circle(out, (x0 + 13, yc), 11, col, -1)
            cv2.circle(out, (x0 + 13, yc), 11, (0, 0, 0), 2)
        (tw, _th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        put_label(out, name, x0 + 40 + tw // 2, yc, 0.8)
    return out


# ----------------------------------------------------------------------------
# YOLO-World for signs / cameras
# ----------------------------------------------------------------------------
def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0


def yolo_detect(model, view, device):
    res = model.predict(view, conf=0.05, imgsz=1280, device=device, verbose=False)[0]
    dets = []
    for b in res.boxes:
        label, min_conf = YOLO_PROMPTS[YOLO_CLASSES[int(b.cls)]]
        conf = float(b.conf)
        x1, y1, x2, y2 = [round(float(v)) for v in b.xyxy[0]]
        if conf < min_conf or y1 > IGNORE_BELOW_FRAC * VIEW_SIZE:
            continue
        dets.append({"label": label, "box": (x1, y1, x2, y2), "area": (x2 - x1) * (y2 - y1),
                     "conf": conf, "mask": None})
    dets.sort(key=lambda d: -d["conf"])
    out = []
    for d in dets:
        if all(not (d["label"] == o["label"] and iou(d["box"], o["box"]) > 0.5) for o in out):
            out.append(d)
    return out


def draw_other(rgb, insts):
    img = rgb.copy()
    for d in insts:
        if d.get("mask") is not None:
            col = np.array(COLORS[d["label"]], np.float32)
            m = d["mask"]
            img[m] = (0.55 * img[m] + 0.45 * col).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    for d in insts:
        x1, y1, x2, y2 = d["box"]
        col = COLORS[d["label"]][::-1]
        cv2.rectangle(bgr, (x1, y1), (x2, y2), col, 3)
        txt = (f'{d["short_id"]} ' if "short_id" in d else "") + d["label"] + \
            (f' {d["conf"]:.2f}' if "conf" in d else "")
        cv2.putText(bgr, txt, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2,
                    cv2.LINE_AA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------
# Street lights: tall, on the main road, not inside building areas
# ----------------------------------------------------------------------------
def view_point_to_pano(grid, k, x, y, size=VIEW_SIZE):
    """Pano (u, v) of pixel (x, y) of flat view k."""
    pu, pv = grid.view_uv[k]
    x = int(np.clip(x, 0, size - 1))
    y = int(np.clip(y, 0, size - 1))
    return int(pu[y, x]), int(pv[y, x])


def finalize_detections(others, grid, lu_pano, row, args, prefix):
    """Main-road filter, angles, de-duplication and per-image ids for poles / lights / signs /
    cameras found in the flat views.

      * street lights: only TALL lights whose foot stands on the road corridor and not inside
        building areas are kept; plain poles are dropped unless --keep-poles
      * signs / direction boards / cameras: all kept, with on_corridor = 1 if the foot is
        near the road corridor (so they can be filtered later without re-running)
      * every kept object gets its direction angles (centre azimuth / elevation, foot
        elevation, top elevation) in the panorama
      * an object seen in two overlapping views is counted ONCE: the best copy is the
        primary, the others point to it (dup_of) and carry the same id
      * ids per image, left to right per class: <prefix>_L01, _S01, _B01, _C01, _P01

    Returns (new_others for drawing, unique objects, stats)."""
    gap_px = LIGHT_ROAD_GAP_DEG / (360.0 / PANO_W)
    corridor = row | np.isin(lu_pano, (LU_ROAD, LU_FOOTPATH))
    k_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(gap_px) + 1,) * 2)
    near_corridor = cv2.dilate(corridor.astype(np.uint8), k_) > 0
    built = np.isin(lu_pano, BUILT_CODES)
    neutral = np.isin(lu_pano, MOVER_CODES)          # people / vehicles count neither way
    stats = {"short": 0, "off_road": 0, "in_built": 0, "pole": 0, "dup": 0}
    cands = []
    for k, insts in enumerate(others):
        yaw, pitch = VIEWS[k]
        for d in insts:
            x1, y1, x2, y2 = d["box"]
            d["view"] = f"y{yaw}_p{pitch}"
            u, v = view_point_to_pano(grid, k, (x1 + x2) // 2, y2 - 1)        # foot
            uc, vc = view_point_to_pano(grid, k, (x1 + x2) // 2, (y1 + y2) // 2)
            _, vt = view_point_to_pano(grid, k, (x1 + x2) // 2, y1)
            ul, _ = view_point_to_pano(grid, k, x1, (y1 + y2) // 2)
            ur, _ = view_point_to_pano(grid, k, x2 - 1, (y1 + y2) // 2)
            win = (slice(max(v - 6, 0), min(v + BUILT_BAND_PX, PANO_H)),
                   slice(max(u - 10, 0), min(u + 11, PANO_W)))
            d["pano_u"], d["pano_v"], d["pano_uc"], d["pano_vc"] = u, v, uc, vc
            d["az"], d["el"] = uv_to_az(uc), uv_to_el(vc)
            d["foot_az"], d["foot_el"] = uv_to_az(u), uv_to_el(v)
            d["top_el"] = uv_to_el(vt)
            d["height_deg"] = round(d["top_el"] - d["foot_el"], 2)
            dw = abs(ur - ul)
            d["width_deg"] = round(min(dw, PANO_W - dw) * 360.0 / PANO_W, 2)
            d["on_corridor"] = int(bool(near_corridor[win].any()))
            if d["label"] == "pole":
                if not args.keep_poles:
                    stats["pole"] += 1
                    continue
            elif d["label"] == "street_light":
                if (y2 - y1) < args.light_min_height_frac * VIEW_SIZE:
                    stats["short"] += 1           # garden lamps, bollard lights
                    continue
                bw, nw = built[win], neutral[win]
                built_share = float(bw[~nw].mean()) if (~nw).any() else 0.0
                if not args.keep_built and built_share >= args.built_tol:
                    stats["in_built"] += 1        # foot stands on / behind a building or wall
                    continue
                if not d["on_corridor"]:
                    stats["off_road"] += 1        # not on the main road corridor
                    continue
            cands.append((k, d))

    def score(d):           # the best copy of an object seen in several views
        h = d["box"][3] - d["box"][1]
        if d["label"] in ("street_light", "pole"):
            return h                              # tallest (least cut off by the view edge)
        return d.get("conf", 0.0) * 1e6 + d["area"]

    def same(d, e):
        if d["label"] != e["label"]:
            return False
        if d["label"] in ("street_light", "pole"):     # lamp posts: by their foot
            du = abs(d["pano_u"] - e["pano_u"])
            du = min(du, PANO_W - du)
            return du * 360.0 / PANO_W < LIGHT_DEDUP_DEG and abs(d["pano_v"] - e["pano_v"]) < 60
        daz = abs(d["az"] - e["az"])
        daz = min(daz, 360 - daz)
        tol_az = max(OBJ_DEDUP_DEG, 0.5 * max(d["width_deg"], e["width_deg"]))
        tol_el = max(OBJ_DEDUP_DEG, 0.5 * max(d["height_deg"], e["height_deg"]))
        return daz < tol_az and abs(d["el"] - e["el"]) < tol_el

    cands.sort(key=lambda c: -score(c[1]))
    prim = []
    for k, d in cands:
        p = next((e for e in prim if same(d, e)), None)
        if p is None:
            d["seen_in"] = [d["view"]]
            prim.append(d)
        else:
            d["dup_of"] = p
            p["seen_in"].append(d["view"])
            stats["dup"] += 1
    counters = {}
    for d in sorted(prim, key=lambda d: (d["label"], d["az"])):
        letter = ID_LETTER.get(d["label"], "D")
        counters[letter] = counters.get(letter, 0) + 1
        d["short_id"] = f"{letter}{counters[letter]:02d}"
        d["det_id"] = f"{prefix}_{d['short_id']}"
    new_others = [[] for _ in others]
    for k, d in cands:
        if "dup_of" in d:
            d["short_id"], d["det_id"] = d["dup_of"]["short_id"], d["dup_of"]["det_id"]
        new_others[k].append(d)
    prim.sort(key=lambda d: (ID_LETTER.get(d["label"], "D"), d["az"]))
    return new_others, prim, stats

# ----------------------------------------------------------------------------
# One photo
# ----------------------------------------------------------------------------
TREE_COLS = ["image", "road_no", "tree_uid", "tree_id", "azimuth_deg", "elevation_deg",
             "width_deg", "height_deg", "area_deg2", "dist_to_road_deg", "in_row",
             "foot_az_deg", "foot_el_deg", "barrier_share", "trunk_found", "trunk_az_deg",
             "trunk_width_deg", "trunk_blocked_by", "pano_x", "pano_y"]
IGNORED_COLS = (TREE_COLS[:2] + ["ignored_uid", "ignored_id", "reason", "all_reasons"]
                + TREE_COLS[4:])
DET_COLS = ["image", "road_no", "det_id", "class", "conf", "azimuth_deg", "elevation_deg",
            "foot_az_deg", "foot_el_deg", "height_deg", "width_deg", "on_corridor", "n_views",
            "seen_in", "view", "x1", "y1", "x2", "y2", "area_px", "pano_x", "pano_y"]
ROW_COLS = ["image", "road_no", "road_axis_az_deg", "road_axis_bearing_deg",
            "road_axis_compass_deg", "pct_carriageway", "pct_footpath", "pct_row_verge",
            "pct_built", "pct_unbuilt", "sideA_built_pct", "sideA_unbuilt_pct",
            "sideB_built_pct", "sideB_unbuilt_pct", "both_built_pct", "both_unbuilt_pct",
            "row_sideA_m", "row_sideB_m", "row_width_m", "carriageway_width_m", "roads_image"]
FRONT_COLS = ["image", "road_no", "az_from", "az_to", "side", "built_px", "unbuilt_px",
              "frontage"]
IMAGE_COLS = ["image", "road_no", "prefix", "folder", "road_axis_az_deg",
              "road_axis_bearing_deg", "road_axis_compass_deg", "camera_height_m", "gps_lat",
              "gps_lon", "gps_alt_m", "pano_heading_deg", "datetime", "n_trees",
              "n_trees_ignored", "n_street_lights", "n_detections"]
CSV_TABLES = {"trees": TREE_COLS, "trees_ignored": IGNORED_COLS, "detections": DET_COLS,
              "row_summary": ROW_COLS, "row_frontage": FRONT_COLS}


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def tree_row(t, orig_w, orig_h):
    return [t["azimuth_deg"], t["elevation_deg"], t["width_deg"], t["height_deg"],
            t["area_deg2"], t["road_gap_deg"], int(t["in_row"]), t["foot_az_deg"],
            t["foot_el_deg"], t["barrier_share"], int(t["trunk_found"]), t["trunk_az_deg"],
            t["trunk_width_deg"], t["trunk_blocked_by"],
            round(t["pano_x"] * orig_w / PANO_W), round(t["pano_y"] * orig_h / PANO_H)]


def process_photo(f, out_root, seg, yolo, device, grid, args, road_no):
    """Process ONE panorama on its own. Everything goes to <out_root>/<prefix>/ so photos
    can be merged into a road-level result later. Returns the photo's metadata dict."""
    prefix = image_prefix(f.stem, road_no)
    out = out_root / prefix
    vdir = out / "views"
    vdir.mkdir(parents=True, exist_ok=True)

    pil = Image.open(f)
    meta_photo = photo_metadata(f, pil)
    pil = pil.convert("RGB")
    orig_w, orig_h = pil.size
    pano = np.array(pil)
    base = np.array(pil.resize((PANO_W, PANO_H), Image.LANCZOS))
    del pil

    views, tree_masks, palm_masks, lu_maps, others = [], [], [], [], []
    for yaw, pitch, view in split_panorama(pano):
        label_map = seg.predict(view)
        lu = seg.landuse(label_map)
        lu_maps.append(lu)
        tree_masks.append(lu == LU_TREE)
        if seg.palm_ids:
            palm_masks.append(np.isin(label_map, seg.palm_ids))
        insts = extract_poles(label_map, seg.light_ids, seg.pole_ids, VIEW_SIZE)
        if yolo is not None:
            insts = reconcile_lights(insts, yolo_detect(yolo, view, device))
        views.append((yaw, pitch, view))
        others.append(insts)
        print(f"  {prefix}_y{yaw}_p{pitch}: segmented")
    del pano

    # OR-blend the two nearest views along view borders, then close small cut lines there
    tree_pano = smooth_view_seams(stitch_map(grid, tree_masks, bool, blend=True),
                                  grid.seam_band)
    palm_pano = stitch_map(grid, palm_masks, bool, blend=True) if palm_masks else None
    lu_pano = stitch_map(grid, lu_maps, np.int8)
    del tree_masks, palm_masks, lu_maps

    # ---- road axis + right-of-way -------------------------------------------------------
    theta = road_axis_deg(lu_pano)
    ground = ground_coords(args.camera_height, theta) \
        if (args.camera_height and theta is not None) else None
    row = compute_row(lu_pano, args.row_verge_deg, ground, args.row_verge_m)
    widths = row_widths(lu_pano, row, ground) if ground is not None else {}
    bearing = "" if theta is None else "{} / {}".format(*axis_bearings(theta))
    compass = ""
    if theta is not None and meta_photo["pano_heading_deg"] is not None:
        c = (meta_photo["pano_heading_deg"] + theta) % 360
        compass = f"{round(c % 180)} / {round(c % 180 + 180)}"

    # ---- trees: trunks first, then the main-road filters --------------------------------
    roadside_only = not args.all_trees
    road_surface = np.isin(lu_pano, (LU_ROAD, LU_FOOTPATH))   # people / vehicles: neutral
    base_mask = None if args.no_trunks else np.isin(lu_pano, TRUNK_BASE_CODES)
    id_map, trees, skip_map, trunk_map, hidden_map, skipped = split_trees(
        tree_pano, args.split_h, args.merge_ratio,
        road_mask=road_surface if roadside_only else None,
        max_road_gap_px=args.road_gap_deg / (360.0 / PANO_W),
        row_mask=row, base_mask=base_mask, trunk_merge=args.trunk_merge,
        require_trunk=args.trunk_only,
        built_mask=None if args.keep_built else np.isin(lu_pano, BUILT_CODES),
        built_tol=args.built_tol, lu_map=lu_pano, infer_trunk=not args.no_infer_trunk,
        hidden_drop=args.hidden_trunk_drop, palm_mask=palm_pano,
        barrier_tol=None if (args.no_barrier_check or not roadside_only) else args.barrier_tol,
        min_foot_depr_deg=args.min_foot_depr_deg
        if (roadside_only and args.min_foot_depr_deg > 0) else None)
    n_real = sum(t["trunk_found"] == 1 for t in trees)
    n_hid = sum(t["trunk_found"] == 2 for t in trees)
    hidden_ids = {t["id"] for t in trees if t["trunk_found"] == 2}
    why = {}
    for t in skipped:
        why[t["reason"]] = why.get(t["reason"], 0) + 1
    print(f"{f.name} [{prefix}]: {len(trees)} {'roadside ' if roadside_only else ''}trees, "
          f"{n_real} by a visible trunk, {n_hid} by an inferred (hidden) trunk, "
          f"{len(trees) - n_real - n_hid} by crown shape | ignored {len(skipped)}"
          + (f" ({', '.join(f'{v} {k}' for k, v in sorted(why.items()))})" if why else ""))

    others, objects, ls = finalize_detections(others, grid, lu_pano, row, args, prefix)
    lights = [d for d in objects if d["label"] == "street_light"]
    print(f"  street lights kept: {len(lights)} (dropped: {ls['short']} short, {ls['pole']} "
          f"plain poles, {ls['in_built']} in building area, {ls['off_road']} off the main "
          f"road; {ls['dup']} duplicate views merged) | other objects: "
          f"{len(objects) - len(lights)}")

    # ---- images -------------------------------------------------------------------------
    pano_img = draw_ids(base, id_map, 1.6, trunk_map, hidden_map, hidden_ids)
    for d in lights:
        cv2.circle(pano_img, (d["pano_u"], d["pano_v"]), 14, COLORS["street_light"], -1)
        cv2.circle(pano_img, (d["pano_u"], d["pano_v"]), 14, (0, 0, 0), 2)
        put_label(pano_img, d["short_id"], d["pano_u"], d["pano_v"] - 34, 1.0,
                  COLORS["street_light"])
    if args.show_skipped:
        pano_img = draw_skipped(pano_img, skip_map, 1.6, skipped)
    Image.fromarray(pano_img).save(out / f"{prefix}_trees_pano.jpg", quality=92)

    roads_name = ""
    if not args.no_roads_image:
        roads_name = f"{prefix}_roads_pano.jpg"
        Image.fromarray(draw_roads(base, lu_pano, row, theta, lights, widths)).save(
            out / roads_name, quality=92)

    for k, ((yaw, pitch, view), insts) in enumerate(zip(views, others)):
        pu, pv = grid.view_uv[k]
        img = draw_ids(view, id_map[pv, pu], 1.0, trunk_map[pv, pu], hidden_map[pv, pu],
                       hidden_ids)
        if args.show_skipped:
            img = draw_skipped(img, skip_map[pv, pu], 1.0, skipped)
        img = draw_other(img, insts)
        Image.fromarray(img).save(vdir / f"{prefix}_y{yaw}_p{pitch}_det.jpg", quality=92)

    # ---- tables ---------------------------------------------------------------------------
    tree_rows = [[f.name, road_no, f"{prefix}_T{t['id']:02d}", t["id"]]
                 + tree_row(t, orig_w, orig_h) for t in trees]
    ign_rows = [[f.name, road_no, f"{prefix}_X{t['id']:02d}", t["id"], t["reason"],
                 t["all_reasons"]] + tree_row(t, orig_w, orig_h)
                for t in skipped]
    det_rows = []
    for d in objects:
        det_rows.append([f.name, road_no, d["det_id"], d["label"],
                         round(d["conf"], 3) if "conf" in d else "", d["az"], d["el"],
                         d["foot_az"], d["foot_el"], d["height_deg"], d["width_deg"],
                         d["on_corridor"], len(d["seen_in"]), ";".join(d["seen_in"]),
                         d["view"], *d["box"], d["area"],
                         round(d["pano_u"] * orig_w / PANO_W),
                         round(d["pano_v"] * orig_h / PANO_H)])
    write_csv(out / f"{prefix}_trees.csv", TREE_COLS, tree_rows)
    write_csv(out / f"{prefix}_trees_ignored.csv", IGNORED_COLS, ign_rows)
    write_csv(out / f"{prefix}_detections.csv", DET_COLS, det_rows)

    if not args.no_row:
        bins = frontage_bins(lu_pano, row, theta)
        shares, sides = landuse_shares(lu_pano, row), side_summary(bins)
        Image.fromarray(draw_landuse(base, lu_pano, row, bins, theta)).save(
            out / f"{prefix}_row_pano.jpg", quality=92)
        write_csv(out / f"{prefix}_row_summary.csv", ROW_COLS, [[
            f.name, road_no, "" if theta is None else round(theta, 1), bearing, compass,
            shares["carriageway"], shares["footpath"], shares["row_verge"],
            shares["built"], shares["unbuilt"], *sides["A"], *sides["B"], *sides["all"],
            widths.get("A", ""), widths.get("B", ""), widths.get("width", ""),
            widths.get("carriageway", ""), roads_name]])
        write_csv(out / f"{prefix}_row_frontage.csv", FRONT_COLS,
                  [[f.name, road_no, round(b["az0"]), round(b["az1"]), b["side"],
                    b["built_px"], b["unbuilt_px"], b["label"]] for b in bins])
        print(f"  ROW: road axis {bearing or '?'} deg | frontage built "
              f"{sides['all'][0]}% / unbuilt {sides['all'][1]}%"
              + (f" | ROW width ~{widths['width']} m" if "width" in widths else ""))

    # ---- per-photo metadata: what the later road-level merge / map matching needs --------
    meta = {
        "image": f.name, "source_path": str(f.resolve()), "road_no": road_no,
        "prefix": prefix, "folder": prefix, "image_size": [orig_w, orig_h],
        "angle_convention": "azimuth_deg -180..180, 0 = panorama centre column, +90 = "
                            "right; elevation_deg +90 up, 0 = horizon. Not north-referenced "
                            "unless pano_heading_deg is known.",
        "road_axis_az_deg": None if theta is None else round(theta, 2),
        "road_axis_bearing_deg": bearing, "road_axis_compass_deg": compass,
        "camera_height_m": args.camera_height,
        "row_widths_m": widths,
        **meta_photo,
        "counts": {"trees": len(trees), "trees_ignored": len(skipped),
                   "street_lights": len(lights), "detections": len(objects)},
        "ignored_by_reason": why,
        "settings": {k: getattr(args, k) for k in (
            "road_gap_deg", "barrier_tol", "no_barrier_check", "min_foot_depr_deg",
            "all_trees", "trunk_only", "keep_poles", "keep_built", "built_tol",
            "light_min_height_frac", "seg_model", "yolo_model", "no_yolo")},
        "files": sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()),
    }
    with open(out / f"{prefix}_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def collect_outputs(out_root):
    """Rebuild the combined CSVs in the output folder from every per-photo folder in it
    (simple concatenation, no merging): trees.csv, trees_ignored.csv, detections.csv,
    row_summary.csv, row_frontage.csv, plus images.csv (one row per photo)."""
    metas = []
    for mp in sorted(out_root.glob("*/*_meta.json")):
        try:
            with open(mp) as fh:
                m = json.load(fh)
        except Exception:
            continue
        if m.get("prefix") and mp.name == f"{m['prefix']}_meta.json":
            metas.append((mp.parent, m))
    for name, header in CSV_TABLES.items():
        rows = []
        for folder, m in metas:
            p = folder / f"{m['prefix']}_{name}.csv"
            if not p.exists():
                continue
            with open(p, newline="") as fh:
                r = list(csv.reader(fh))
            if r and r[0] == header:
                rows += r[1:]
            else:
                print(f"  skipped {p} (different columns, from an older run?)")
        write_csv(out_root / f"{name}.csv", header, rows)
    write_csv(out_root / "images.csv", IMAGE_COLS, [[
        m["image"], m["road_no"], m["prefix"], folder.name, m["road_axis_az_deg"],
        m["road_axis_bearing_deg"], m["road_axis_compass_deg"], m["camera_height_m"],
        m["gps_lat"], m["gps_lon"], m["gps_alt_m"], m["pano_heading_deg"], m["datetime"],
        m["counts"]["trees"], m["counts"]["trees_ignored"], m["counts"]["street_lights"],
        m["counts"]["detections"]] for folder, m in metas])
    return len(metas)


def quiet_hf_logging():
    """Silence Hugging Face Hub / transformers log warnings (e.g. the unauthenticated
    requests notice). Called once the libraries can be imported."""
    try:
        from huggingface_hub.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass
    try:
        import transformers
        transformers.utils.logging.set_verbosity_error()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(
        description="Detect fixed main-road objects in equirectangular 360 street photos.")
    g = ap.add_argument_group("input / output")
    g.add_argument("--input", required=True,
                   help="one panorama (JPG / PNG) or a folder of panoramas")
    g.add_argument("--output", required=True,
                   help="output folder: one sub-folder per photo + combined CSVs")
    g.add_argument("--road-no", default=None,
                   help="road number of the photo(s); stored in every CSV row and in the "
                        "output file names (R<no>_<photo>_...)")
    g.add_argument("--road-map", default=None,
                   help="CSV with columns image,road_no mapping photos to road numbers "
                        "(used when --road-no is not given; file names like R12_xxx.jpg "
                        "or road-12_xxx.jpg are read as well)")
    g.add_argument("--split-only", action="store_true", help="only save flat views")
    g = ap.add_argument_group("models / runtime")
    g.add_argument("--seg-model", default="nvidia/segformer-b5-finetuned-ade-640-640",
                   help="SegFormer ADE20K checkpoint (b2 = faster, b5 = most accurate)")
    g.add_argument("--no-yolo", action="store_true", help="skip sign/camera detector")
    g.add_argument("--yolo-model", default="yolov8l-worldv2.pt")
    g.add_argument("--device", default="auto", help="auto | mps | cpu | cuda")
    g.add_argument("--insecure", action="store_true",
                   help="skip SSL certificate checks for model downloads")
    g.add_argument("--hf-token", default=None,
                   help="Hugging Face token for model downloads (default: env HF_TOKEN)")
    g = ap.add_argument_group("roadside tree filter")
    g.add_argument("--road-gap-deg", type=float, default=DEFAULT_ROAD_GAP_DEG,
                   help="a tree counts as roadside if its base is within this many degrees of "
                        "the road/footpath or inside the ROW (bigger = more trees kept)")
    g.add_argument("--barrier-tol", type=float, default=DEFAULT_BARRIER_TOL,
                   help="a tree is ignored as 'behind_barrier' if even the clearest path from "
                        "its foot to the road is at least this share wall / building / fence "
                        "(lower = stricter)")
    g.add_argument("--no-barrier-check", action="store_true",
                   help="do not ignore trees with a wall / building / fence before the road")
    g.add_argument("--min-foot-depr-deg", type=float, default=DEFAULT_MIN_FOOT_DEPR_DEG,
                   help="a tree whose foot is less than this many degrees below the horizon "
                        "is distant background and ignored (0 = off)")
    g.add_argument("--all-trees", action="store_true",
                   help="turn the road filters off (far / barrier / horizon) and number every "
                        "tree")
    g.add_argument("--show-skipped", action="store_true",
                   help="outline ignored trees, coloured and labelled by the reason")
    g.add_argument("--keep-built", action="store_true",
                   help="do not drop trees / street lights that stand inside building areas")
    g.add_argument("--built-tol", type=float, default=BUILT_TOL,
                   help="share of building/wall pixels below an object's foot that marks it as "
                        "'inside buildings' (lower = stricter, 0.3 default)")
    g = ap.add_argument_group("tree splitting")
    g.add_argument("--trunk-only", action="store_true",
                   help="keep only trees with a real or inferred (hidden) trunk")
    g.add_argument("--split-h", type=float, default=2.0,
                   help="how easily candidate trees are proposed (small = more candidates)")
    g.add_argument("--merge-ratio", type=float, default=0.8,
                   help="candidates joined by a neck this wide (fraction of the smaller crown) "
                        "become one tree: lower = fewer, bigger trees; higher = more splits")
    g.add_argument("--trunk-merge", type=float, default=1.0,
                   help="trunks closer than this x their thickness are ONE tree (forked / "
                        "multi-stem). Higher = fewer trees, lower = split more")
    g.add_argument("--no-trunks", action="store_true",
                   help="split trees by crown shape only (old behaviour)")
    g.add_argument("--no-infer-trunk", action="store_true",
                   help="do not infer trunks hidden behind people / vehicles / walls / "
                        "bushes / signboards")
    g.add_argument("--hidden-trunk-drop", type=float, default=HIDDEN_DROP_FACTOR,
                   help="max drop (x crown width) searched below a crown for the ground "
                        "when inferring a hidden trunk")
    g = ap.add_argument_group("street lights / poles")
    g.add_argument("--keep-poles", action="store_true",
                   help="also output plain poles without a lamp (off by default)")
    g.add_argument("--light-min-height-frac", type=float, default=LIGHT_MIN_HEIGHT_FRAC,
                   help="street lights shorter than this fraction of a view are ignored "
                        "(0.30 = tall lamp posts only; lower keeps more)")
    g = ap.add_argument_group("right-of-way")
    g.add_argument("--camera-height", type=float, default=None,
                   help="camera height above the road in metres; enables widths in metres")
    g.add_argument("--row-verge-deg", type=float, default=DEFAULT_ROW_VERGE_DEG,
                   help="how far the ROW may extend beyond road/footpath, in degrees of "
                        "image (used when --camera-height is not given)")
    g.add_argument("--row-verge-m", type=float, default=DEFAULT_ROW_VERGE_M,
                   help="how far the ROW may extend beyond road/footpath edge, in metres "
                        "(used with --camera-height)")
    g.add_argument("--no-row", action="store_true",
                   help="skip the ROW / built / unbuilt outputs")
    g.add_argument("--no-roads-image", action="store_true",
                   help="do not write the roads-only panorama")
    args = ap.parse_args()
    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token
    if args.insecure:
        disable_ssl_verify()

    inp, out = Path(args.input), Path(args.output)
    if not inp.exists():
        ap.error(f"--input not found: {inp}")
    out.mkdir(parents=True, exist_ok=True)
    files = [inp] if inp.is_file() else sorted(
        p for p in inp.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and not p.name.startswith("."))
    if not files:
        ap.error(f"no JPG / PNG panoramas in {inp}")
    road_map = load_road_map(args.road_map)

    if args.split_only:
        for f in files:
            prefix = image_prefix(f.stem, resolve_road_no(f, args, road_map))
            vdir = out / prefix / "views"
            vdir.mkdir(parents=True, exist_ok=True)
            for yaw, pitch, view in split_panorama(np.array(Image.open(f).convert("RGB"))):
                Image.fromarray(view).save(vdir / f"{prefix}_y{yaw}_p{pitch}.jpg", quality=92)
        return

    import torch
    quiet_hf_logging()
    device = args.device
    if device == "auto":
        device = ("mps" if torch.backends.mps.is_available()
                  else "cuda" if torch.cuda.is_available() else "cpu")
    print("using device:", device)
    seg = Segmenter(args.seg_model, device)
    yolo = None
    if not args.no_yolo:
        from ultralytics import YOLOWorld
        yolo = YOLOWorld(args.yolo_model)
        yolo.set_classes(YOLO_CLASSES)

    print("preparing panorama grid ...")
    grid = PanoGrid()
    for f in files:          # every photo on its own: merged into one road result later
        road_no = resolve_road_no(f, args, road_map)
        process_photo(f, out, seg, yolo, device, grid, args, road_no)
    n = collect_outputs(out)
    print(f"wrote results to {out} ({len(files)} photo(s) this run, {n} in the combined CSVs)")


if __name__ == "__main__":
    main()