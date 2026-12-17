"""
Full scene classification of an equirectangular 360 street photo.

  * EVERY PIXEL gets a class: sky, cloud, tree, palm, grass, bush, earth, road, footpath,
    building, wall, fence, vehicle, person, pole, street light, signboard, traffic cone ...
    -> <prefix>_classes_pano.jpg (colour map + legend) and <prefix>_class_areas.csv
  * TREES are found ONE BY ONE: Grounding-DINO finds a box per tree in each flat view, SAM 2
    cuts the exact outline inside that box, and the outline is clipped to the SegFormer
    tree pixels. Two touching crowns therefore stay two trees. Boxes that just wrap a group
    of trees are dropped. The same tree seen in two views is merged once in the panorama.
  * NEAR vs FAR trees: the foot of each tree (its lowest point) gives the distance
    (camera height / tan(depression)). Trees farther than --max-dist-m, or whose foot is at
    the horizon, are recognised and drawn (grey, "far") but NOT counted.
  * OBJECTS: street lamps, road signs, traffic cones, poles, vehicles, people ... each with an
    id, class, confidence, azimuth / elevation -> <prefix>_objects.csv

Models (all already in the local HuggingFace cache):
    nvidia/segformer-b5-finetuned-ade-640-640, IDEA-Research/grounding-dino-tiny,
    facebook/sam2.1-hiera-tiny

Usage:
    venv/bin/python classify_scene.py --input T1.jpg --output results_classify
    venv/bin/python classify_scene.py --input photos/ --output results_classify --max-dist-m 40
"""
import os
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # shared helpers
import detect_street_objects as dso  # noqa: E402
from detect_street_objects import (PANO_W, PANO_H, VIEW_SIZE, PanoGrid, Segmenter,
                                   split_panorama, stitch_map)

# 8 directions x 3 tilts: the -45 deg ring looks at the ground around the camera, so road and
# footpath there are really classified instead of guessed. Trees / lamps / signs are only
# searched in the level and upward views; cones also in the downward ones.
GROUND_PITCH = -45
ZENITH_PITCH = 90
VIEWS = [(yaw, pitch) for pitch in (0, 25, GROUND_PITCH) for yaw in dso.YAWS] + \
    [(0, ZENITH_PITCH)]                       # straight up: tree crowns / sky overhead
dso.VIEWS = VIEWS


TREE_PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (245, 130, 48), (145, 30, 180),
                (240, 50, 230), (210, 245, 60), (250, 190, 212), (170, 110, 40), (128, 128, 0),
                (255, 250, 200), (220, 190, 255), (0, 128, 0), (200, 0, 120), (255, 160, 120),
                (150, 220, 120), (190, 80, 255), (255, 200, 0)]


def tree_color(i):
    """Tree colours: reds, oranges, yellows, greens, purples - never cyan / blue (cyan is kept
    for street lamps, blue for road and sky)."""
    return TREE_PALETTE[(i - 1) % len(TREE_PALETTE)]


LAMP_RGB = (0, 235, 255)          # street lamps: solid cyan, nothing else uses it

Image.MAX_IMAGE_PIXELS = None

# ---------------------------------------------------------------------------------------
# Display classes for the full map: name -> (RGB, ADE20K names that fall in it)
# ---------------------------------------------------------------------------------------
STUFF = [
    ("sky",           (110, 170, 255), {"sky"}),
    ("cloud",         (235, 240, 250), set()),                       # split out of sky
    ("tree",          (30, 140, 40),   {"tree"}),
    ("palm",          (120, 200, 40),  {"palm", "palm tree"}),
    ("grass",         (150, 230, 100), {"grass", "field"}),
    ("bush / plant",  (60, 190, 120),  {"plant", "flora", "bush", "shrub", "flower"}),
    ("earth / soil",  (160, 120, 80),  {"earth", "sand", "dirt track", "land", "hill", "rock",
                                        "mountain"}),
    ("road",          (90, 90, 100),   {"road"}),
    ("footpath",      (230, 200, 60),  {"sidewalk", "pavement", "path", "floor"}),
    ("building",      (200, 80, 60),   {"building", "edifice", "house", "skyscraper", "hovel",
                                        "tower", "booth", "awning", "windowpane", "door",
                                        "column", "stairs", "step", "stairway", "roof"}),
    ("wall",          (170, 100, 160), {"wall"}),
    ("fence / railing", (240, 140, 200), {"fence", "railing", "bannister", "rail"}),
    ("vehicle",       (0, 0, 200),     {"car", "truck", "bus", "van", "bicycle", "minibike",
                                        "motorbike"}),
    ("person",        (255, 0, 0),     {"person"}),
    ("pole",          (0, 200, 220),   {"pole"}),
    ("street light",  (255, 150, 0),   {"streetlight", "street lamp", "lamp"}),
    ("signboard",     (255, 60, 140),  {"signboard", "sign", "traffic light"}),
    ("water",         (0, 120, 200),   {"water", "river", "lake", "sea"}),
]
OTHER_RGB = (60, 60, 60)
# objects from the detector are painted over the map with these classes
OBJ_STUFF = {"traffic cone": ("traffic cone", (255, 90, 0))}

# ---------------------------------------------------------------------------------------
# Detector prompts: prompt -> (class, min confidence)
# ---------------------------------------------------------------------------------------
TREE_PROMPTS = {"tree": 0.25, "palm tree": 0.25}
OBJ_PROMPTS = {
    "street lamp": ("street_light", 0.30),
    "lamp post": ("street_light", 0.30),
    "road sign": ("road_sign", 0.30),
    "traffic sign": ("road_sign", 0.30),
    "traffic cone": ("traffic_cone", 0.40),
}
OBJ_COLORS = {"street_light": (255, 150, 0), "road_sign": (255, 40, 120),
              "traffic_cone": (255, 90, 0), "pole": (0, 200, 220), "car": (60, 60, 255),
              "motorcycle": (120, 60, 255), "bicycle": (160, 100, 255), "person": (255, 0, 0)}
OBJ_LETTER = {"street_light": "L", "road_sign": "S", "traffic_cone": "K", "pole": "P",
              "car": "V", "motorcycle": "M", "bicycle": "B", "person": "H"}

BORDER_PX = 6                # a mask this close to a view edge is "cut" by the view border
GROUP_INSIDE = 0.7           # a box with >= 2 other boxes this much inside it is a group box
TREE_MIN_PX = 250            # smallest tree in the 4096x2048 panorama
OBJ_DEDUP_DEG = 3.0


# ---------------------------------------------------------------------------------------
class Detector:
    """Grounding-DINO (text -> boxes) + SAM 2 (box -> exact mask)."""

    def __init__(self, device):
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                                  Sam2Model, Sam2Processor)
        self.device = device
        name = "IDEA-Research/grounding-dino-tiny"
        self.dproc = AutoProcessor.from_pretrained(name)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(device).eval()
        name = "facebook/sam2.1-hiera-tiny"
        self.sproc = Sam2Processor.from_pretrained(name)
        self.sam = Sam2Model.from_pretrained(name).to(device).eval()

    @torch.no_grad()
    def boxes(self, img, prompts, thresholds):
        text = ". ".join(prompts) + "."
        inp = self.dproc(images=Image.fromarray(img), text=text, return_tensors="pt").to(self.device)
        out = self.dino(**inp)
        res = self.dproc.post_process_grounded_object_detection(
            out, inp["input_ids"], threshold=min(thresholds.values()), text_threshold=0.2,
            target_sizes=[img.shape[:2]])[0]
        labels = res.get("text_labels", res.get("labels"))
        dets = []
        for box, score, lab in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), labels):
            lab = str(lab).strip()
            key = next((p for p in prompts if p == lab), None) or \
                next((p for p in prompts if p in lab or lab in p), None)
            if key is None or score < thresholds[key]:
                continue
            dets.append({"prompt": key, "box": box.astype(float), "score": float(score)})
        return dets

    @torch.no_grad()
    def masks(self, img, boxes):
        if not boxes:
            return []
        inp = self.sproc(images=Image.fromarray(img), input_boxes=[[list(map(float, b)) for b in boxes]],
                         return_tensors="pt").to(self.device)
        out = self.sam(**inp, multimask_output=False)
        m = self.sproc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu())[0]
        return [mm[0].numpy() > 0 for mm in m]


def sam_prompted(det, img, boxes, points, labels):
    """SAM 2 with, per object, one box plus positive / negative points."""
    if not boxes:
        return []
    inp = det.sproc(images=Image.fromarray(img), input_boxes=[[list(map(float, b)) for b in boxes]],
                    input_points=[[[list(map(float, p_)) for p_ in pts] for pts in points]],
                    input_labels=[[list(map(int, l_)) for l_ in labels]],
                    return_tensors="pt").to(det.device)
    with torch.no_grad():
        out = det.sam(**inp, multimask_output=False)
    m = det.sproc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu())[0]
    return [mm[0].numpy() > 0 for mm in m]


def nms(dets, thr=0.5):
    dets = sorted(dets, key=lambda d: -d["score"])
    keep = []
    for d in dets:
        if all(dso.iou(d["box"], k["box"]) < thr for k in keep):
            keep.append(d)
    return keep


def inside_frac(a, b):
    """Share of box a that lies inside box b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1)
    return ix * iy / area


def drop_group_boxes(dets):
    """A box that holds two or more other tree boxes is a group of trees, not one tree."""
    out = []
    for d in dets:
        inner = [o for o in dets if o is not d and inside_frac(o["box"], d["box"]) > GROUP_INSIDE
                 and (o["box"][2] - o["box"][0]) < 0.8 * (d["box"][2] - d["box"][0])]
        if len(inner) < 2:
            out.append(d)
    return out


def to_pano_idx(grid, k, mask):
    """Flat-view mask -> sorted unique flat indices of the panorama pixels it covers."""
    pu, pv = grid.view_uv[k]
    idx = np.unique(pv[mask].astype(np.int64) * PANO_W + pu[mask])
    return idx


def fill_idx(idx, k=5):
    """Close small holes left by view->pano scattering."""
    if len(idx) == 0:
        return idx
    m = np.zeros(PANO_H * PANO_W, np.uint8)
    m[idx] = 1
    m = m.reshape(PANO_H, PANO_W)
    ys, xs = np.divmod(idx, PANO_W)
    y0, y1 = max(ys.min() - k, 0), min(ys.max() + k + 1, PANO_H)
    shift = 0
    if xs.max() - xs.min() > PANO_W // 2:              # crosses the 360 seam
        shift = PANO_W // 2
        m = np.roll(m, shift, axis=1)
        xs = (xs + shift) % PANO_W
    x0, x1 = max(xs.min() - k, 0), min(xs.max() + k + 1, PANO_W)
    sub = m[y0:y1, x0:x1]
    sub[:] = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    if shift:
        m = np.roll(m, -shift, axis=1)
    return np.flatnonzero(m.ravel())


def ang(u, v):
    return (u + 0.5) / PANO_W * 360 - 180, 90 - (v + 0.5) / PANO_H * 180


def circ_mean_u(xs):
    a = xs / PANO_W * 2 * np.pi
    m = math.atan2(np.sin(a).mean(), np.cos(a).mean()) % (2 * np.pi)
    return int(m / (2 * np.pi) * PANO_W) % PANO_W


# ---------------------------------------------------------------------------------------
def merge_views(insts):
    """Same object seen in several flat views -> one panorama object.
    insts: dicts with idx (pano indices), score, cut (touches view border)."""
    insts = sorted(insts, key=lambda d: (d["cut"], -len(d["idx"])))
    clusters = []
    for d in insts:
        best, best_ov = None, 0.0
        for c in clusters:
            inter = len(np.intersect1d(d["idx"], c["idx"], assume_unique=True))
            if not inter:
                continue
            small = min(len(d["idx"]), len(c["idx"]))
            ov = inter / small
            union_r = inter / max(len(d["idx"]), len(c["idx"]))
            same = ov > 0.6 and (union_r > 0.3 or d["cut"] or c["cut_only"])
            if same and ov > best_ov:
                best, best_ov = c, ov
        if best is None:
            clusters.append({**d, "views": [d["view"]], "cut_only": d["cut"]})
        else:
            if not d["cut"] or best["cut_only"]:
                best["idx"] = np.union1d(best["idx"], d["idx"])
                best["raw"] = np.union1d(best["raw"], d["raw"])
            best["score"] = max(best["score"], d["score"])
            best["views"].append(d["view"])
            best["cut_only"] = best["cut_only"] and d["cut"]
    return clusters


def resolve_trees(clusters, tree_mask_flat, leaf=None):
    """One tree per pixel. Clusters that hold 2+ other trees are groups -> dropped. Where two
    trees claim the same pixels, each pixel goes to the tree whose LEAVES (colour + texture)
    it looks like; without leaf features, to the smaller (more specific) tree."""
    clusters = [c for c in clusters if len(c["idx"]) >= TREE_MIN_PX]
    keep = []
    for c in clusters:
        inner = 0
        for o in clusters:
            if o is c or len(o["idx"]) > 0.7 * len(c["idx"]):
                continue
            inter = len(np.intersect1d(o["idx"], c["idx"], assume_unique=True))
            if inter > 0.6 * len(o["idx"]):
                inner += 1
        if inner < 2:
            keep.append(c)
    lab = np.zeros(PANO_H * PANO_W, np.int32)
    keep.sort(key=lambda c: -len(c["idx"]))             # big first, small overwrite
    if leaf is None:
        for i, c in enumerate(keep, 1):
            lab[c["idx"]] = i
    else:
        claims = np.zeros(PANO_H * PANO_W, np.int16)
        for c in keep:
            claims[c["idx"]] += 1
        means = []
        for c in keep:                                   # leaf signature of each tree
            solo = c["idx"][claims[c["idx"]] == 1]
            solo = solo[tree_mask_flat[solo]]
            means.append(leaf[solo].mean(0) if len(solo) > 50 else leaf[c["idx"]].mean(0))
        for i, c in enumerate(keep, 1):
            idx = c["idx"]
            cur = lab[idx]
            free = cur == 0
            lab[idx[free]] = i
            taken = idx[~free]
            if len(taken):
                prev = cur[~free]
                d_new = np.linalg.norm(leaf[taken] - means[i - 1], axis=1)
                d_old = np.linalg.norm(leaf[taken] - np.stack([means[j - 1] for j in prev]), axis=1)
                # small trees still win ties (they are the more specific box)
                win = d_new <= d_old * 1.05
                lab[taken[win]] = i
    lab[~tree_mask_flat] = 0
    if leaf is not None and len(keep) < 250:
        # majority-like filter: each pixel takes the label most of its neighbours have, so
        # the border between two trees is one clean line, not a speckled mix
        img = lab.reshape(PANO_H, PANO_W).astype(np.uint8)
        sm = img
        for _ in range(2):
            sm = cv2.medianBlur(sm, 9)
        sm = sm.ravel().astype(np.int32)
        fix = (lab > 0) & (sm > 0)
        lab[fix] = sm[fix]
    out = []
    for i, c in enumerate(keep, 1):
        own = np.flatnonzero(lab == i)
        if len(own) >= TREE_MIN_PX and len(own) >= 0.25 * len(c["idx"]):
            c["own"] = own
            out.append(c)
    return out


def split_by_leaves(c, leaf, min_sep, depth=0):
    """Two trees seen as one: the crown has two halves with clearly different leaves (colour /
    texture) side by side. k-means on the leaf features; split only when the two groups are
    big, really different, and lie left / right of each other (not light / shade of one
    crown, which is mostly top / bottom and close in colour)."""
    own = c["own"]
    if len(own) < 8000 or depth > 1:
        return [c]
    ys, xs = np.divmod(own, PANO_W)
    u = circ_mean_u(xs)
    rel = (xs - u + PANO_W // 2) % PANO_W
    f = leaf[own].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lbl, cen = cv2.kmeans(f, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.ravel()
    share = np.bincount(lbl, minlength=2) / len(lbl)
    if share.min() < 0.25 or np.linalg.norm(cen[0][:2] - cen[1][:2]) < min_sep:
        return [c]
    x0, x1 = rel[lbl == 0].mean(), rel[lbl == 1].mean()
    width = np.percentile(rel, 97) - np.percentile(rel, 3)
    if abs(x0 - x1) < 0.3 * width:
        return [c]
    mid = (x0 + x1) / 2
    left = 0 if x0 < x1 else 1
    if (rel[lbl == left] < mid).mean() < 0.7 or (rel[lbl != left] >= mid).mean() < 0.7:
        return [c]
    # clean label map: majority vote in a 21 px window, inside the crown only
    rx0, ry0 = rel.min(), ys.min()
    h, w = ys.max() - ry0 + 1, rel.max() - rx0 + 1
    votes = np.zeros((2, h, w), np.float32)
    votes[lbl, ys - ry0, rel - rx0] = 1
    votes = np.stack([cv2.blur(v, (21, 21)) for v in votes])
    side = votes[:, ys - ry0, rel - rx0].argmax(0)
    parts = []
    for k in (0, 1):
        idx = own[side == k]
        if len(idx) < TREE_MIN_PX * 4:
            return [c]
        pr = rel[side == k]
        rr = (np.divmod(c["raw"], PANO_W)[1] - u + PANO_W // 2) % PANO_W
        raw = c["raw"][(rr >= pr.min()) & (rr <= pr.max())]
        parts.append({**c, "own": idx, "idx": idx, "raw": raw if len(raw) > 50 else idx,
                      "leaf_split": True})
    out = []
    for p_ in parts:
        out += split_by_leaves(p_, leaf, min_sep, depth + 1)
    return out


args_trunk_fill = 0.5
args_crown_dip = 0.12           # crown-top dip between two trunks (x tree height) to split


def split_by_trunks(c, min_trunk_sep_frac=0.15):
    """Several trees seen as one blob: below the crown there are several separate trunks
    standing down to the ground. Each trunk is one tree; every crown pixel goes to the trunk
    closest to it sideways (crowns sit above their own trunk)."""
    own = c["own"]
    if len(own) < 6000:
        return [c]
    ys, xs = np.divmod(own, PANO_W)
    u = circ_mean_u(xs)
    rel = (xs - u + PANO_W // 2) % PANO_W
    top, foot = np.percentile(ys, 1), np.percentile(ys, 99.5)
    height = foot - top
    width = np.percentile(rel, 98) - np.percentile(rel, 2)
    if height < 60 or width < 60:
        return [c]
    # trunk band: lowest 25 % of the tree
    band_top = foot - 0.35 * height
    sel = ys >= band_top
    if sel.sum() < 50:
        return [c]
    r0 = rel.min()
    occ = np.zeros(int(rel.max() - r0) + 1, np.int32)
    np.add.at(occ, (rel[sel] - r0).astype(int), 1)
    lowest = np.full(len(occ), -1, np.int32)                 # lowest pixel per column
    np.maximum.at(lowest, (rel[sel] - r0).astype(int), ys[sel])
    # a stem column: solid through most of the band (hanging leaves only fill its top part)
    col_on = occ >= max(3, args_trunk_fill * (foot - band_top))
    trunks = []
    x = 0
    while x < len(col_on):
        if not col_on[x]:
            x += 1
            continue
        x2 = x
        while x2 + 1 < len(col_on) and (col_on[x2 + 1] or
                                       (x2 + 2 < len(col_on) and col_on[x2 + 2])):
            x2 += 1
        run_w = x2 - x + 1
        reach = lowest[x:x2 + 1].max()
        # a trunk: narrow, and it reaches down to (near) the foot line
        if run_w < 0.2 * width and reach >= foot - 0.2 * height:
            trunks.append((x + x2) / 2 + r0)
        x = x2 + 1
    # merge trunks closer than the minimum separation (forked stems of one tree)
    trunks.sort()
    merged = []
    for t in trunks:
        if merged and t - merged[-1][-1] < min_trunk_sep_frac * width:
            merged[-1].append(t)
        else:
            merged.append([t])
    centres = [float(np.mean(m)) for m in merged]
    # two trees side by side have a dip in the crown top between them; one tree with several
    # stems / hanging roots has one continuous dome -> only keep splits with a real dip
    if len(centres) >= 2:
        top_prof = np.full(int(rel.max() - r0) + 1, PANO_H, np.int32)
        np.minimum.at(top_prof, (rel - r0).astype(int), ys)
        top_prof = cv2.blur(top_prof.astype(np.float32)[None, :], (31, 1))[0]
        keep_c = [centres[0]]
        for cn in centres[1:]:
            a_, b_ = int(keep_c[-1] - r0), int(cn - r0)
            seg = top_prof[a_:b_ + 1]
            if len(seg) < 5:
                continue
            peak_l = top_prof[max(0, a_ - 40):a_ + 41].min()
            peak_r = top_prof[b_ - 40:min(len(top_prof), b_ + 41)].min()
            dip = seg.max() - max(peak_l, peak_r)        # rows: bigger = lower crown top
            if dip >= args_crown_dip * height:
                keep_c.append(cn)
            else:                                     # same crown: one tree, average trunk
                keep_c[-1] = (keep_c[-1] + cn) / 2
        centres = keep_c
    if os.environ.get("TRUNK_DEBUG") and len(own) > 60000:
        runs_dbg = []
        x = 0
        while x < len(col_on):
            if col_on[x]:
                x2 = x
                while x2 + 1 < len(col_on) and col_on[x2 + 1]:
                    x2 += 1
                runs_dbg.append((x, x2 - x + 1, int(lowest[x:x2 + 1].max())))
                x = x2 + 1
            else:
                x += 1
        print("   TRUNK_DEBUG size", len(own), "w", int(width), "h", int(height), "foot", int(foot),
              "runs(x,w,low)", runs_dbg[:25], "trunks", [int(t) for t in trunks])
    if len(centres) < 2:
        return [c]
    centres = np.array(centres)
    lab = np.abs(rel[:, None] - centres[None, :]).argmin(1)
    parts = []
    for k in range(len(centres)):
        idx = own[lab == k]
        if len(idx) < TREE_MIN_PX * 3:
            continue
        pr = rel[lab == k]
        rr = (np.divmod(c["raw"], PANO_W)[1] - u + PANO_W // 2) % PANO_W
        raw = c["raw"][(rr >= pr.min()) & (rr <= pr.max())]
        parts.append({**c, "own": idx, "idx": idx, "raw": raw if len(raw) > 50 else idx,
                      "trunk_split": True})
    return parts if len(parts) >= 2 else [c]


def split_canopy_group(c, full, det, leaf, args, dbg_dir=None, lamp_az=()):
    """A continuous canopy made of several trees (no dip in the crown top). The trunks are
    the reliable signal: one trunk = one tree.
      1. the blob is covered by close-up perspective views (at most --tile-fov-deg wide, so
         trunks are not stretched) cut from the full-resolution panorama; Grounding-DINO is
         asked for "tree trunk" in each;
      2. trunks must be upright, reach down near the tree's foot, lie under the crown, not be
         a lamp pole, and not be much thinner than the main trunks (hanging roots);
         trunks closer than --trunk-sep-deg are one forked trunk;
      3. SAM 2 traces every tree in its close-up: a box over the trunk's share of the crown,
         a positive point on its trunk, negative points on the neighbouring trunks. So the
         border between two trees follows the real leaf edges, not a straight line;
      4. each crown pixel goes to the tree whose SAM outline holds it (nearest trunk sideways
         and leaf likeness break ties / fill gaps)."""
    import py360convert
    own = c["own"]
    ys, xs = np.divmod(own, PANO_W)
    u = circ_mean_u(xs)
    rel = (xs - u + PANO_W // 2) % PANO_W
    lo, hi = np.percentile(rel, 2), np.percentile(rel, 98)
    width_px = hi - lo
    width_deg = width_px / PANO_W * 360
    if width_deg < args.group_min_deg or len(own) < 40000:
        return [c]
    _, foot_el = ang(u, int(np.percentile(ys, 99.5)))
    _, top_el = ang(u, int(np.percentile(ys, 1)))
    pitch = float(np.clip((foot_el + min(top_el, 60)) / 2, -20, 30))
    size = 1280
    # tiles across the blob
    n_t = max(1, math.ceil((width_deg + 20) / args.tile_fov_deg))
    span = width_deg + 20
    tiles = []
    for i in range(n_t):
        rel_c = lo - 10 / 360 * PANO_W + (i + 0.5) * span / n_t / 360 * PANO_W
        az_t = ang((u - PANO_W // 2 + rel_c) % PANO_W, 0)[0]
        fov = float(min(110, span / n_t + 25))
        view = py360convert.e2p(full, fov_deg=fov, u_deg=az_t, v_deg=pitch,
                                out_hw=(size, size), mode="bilinear").astype(np.uint8)
        f_, r_, up_ = (a.astype(np.float64) for a in dso.view_axes(az_t, pitch))
        tiles.append({"view": view, "t": math.tan(math.radians(fov / 2)), "f": f_, "r": r_,
                      "u": up_, "az": az_t})

    def to_azel(T, x, y):
        xn = ((x + 0.5) / size * 2 - 1) * T["t"]
        yn = (1 - (y + 0.5) / size * 2) * T["t"]
        d = T["f"] + xn * T["r"] + yn * T["u"]
        d /= np.linalg.norm(d)
        return math.degrees(math.atan2(d[0], d[2])), math.degrees(math.asin(d[1]))

    trunks, why = [], []
    for ti, T in enumerate(tiles):
        for d in det.boxes(T["view"], ["tree trunk"], {"tree trunk": args.trunk_conf}):
            x1, y1, x2, y2 = d["box"]
            if (y2 - y1) < 1.3 * (x2 - x1) or (y2 - y1) < 0.04 * size:
                why.append("shape")
                continue
            az_b, el_b = to_azel(T, (x1 + x2) / 2, y2)
            if el_b > foot_el + args.trunk_reach_deg:
                why.append("reach")
                continue
            tr = ((az_b + 180) / 360 * PANO_W - u + PANO_W // 2) % PANO_W
            if not (lo <= tr <= hi):
                why.append("outside")
                continue
            if any(abs((az_b - la + 180) % 360 - 180) < 1.5 for la in lamp_az):
                why.append("lamp")
                continue
            az_l, _ = to_azel(T, x1, y2)
            az_r, _ = to_azel(T, x2, y2)
            trunks.append({"rel": tr, "score": d["score"], "box": (x1, y1, x2, y2),
                           "w": abs(az_r - az_l), "tile": ti})
    if trunks:
        # hanging roots: much thinner than a trunk right next to them (a far trunk is
        # naturally thinner in the picture, so only neighbours within 8 deg count)
        near_px = 8 / 360 * PANO_W
        keep_t = []
        for t_ in trunks:
            w_loc = max(o["w"] for o in trunks if abs(o["rel"] - t_["rel"]) < near_px)
            if t_["w"] >= 0.4 * w_loc:
                keep_t.append(t_)
            else:
                why.append("thin")
        trunks = keep_t
    trunks.sort(key=lambda t_: t_["rel"])
    sep_px = args.trunk_sep_deg / 360 * PANO_W
    merged = []
    for t_ in trunks:
        if merged and t_["rel"] - merged[-1]["rel"] < sep_px:
            if t_["score"] > merged[-1]["score"]:
                merged[-1] = t_
        else:
            merged.append(t_)
    if dbg_dir is not None:
        print(f"   CANOPY az{ang(u, 0)[0]:.0f} w{width_deg:.0f} tiles{n_t} kept{len(merged)} "
              f"why{why}")
        for ti, T in enumerate(tiles):
            vis = T["view"].copy()
            for t_ in merged:
                if t_["tile"] == ti:
                    x1, y1, x2, y2 = t_["box"]
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3)
            cv2.imwrite(str(dbg_dir / f"canopy_az{int(T['az'])}.jpg"),
                        cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    if len(merged) < 2:
        return [c]

    # SAM outline of each tree, in the close-up its trunk was found in
    n = len(merged)
    centres = np.array([t_["rel"] for t_ in merged])
    sam_masks = [None] * n
    for ti, T in enumerate(tiles):
        ks = [k for k in range(n) if merged[k]["tile"] == ti]
        if not ks:
            continue
        boxes, pts, labs = [], [], []
        for k in ks:
            x1, y1, x2, y2 = merged[k]["box"]
            cx = (x1 + x2) / 2
            # this tree's share of the crown: halfway to the neighbouring trunks, widened
            def tile_x(k2):
                b = merged[k2]["box"]
                return (b[0] + b[2]) / 2 if merged[k2]["tile"] == ti else None
            lx = tile_x(k - 1) if k > 0 else None
            rx = tile_x(k + 1) if k < n - 1 else None
            half_l = (cx - lx) * 0.75 if lx is not None else size * 0.35
            half_r = (rx - cx) * 0.75 if rx is not None else size * 0.35
            boxes.append((max(0, cx - half_l), 0, min(size - 1, cx + half_r), y2))
            p_, l_ = [(cx, (y1 + y2) / 2), (cx, y1 + 0.1 * (y2 - y1))], [1, 1]
            for k2 in (k - 1, k + 1):
                if 0 <= k2 < n and merged[k2]["tile"] == ti:
                    b = merged[k2]["box"]
                    p_.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
                    l_.append(0)
            while len(p_) < 4:                         # SAM needs equal point counts
                p_.append(p_[0])
                l_.append(1)
            pts.append(p_)
            labs.append(l_)
        try:
            ms = sam_prompted(det, T["view"], boxes, pts, labs)
        except Exception as e:                         # fall back to boxes only
            print("   SAM prompt failed:", e)
            ms = det.masks(T["view"], boxes)
        for k, m in zip(ks, ms):
            sam_masks[k] = m

    # project every crown pixel into each tree's close-up and read its SAM outline
    az = (xs + 0.5) / PANO_W * 2 * np.pi - np.pi
    el = np.pi / 2 - (ys + 0.5) / PANO_H * np.pi
    D = np.stack([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], 1)
    inside = np.zeros((len(own), n), bool)
    for k in range(n):
        T = tiles[merged[k]["tile"]]
        m = sam_masks[k]
        if m is None:
            continue
        zc = D @ T["f"]
        with np.errstate(divide="ignore", invalid="ignore"):
            col = ((D @ T["r"]) / zc / T["t"] * 0.5 + 0.5) * size
            row = (0.5 - (D @ T["u"]) / zc / T["t"] * 0.5) * size
        ok = (zc > 0.05) & (col >= 0) & (col < size) & (row >= 0) & (row < size)
        cc = np.clip(col, 0, size - 1).astype(int)
        rr = np.clip(row, 0, size - 1).astype(int)
        inside[:, k] = ok & m[rr, cc]
    sig = []
    for k, tc in enumerate(centres):
        sel = inside[:, k] & (inside.sum(1) == 1)
        if sel.sum() < 30:
            sel = np.abs(rel - tc) < max(15, 0.06 * width_px)
        sig.append(leaf[own[sel]].mean(0) if sel.sum() > 30 else leaf[own].mean(0))
    sig = np.stack(sig)
    side = np.abs(rel[:, None] - centres[None, :]) / max(width_px, 1)
    leafd = np.linalg.norm(leaf[own][:, None, :] - sig[None, :, :], axis=2)
    leafd = leafd / (np.median(leafd) + 1e-6)
    cost = side * 2.0 + leafd * 0.4 + (~inside) * 3.0
    lab = cost.argmin(1)
    parts = []
    for k in range(n):
        idx = own[lab == k]
        if len(idx) < TREE_MIN_PX * 3:
            continue
        pr = rel[lab == k]
        rr = (np.divmod(c["raw"], PANO_W)[1] - u + PANO_W // 2) % PANO_W
        raw = c["raw"][(rr >= pr.min()) & (rr <= pr.max())]
        parts.append({**c, "own": idx, "idx": idx, "raw": raw if len(raw) > 50 else idx,
                      "canopy_split": True})
    return parts if len(parts) >= 2 else [c]


def clean_islands(trees, min_frac=0.03, min_px=1500):
    """Speckle at tree borders: small detached islands of one tree inside or next to another
    are handed to the tree that surrounds them, so each tree is one solid area."""
    if len(trees) < 2 or len(trees) > 250:
        return trees
    lab = np.zeros(PANO_H * PANO_W, np.int32)
    for i, c in enumerate(trees, 1):
        lab[c["own"]] = i
    img = lab.reshape(PANO_H, PANO_W)
    holes = np.zeros_like(img, bool)
    for i, c in enumerate(trees, 1):
        ys, xs = np.divmod(c["own"], PANO_W)
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        if x1 - x0 > PANO_W // 2:                       # crosses the 360 seam: leave it
            continue
        sub = (img[y0:y1, x0:x1] == i).astype(np.uint8)
        n_cc, cc, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        if n_cc <= 2:
            continue
        keep_area = max(min_px, min_frac * len(c["own"]))
        big = st[1:, 4].argmax() + 1
        for j in range(1, n_cc):
            if j != big and st[j, 4] < keep_area:
                holes[y0:y1, x0:x1] |= cc == j
    if not holes.any():
        return trees
    from scipy import ndimage
    src = (img > 0) & ~holes
    _, (iy, ix) = ndimage.distance_transform_edt(~src, return_indices=True)
    img = img.copy()
    img[holes] = img[iy[holes], ix[holes]]
    flat = img.ravel()
    out = []
    for i, c in enumerate(trees, 1):
        own = np.flatnonzero(flat == i)
        if len(own) >= TREE_MIN_PX:
            c["own"] = own
            out.append(c)
    return out


def tree_record(c, cam_h, max_dist, horizon_deg, near_h_deg):
    ys, xs = np.divmod(c["own"], PANO_W)
    u = circ_mean_u(xs)
    # foot = lowest point of the SAM outline (it includes the trunk, SegFormer often doesn't)
    rys, rxs = np.divmod(c["raw"], PANO_W)
    near_u = np.abs((rxs - u + PANO_W // 2) % PANO_W - PANO_W // 2) < max(
        (np.percentile((xs - u + PANO_W // 2) % PANO_W, 95) -
         np.percentile((xs - u + PANO_W // 2) % PANO_W, 5)) / 2, 20)
    rys, rxs = (rys[near_u], rxs[near_u]) if near_u.sum() > 50 else (ys, xs)
    foot_v = int(max(np.percentile(rys, 99.7), np.percentile(ys, 99.5)))
    top_v = int(np.percentile(ys, 0.5))
    foot_cols = rxs[rys >= foot_v - 3]
    foot_u = circ_mean_u(foot_cols) if len(foot_cols) else u
    az, _ = ang(u, 0)
    _, foot_el = ang(foot_u, foot_v)
    _, top_el = ang(u, top_v)
    depr = -foot_el
    dist = cam_h / math.tan(math.radians(depr)) if depr > 0.2 else float("inf")
    rel = (xs - u + PANO_W // 2) % PANO_W
    width_deg = (np.percentile(rel, 99) - np.percentile(rel, 1)) / PANO_W * 360
    counted = depr >= horizon_deg and dist <= max_dist
    height_m = dist * (math.tan(math.radians(top_el)) + math.tan(math.radians(depr))) \
        if math.isfinite(dist) and dist < 60 else None
    return {"az": round(az, 1), "foot_az": round(ang(foot_u, 0)[0], 1),
            "foot_el": round(foot_el, 1), "top_el": round(top_el, 1),
            "height_deg": round(top_el - foot_el, 1), "width_deg": round(float(width_deg), 1),
            "dist_m": round(dist, 1) if math.isfinite(dist) else "",
            "counted": counted, "type": "palm" if c["palm"] else "tree",
            "height_m": round(height_m, 1) if height_m else "",
            "seg_only": c.get("seg_only", False),
            "score": round(c["score"], 2), "n_views": len(c["views"]),
            "foot_uv": (foot_u, foot_v), "label_uv": (u, int(np.median(ys)))}


# ---------------------------------------------------------------------------------------
def build_stuff_lut(seg):
    id2label = {int(k): v for k, v in seg.model.config.id2label.items()}
    lut = np.full(max(id2label) + 1, len(STUFF), np.int16)          # = other
    for i, n in id2label.items():
        toks = [t.strip().lower() for t in n.split(",")]
        for ci, (_, _, names) in enumerate(STUFF):
            if toks[0] in names or any(t in names for t in toks):
                lut[i] = ci
                break
    return lut


def put(bgr, text, x, y, col, scale=0.9, th=2):
    cv2.putText(bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def contour(bgr, idx, col, th=2, dashed=False):
    m = np.zeros(PANO_H * PANO_W, np.uint8)
    m[idx] = 255
    cs, _ = cv2.findContours(m.reshape(PANO_H, PANO_W), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not dashed:
        cv2.drawContours(bgr, cs, -1, col, th, cv2.LINE_AA)
        return
    for cnt in cs:
        pts = cnt[:, 0]
        for s in range(0, len(pts) - 1, 14):
            seg = pts[s:s + 8]
            cv2.polylines(bgr, [seg], False, col, th, cv2.LINE_AA)


def legend(img_bgr, rows, title):
    h = img_bgr.shape[0]
    panel = np.full((h, 420, 3), 30, np.uint8)
    put(panel, title, 15, 40, (255, 255, 255), 0.9, 2)
    y = 85
    for name, rgb, pct in rows:
        cv2.rectangle(panel, (15, y - 22), (45, y + 4), rgb[::-1], -1)
        put(panel, f"{name}  {pct:.1f}%", 58, y, (255, 255, 255), 0.7, 2)
        y += 38
    return np.concatenate([img_bgr, panel], axis=1)


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------------------
_VIEW_W = None


def vote_stitch(grid, view_labels, n_cls):
    """Class map by voting: every view that sees a panorama pixel votes for its label, votes
    near the middle of a view count more than at its edges (less distortion, more context).
    One view's mistake then no longer cuts a hard square into the map. Pixels no view saw
    get -1."""
    global _VIEW_W
    if _VIEW_W is None:
        t = np.tan(np.radians(dso.FOV / 2))
        a = ((np.arange(VIEW_SIZE) + 0.5) / VIEW_SIZE * 2 - 1) * t
        X, Y = np.meshgrid(a, a)
        _VIEW_W = (1.0 / (1.0 + X ** 2 + Y ** 2) ** 2).astype(np.float32).ravel()
    flat = [(pv.astype(np.int64) * PANO_W + pu).ravel() for pu, pv in grid.view_uv]
    best = np.zeros(PANO_H * PANO_W, np.float32)
    out = np.full(PANO_H * PANO_W, -1, np.int16)
    for c in range(n_cls):
        acc = np.zeros(PANO_H * PANO_W, np.float32)
        hit = False
        for idx, lab in zip(flat, view_labels):
            m = lab.ravel() == c
            if m.any():
                acc += np.bincount(idx[m], weights=_VIEW_W[m], minlength=PANO_H * PANO_W
                                   ).astype(np.float32)
                hit = True
        if hit:
            better = acc > best
            best[better] = acc[better]
            out[better] = c
    return out.reshape(PANO_H, PANO_W)


def clean_ground(cls_map, pano, args):
    """Road vs footpath, made consistent:
      1. the camera stands on the carriageway: paved ground right around it (below
         --near-ground-deg) is road, whatever a single view said;
      2. an asphalt colour model is learnt from that road; footpath pixels that look exactly
         like the asphalt and touch the road become road; road pixels next to a footpath that
         clearly do NOT look like asphalt (tiles / pavers / kerb) become footpath. Road
         markings (bright, colourless) are left alone;
      3. footpath specks (< 400 px) inside the road become road, and footpath patches that
         touch no road at all are kept as footpath only if they are at least moderately big."""
    names = [s_[0] for s_ in STUFF]
    ROAD, FOOT = names.index("road"), names.index("footpath")
    el = 90 - (np.arange(PANO_H) + 0.5) / PANO_H * 180
    rows_near = el < args.near_ground_deg
    paved = (cls_map == ROAD) | (cls_map == FOOT)
    cls_map[rows_near[:, None] & paved] = ROAD

    lab = cv2.cvtColor(pano, cv2.COLOR_RGB2LAB).astype(np.float32)
    band = (el < -12) & (el > args.near_ground_deg - 15)
    seed = (cls_map == ROAD) & band[:, None]
    if seed.sum() > 5000:
        px = lab[seed]
        med = np.median(px, 0)
        mad = np.median(np.abs(px - med), 0) + 1.5
        z = np.abs(lab - med) / mad                      # robust distance per channel
        dist = np.sqrt((z[..., 0] / 2) ** 2 + z[..., 1] ** 2 + z[..., 2] ** 2)
        hsv = cv2.cvtColor(pano, cv2.COLOR_RGB2HSV)
        marking = (hsv[..., 1] < 40) & (hsv[..., 2] > 170)
        below = (el < -1)[:, None]
        road_d = cv2.dilate((cls_map == ROAD).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        foot_d = cv2.dilate((cls_map == FOOT).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        to_road = (cls_map == FOOT) & (dist < 2.5) & road_d & below
        to_foot = (cls_map == ROAD) & (dist > 6.0) & foot_d & ~marking & below & \
            ~rows_near[:, None]
        cls_map[to_road] = ROAD
        cls_map[to_foot] = FOOT
    # specks
    fm = (cls_map == FOOT).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(fm, connectivity=8)
    road_d = cv2.dilate((cls_map == ROAD).astype(np.uint8), np.ones((5, 5), np.uint8))
    for j in range(1, n):
        if st[j, 4] < 400:
            comp = cc == j
            ring = cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if road_d[ring & ~comp].mean() > 0.8:
                cls_map[comp] = ROAD
    return cls_map


def road_edge_distance(cls_map, u, v, cam_h, max_px):
    """Distance (m) to the road / footpath edge straight below image point (u, v): the first
    road or footpath pixel going down. A roadside tree stands at that edge, so this is a
    steady stand-in for its distance even when the trunk base is hidden."""
    names = [s_[0] for s_ in STUFF]
    paved = (names.index("road"), names.index("footpath"))
    for du in (0, -6, 6, -12, 12):
        col = cls_map[v:min(v + max_px, PANO_H), (u + du) % PANO_W]
        hit = np.flatnonzero(np.isin(col, paved))
        if len(hit):
            el = 90 - (v + hit[0] + 0.5) / PANO_H * 180
            if el < -0.2:
                return cam_h / math.tan(math.radians(-el))
    return None


# ---------------------------------------------------------------------------------------
def roadside_check(cls_map, u, v, gap_px, tol, skip=0):
    """Is the foot (u, v) at the road side? Rays go down from the foot (-60..60 deg) until
    road / footpath. Returns (reached, built_share on the clearest ray, steps to road).
    Buildings count fully as a barrier, walls / fences half (low kerb / planter walls are
    common at the road edge); people / vehicles are see-through."""
    names = [s_[0] for s_ in STUFF]
    road = {names.index("road"), names.index("footpath")}
    built = names.index("building")
    half = {names.index("wall"), names.index("fence / railing")}
    best = (False, 1.0, None)
    for a in range(-60, 61, 10):
        dx, dy = math.sin(math.radians(a)), math.cos(math.radians(a))
        b = 0.0
        for t in range(1, gap_px):
            x = int(u + dx * t) % PANO_W
            y = int(v + dy * t)
            if y >= PANO_H:
                break
            c = cls_map[y, x]
            if c in road:
                share = b / max(t - skip, 1)
                if share < best[1] or not best[0]:
                    best = (True, share, t)
                break
            if t <= skip:          # right under the foot: background behind the trunk
                continue
            if c == built:
                b += 1
            elif c in half:
                b += 0.5
    return best[0] and best[1] <= tol, best[1], best[2]


# ---------------------------------------------------------------------------------------
def process(path, out_root, seg, det, grid, lut, args):
    prefix = path.stem
    out = Path(out_root) / prefix
    (out / "views").mkdir(parents=True, exist_ok=True)
    print(f"\n=== {path.name}")
    full = np.array(Image.open(path).convert("RGB"))
    pano = cv2.resize(full, (PANO_W, PANO_H), interpolation=cv2.INTER_AREA)

    view_labels, tree_views, tree_insts, obj_insts = [], [], [], []
    for k, (yaw, pitch, view) in enumerate(split_panorama(full)):
        lm = seg.predict(view)
        view_labels.append(lut[lm])
        seg_tree = np.isin(lm, seg.tree_ids)
        tree_views.append(seg_tree)
        seg_tree_d = cv2.dilate(seg_tree.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ground_view = pitch == GROUND_PITCH
        sky_view = pitch == ZENITH_PITCH

        # --- trees, one by one (not in the downward views: only ground there)
        td = [] if ground_view or sky_view else det.boxes(view, list(TREE_PROMPTS), TREE_PROMPTS)
        td = [d for d in td if d["box"][1] < 0.9 * VIEW_SIZE]
        td = drop_group_boxes(nms(td, 0.6))
        masks = det.masks(view, [d["box"] for d in td])
        vis = view.copy()
        for d, m in zip(td, masks):
            raw = m
            m = m & seg_tree_d
            if m.sum() < 150:
                continue
            ys, xs = np.nonzero(m)
            cut = xs.min() < BORDER_PX or xs.max() > VIEW_SIZE - BORDER_PX or \
                ys.min() < BORDER_PX or ys.max() > VIEW_SIZE - BORDER_PX
            tree_insts.append({"idx": fill_idx(to_pano_idx(grid, k, m)), "score": d["score"],
                               "raw": to_pano_idx(grid, k, raw),
                               "cut": bool(cut), "view": f"y{yaw}_p{pitch}",
                               "palm": d["prompt"] == "palm tree" or
                               np.isin(lm[m], seg.palm_ids).mean() > 0.3})
            col = tree_color(len(tree_insts))
            vis[m] = (0.5 * vis[m] + 0.5 * np.array(col)).astype(np.uint8)
            x1, y1, x2, y2 = d["box"].astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)

        # --- other objects
        oprompts = [] if sky_view else ["traffic cone"] if ground_view else list(OBJ_PROMPTS)
        od = det.boxes(view, oprompts, {p: OBJ_PROMPTS[p][1] for p in oprompts}) if oprompts else []
        for d in od:
            d["cls"] = OBJ_PROMPTS[d["prompt"]][0]
        od = [d for d in od if d["box"][1] < 0.97 * VIEW_SIZE]
        kept = []
        for cls in {d["cls"] for d in od}:
            kept += nms([d for d in od if d["cls"] == cls], 0.5)
        omasks = det.masks(view, [d["box"] for d in kept])
        for d, m in zip(kept, omasks):
            x1, y1, x2, y2 = d["box"]
            if d["cls"] == "pole" and (y2 - y1) < 2.5 * (x2 - x1):
                continue
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            u, v = dso.view_point_to_pano(grid, k, cx, cy)
            fu, fv = dso.view_point_to_pano(grid, k, cx, int(y2))
            if m.sum() < 30:
                m = np.zeros_like(m)
                m[int(y1):int(y2), int(x1):int(x2)] = True
            obj_insts.append({"cls": d["cls"], "score": d["score"], "u": u, "v": v,
                              "foot_v": fv, "view": f"y{yaw}_p{pitch}",
                              "idx": to_pano_idx(grid, k, m)})
            col = OBJ_COLORS[d["cls"]]
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)
            put(vis, f'{d["cls"]} {d["score"]:.2f}', int(x1), max(int(y1) - 6, 20), col, 0.7, 2)
        cv2.imwrite(str(out / "views" / f"{prefix}_y{yaw}_p{pitch}.jpg"),
                    cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print(f"  view {k + 1:2d}/{len(VIEWS)} y{yaw} p{pitch}: {len(td)} tree boxes, "
              f"{len(kept)} objects")

    # ---------------- full class map
    cls_map = vote_stitch(grid, view_labels, len(STUFF) + 2)
    # pixels no view hit (sparse near the poles): take the nearest labelled pixel, then a
    # small majority filter removes the speckle left by view->pano scattering
    from scipy import ndimage
    hole = cls_map < 0
    if hole.any():
        _, (iy, ix) = ndimage.distance_transform_edt(hole, return_indices=True)
        cls_map = cls_map[iy, ix]
    cls_map = cv2.medianBlur(cls_map.astype(np.uint8), 5).astype(np.int16)
    # below the lowest view (camera nadir) nothing was seen: carry each column's lowest
    # classified pixel (normally road) down to the bottom
    for x in np.flatnonzero((cls_map < 0).any(0)):
        col = cls_map[:, x]
        seen = np.flatnonzero(col >= 0)
        if len(seen):
            col[seen[-1]:][col[seen[-1]:] < 0] = col[seen[-1]]
            col[:seen[0]] = col[seen[0]]          # zenith: same as the top-most view (sky)
    cls_map[cls_map < 0] = len(STUFF)
    tree_pano = dso.smooth_view_seams(stitch_map(grid, tree_views, blend=True), grid.seam_band)
    # canopy straight overhead can't be told apart tree by tree: it stays "tree" in the class
    # map, but is not given to any numbered tree
    el_rows = 90 - (np.arange(PANO_H) + 0.5) / PANO_H * 180
    tree_pano[el_rows > args.max_tree_el, :] = False
    overhead = np.zeros(PANO_H * PANO_W, bool)
    hsv = cv2.cvtColor(pano, cv2.COLOR_RGB2HSV)
    sky_i = 0
    cloud_i = [s[0] for s in STUFF].index("cloud")
    cloud = (cls_map == sky_i) & (hsv[..., 1] < args.cloud_sat * 255) & (hsv[..., 2] > 150)
    cls_map[cloud] = cloud_i
    cls_map = clean_ground(cls_map, pano, args)

    # objects: de-duplicate across views
    objs = []
    for d in sorted(obj_insts, key=lambda d: -d["score"]):
        az, el = ang(d["u"], d["v"])
        same_el = OBJ_DEDUP_DEG if d["cls"] != "street_light" else 90   # head + pole = 1 lamp
        dup = next((o for o in objs if o["cls"] == d["cls"] and
                    abs((o["az"] - az + 180) % 360 - 180) < OBJ_DEDUP_DEG and
                    abs(o["el"] - el) < same_el), None)
        if dup:
            dup["views"].append(d["view"])
            if d["cls"] == "street_light":
                dup["idx"] = np.union1d(dup["idx"], d["idx"])
                dup["foot_v"] = max(dup["foot_v"], d["foot_v"])
            continue
        objs.append({**d, "az": az, "el": el, "views": [d["view"]]})

    # second pass: the same object from two views often has shifted centres (box cut at a
    # view edge) -> merge when outlines overlap or feet stand at the same spot
    merged = []
    for o in sorted(objs, key=lambda o: -len(o["idx"])):
        f_az, f_el = ang(o["u"], o["foot_v"])
        tgt = None
        for m in merged:
            if m["cls"] != o["cls"]:
                continue
            inter = len(np.intersect1d(o["idx"], m["idx"], assume_unique=True)) \
                if len(o["idx"]) and len(m["idx"]) else 0
            small = max(min(len(o["idx"]), len(m["idx"])), 1)
            m_az, m_el = ang(m["u"], m["foot_v"])
            near = abs((f_az - m_az + 180) % 360 - 180) < 2.5 and abs(f_el - m_el) < 2.5
            if inter / small > 0.2 or near:
                tgt = m
                break
        if tgt is None:
            merged.append(o)
        else:
            tgt["idx"] = np.union1d(tgt["idx"], o["idx"])
            tgt["views"] += o["views"]
            tgt["score"] = max(tgt["score"], o["score"])
            tgt["foot_v"] = max(tgt["foot_v"], o["foot_v"])
    objs = merged

    # a 'pole' that is mostly tree pixels is a trunk (palm) -> drop
    tflat = tree_pano.ravel()
    objs = [o for o in objs if not (o["cls"] == "pole" and len(o["idx"]) and
                                    tflat[o["idx"]].mean() > 0.3)]

    # paint cones on the class map
    names = [s[0] for s in STUFF] + ["other", "traffic cone"]
    colors = [s[1] for s in STUFF] + [OTHER_RGB, OBJ_STUFF["traffic cone"][1]]
    flat_map = cls_map.ravel()
    for o in objs:
        if o["cls"] == "traffic_cone":
            flat_map[o["idx"]] = len(STUFF) + 1
    cls_map = flat_map.reshape(PANO_H, PANO_W)

    # ---------------- trees
    clusters = merge_views(tree_insts)
    lab_img = cv2.cvtColor(pano, cv2.COLOR_RGB2LAB).astype(np.float32)
    g_ = lab_img[..., 0]
    tex_ = np.sqrt(np.maximum(cv2.blur(g_ * g_, (9, 9)) - cv2.blur(g_, (9, 9)) ** 2, 0))
    # leaf features: colour (a, b), brightness (weak, light / shade must not split a tree),
    # and leaf texture (fine / coarse foliage)
    leaf = np.stack([lab_img[..., 1] - 128, lab_img[..., 2] - 128, 0.25 * g_, 0.6 * tex_],
                    -1).reshape(-1, 4)
    trees = resolve_trees(clusters, tree_pano.ravel(), leaf)
    split = []
    for c in trees:
        split += split_by_leaves(c, leaf, args.leaf_sep)
    n_leaf_splits = len(split) - len(trees)
    by_trunk = []
    for c in split:
        by_trunk += split_by_trunks(c)
    print(f"  trunk-based splits: {len(by_trunk) - len(split)}")
    split = by_trunk
    grouped = []
    dbg = out / "canopy_debug" if os.environ.get("CANOPY_DEBUG") else None
    if dbg is not None:
        dbg.mkdir(exist_ok=True)
    for c in split:
        grouped += split_canopy_group(c, full, det, leaf, args, dbg,
                                      [o["az"] for o in objs if o["cls"] == "street_light"])
    print(f"  canopy-group splits: {len(grouped) - len(split)}")
    split = clean_islands(grouped)
    trees = split
    print(f"  leaf-based splits: {n_leaf_splits}")
    n_det = len(trees)
    # tree pixels no detector box explained (missed trees) -> their own trees
    used = np.zeros(PANO_H * PANO_W, bool)
    for c in trees:
        used[c["own"]] = True
    left = (tree_pano.ravel() & ~used & ~overhead).reshape(PANO_H, PANO_W).astype(np.uint8)
    left = cv2.morphologyEx(left, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(left, connectivity=8)
    for j in range(1, n_cc):
        x_, y_, w_, h_, a_ = st[j]
        if a_ < args.leftover_min_px or h_ < 40 or a_ < 0.25 * w_ * h_:
            continue
        comp = (cc == j)
        idx = np.flatnonzero(comp.ravel())
        # touching a detected tree a lot -> it is a piece of that tree, not a new one
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~comp
        ring_idx = np.flatnonzero(ring.ravel())
        owner = np.zeros(PANO_H * PANO_W, np.int32)
        for ti, c in enumerate(trees[:n_det], 1):
            owner[c["own"]] = ti
        hit = owner[ring_idx]
        hit = hit[hit > 0]
        if len(hit) > 0.2 * len(ring_idx):
            t_ = trees[np.bincount(hit).argmax() - 1]
            t_["own"] = np.union1d(t_["own"], idx)
            continue
        if h_ < 0.5 * w_:                       # flat strip = hedge / bushes, not a tree
            continue
        trees.append({"idx": idx, "raw": idx, "own": idx, "score": 0.0, "palm": False,
                      "views": [], "seg_only": True})
    recs = [tree_record(c, args.camera_height, args.max_dist_m, args.horizon_deg,
                        args.near_height_deg) for c in trees]
    gap_px = int(args.road_gap_deg * PANO_W / 360)
    names_all = [s_[0] for s_ in STUFF]
    tree_codes = [names_all.index("tree"), names_all.index("palm")]
    ground_codes = [names_all.index(n) for n in ("road", "footpath", "grass", "earth / soil")]
    occl_codes = [names_all.index(n) for n in ("vehicle", "person", "wall", "fence / railing",
                                               "bush / plant", "signboard")]
    gray = cv2.cvtColor(pano, cv2.COLOR_RGB2GRAY).astype(np.float32)
    texture = np.sqrt(np.maximum(cv2.blur(gray * gray, (9, 9)) - cv2.blur(gray, (9, 9)) ** 2, 0))
    flat_cls = cls_map.ravel()
    for r, c in zip(recs, trees):
        # is it really foliage? (SegFormer says tree, and it has leafy texture)
        r["purity"] = round(float(np.isin(flat_cls[c["own"]], tree_codes).mean()), 2)
        r["texture"] = round(float(texture.ravel()[c["own"]].mean()), 1)
        # hidden foot (car / wall / person right below) -> use the ground behind it
        fu, fv = r["foot_uv"]
        below = cls_map[min(fv + 4, PANO_H - 1), fu]
        r["foot_hidden"] = int(below in occl_codes)
        if r["foot_hidden"]:
            col = cls_map[fv:min(fv + gap_px, PANO_H), fu]
            hit = np.flatnonzero(np.isin(col, ground_codes))
            if len(hit):
                gv = fv + int(hit[0])
                _, g_el = ang(fu, gv)
                depr = -g_el
                if depr > 0.2:
                    dist = args.camera_height / math.tan(math.radians(depr))
                    r["dist_m"] = round(dist, 1)
                    r["height_m"] = round(dist * (math.tan(math.radians(r["top_el"])) +
                                                  math.tan(math.radians(depr))), 1)
        if r["height_m"] != "" and r["height_m"] > args.tree_max_m:
            r["height_m"] = ""                  # not believable -> unknown
    for r in recs:
        skip = max(10, int(0.08 * float(r["height_deg"] or 0) * PANO_W / 360))
        ok, share, _ = roadside_check(cls_map, *r["foot_uv"], gap_px + skip, args.barrier_tol,
                                      skip)
        r["roadside"], r["barrier"] = ok, round(share, 2)
        edge = road_edge_distance(cls_map, *r["foot_uv"], args.camera_height,
                                  int(args.road_gap_deg * 1.5 * PANO_W / 360))
        r["edge_dist_m"] = round(edge, 1) if edge else ""
        # a tree can't be taller than --tree-max-m: if it fills a lot of the picture it must
        # be close, whatever the (possibly hidden) road edge says
        top_t = math.tan(math.radians(max(r["top_el"], 1.0)))
        dep_t = math.tan(math.radians(max(-r["foot_el"], 0.0)))
        d_size = args.tree_max_m / (top_t + dep_t)
        r["size_dist_m"] = round(d_size, 1)
        if edge is not None:
            r["near"] = min(edge, d_size) <= args.max_dist_m
        elif r["dist_m"] != "":
            r["near"] = r["dist_m"] <= args.max_dist_m
        else:                                   # nothing measurable: size says it
            r["near"] = d_size <= args.max_dist_m
        small = r["height_m"] != "" and r["height_m"] < args.tree_min_m
        fake = r["purity"] < args.min_tree_purity or r["texture"] < args.min_tree_texture
        r["counted"] = r["near"] and ok and not small and not fake
        if r["near"] and ok and small:
            r["reason_override"] = "shrub"
        if fake:
            r["reason_override"] = "not_tree"
        r["reason"] = "" if r["counted"] else r.get("reason_override") or \
            ("far" if not r["near"] else "not_roadside")
    order = sorted(range(len(trees)), key=lambda i: recs[i]["az"])
    tree_rows, n_near, n_far, n_off = [], 0, 0, 0

    # main picture: road / footpath / sky / cloud tinted, then the trees on top
    tbgr = cv2.cvtColor(pano, cv2.COLOR_RGB2BGR)
    names_ = [s_[0] for s_ in STUFF]
    tint = tbgr.copy()
    base_leg = []
    for nm, col_, a_ in (("road", (120, 110, 255), 0.35), ("footpath", (255, 215, 0), 0.45),
                         ("sky", (60, 140, 255), 0.35), ("cloud", (255, 255, 255), 0.25)):
        m_ = cls_map == names_.index(nm)
        tint[m_] = (tint[m_] * (1 - a_) + np.array(col_[::-1]) * a_).astype(np.uint8)
        base_leg.append((nm, col_))
    tbgr = tint
    overlay = tbgr.copy()
    for i in order:
        r, c = recs[i], trees[i]
        if r["counted"]:
            n_near += 1
            tid = f"T{n_near:02d}"
            col = tree_color(n_near)[::-1]
            overlay.reshape(-1, 3)[c["own"]] = col
        elif r["reason"] == "far":
            n_far += 1
            tid = f"F{n_far:02d}"
        else:
            n_off += 1
            tid = f"X{n_off:02d}"
        r["id"] = tid
    tbgr = cv2.addWeighted(overlay, 0.55, tbgr, 0.45, 0)
    for i in order:
        r, c = recs[i], trees[i]
        if r["counted"]:
            col = tree_color(int(r["id"][1:]))[::-1]
            contour(tbgr, c["own"], col, 3)
            lu, lv = r["label_uv"]
            put(tbgr, r["id"], max(lu - 40, 0), lv, (255, 255, 255), 1.6, 3)
            if r["height_m"] != "":
                put(tbgr, f'~{r["height_m"]:.0f} m', max(lu - 35, 0), lv + 38,
                    (255, 255, 255), 0.9, 2)
            cv2.circle(tbgr, r["foot_uv"], 7, (255, 255, 255), -1)
        else:
            contour(tbgr, c["own"], (190, 190, 190), 2, dashed=True)
            lu, lv = r["label_uv"]
            if r["reason"] == "not_tree":
                continue
            txt = {"far": "far", "shrub": "shrub"}.get(r["reason"], "off-road")
            put(tbgr, f'{r["id"]} {txt}', max(lu - 30, 0), lv, (200, 200, 200), 0.6, 1)
        tree_rows.append({"image": path.name, "tree_id": r["id"], "type": r["type"],
                          "counted": int(r["counted"]), "reason": r["reason"],
                          "roadside": int(r["roadside"]), "barrier_share": r["barrier"],
                          "dist_m": r["dist_m"], "road_edge_dist_m": r["edge_dist_m"],
                          "max_dist_by_size_m": r["size_dist_m"],
                          "height_m": r["height_m"],
                          "seg_only": int(r["seg_only"]), "purity": r["purity"],
                          "texture": r["texture"], "foot_hidden": r["foot_hidden"],
                          "azimuth_deg": r["az"], "foot_az_deg": r["foot_az"],
                          "foot_el_deg": r["foot_el"], "top_el_deg": r["top_el"],
                          "height_deg": r["height_deg"], "width_deg": r["width_deg"],
                          "area_px": len(c["own"]), "det_score": r["score"],
                          "n_views": r["n_views"], "pano_x": r["foot_uv"][0],
                          "pano_y": r["foot_uv"][1]})
    tree_rows.sort(key=lambda t: ("TFX".index(t["tree_id"][0]), t["tree_id"]))

    # ---------------- objects table + drawing on the tree image
    obj_rows, counts, ign = [], {}, 0
    for o in sorted(objs, key=lambda o: (o["cls"], o["az"])):
        _, foot_el = ang(o["u"], o["foot_v"])
        depr = -foot_el
        dist = args.camera_height / math.tan(math.radians(depr)) if depr > 0.2 else None
        top_v = int(np.percentile(np.divmod(o["idx"], PANO_W)[0], 1)) if len(o["idx"]) else o["v"]
        _, top_el = ang(o["u"], top_v)
        height_m = dist * (math.tan(math.radians(top_el)) + math.tan(math.radians(depr))) \
            if dist else None
        if o["cls"] == "street_light":
            lamp_gap = int(args.lamp_gap_deg * PANO_W / 360)
            ok, share, _ = roadside_check(cls_map, o["u"], o["foot_v"], lamp_gap + 15,
                                          min(args.barrier_tol, 0.25), skip=15)
            under = cls_map[min(o["foot_v"] + 2, PANO_H - 1), o["u"]]
            if under in (names_all.index("building"), names_all.index("wall")):
                ok = False                      # standing inside a compound / on a building
        else:
            ok, share, _ = roadside_check(cls_map, o["u"], o["foot_v"], gap_px, args.barrier_tol)
        reason = ""
        if o["cls"] != "traffic_cone" and not ok:
            reason = "not_roadside"
        if o["cls"] == "traffic_cone":
            hsv_px = cv2.cvtColor(pano, cv2.COLOR_RGB2HSV).reshape(-1, 3)[o["idx"]] \
                if len(o["idx"]) else np.zeros((1, 3))
            orange = ((hsv_px[:, 0] < 20) | (hsv_px[:, 0] > 165)) & (hsv_px[:, 1] > 110)
            on_road = cls_map[min(o["foot_v"] + 3, PANO_H - 1), o["u"]] in ground_codes
            if orange.mean() < 0.25:
                reason = "not_orange"
            elif not on_road:
                reason = "not_on_road"
        if o["cls"] == "street_light" and (height_m is None or height_m < args.lamp_min_m):
            reason = reason or "short_lamp"
        if reason:
            ign += 1
            oid = f"I{ign:02d}"
        else:
            counts[o["cls"]] = counts.get(o["cls"], 0) + 1
            oid = f'{OBJ_LETTER[o["cls"]]}{counts[o["cls"]]:02d}'
        obj_rows.append({"image": path.name, "obj_id": oid, "class": o["cls"],
                         "counted": int(not reason), "reason": reason,
                         "height_m": round(height_m, 1) if height_m else "",
                         "conf": round(o["score"], 2), "azimuth_deg": round(o["az"], 1),
                         "elevation_deg": round(o["el"], 1), "foot_el_deg": round(foot_el, 1),
                         "dist_m": round(dist, 1) if dist else "",
                         "n_views": len(o["views"]), "seen_in": ";".join(o["views"]),
                         "pano_x": o["u"], "pano_y": o["v"]})
        if reason:
            continue
        if o["cls"] == "street_light":
            lamp_fill = tbgr.copy()
            lamp_fill.reshape(-1, 3)[o["idx"]] = LAMP_RGB[::-1]
            tbgr[:] = cv2.addWeighted(lamp_fill, 0.75, tbgr, 0.25, 0)
            contour(tbgr, o["idx"], (255, 255, 255), 2)
            put(tbgr, oid, o["u"] + 12, o["v"], LAMP_RGB[::-1], 1.1, 3)
            continue
        col = OBJ_COLORS[o["cls"]][::-1]
        contour(tbgr, o["idx"], col, 2)
        put(tbgr, oid, o["u"] + 8, o["v"], col, 0.7, 2)

    # ---------------- class map image + areas
    palette = np.array(colors, np.uint8)
    cmap = palette[cls_map]
    blend = (0.4 * pano + 0.6 * cmap).astype(np.uint8)
    # pixel area weighted by cos(elevation) -> share of the sphere
    w = np.cos(np.radians(90 - (np.arange(PANO_H) + 0.5) / PANO_H * 180))[:, None]
    tot = w.sum() * PANO_W
    area_rows, leg = [], []
    for ci, n in enumerate(names):
        a = float((w * (cls_map == ci)).sum() / tot * 100)
        if a > 0.005:
            area_rows.append({"image": path.name, "class": n, "sphere_pct": round(a, 3),
                              "pano_pct": round(float((cls_map == ci).mean() * 100), 3)})
            leg.append((n, colors[ci], a))
    leg.sort(key=lambda r: -r[2])
    cbgr = legend(cv2.cvtColor(blend, cv2.COLOR_RGB2BGR), leg, "classes (% of view sphere)")

    summary = [("roadside trees counted", n_near), ("trees far (not counted)", n_far),
               ("trees off the road / shrubs (not counted)", n_off)] + sorted(counts.items()) + \
        [("objects ignored (inside / short lamps)", ign)]
    # colour key for the main picture
    y0 = PANO_H - 40 - 34 * len(base_leg)
    for nm, col_ in base_leg:
        cv2.rectangle(tbgr, (20, y0 - 22), (50, y0 + 4), col_[::-1], -1)
        put(tbgr, nm, 60, y0, (255, 255, 255), 0.8, 2)
        y0 += 34
    box_h = 30 + 46 * len(summary)
    sub = tbgr[0:box_h, 0:780]
    sub[:] = (sub * 0.35).astype(np.uint8)
    y = 45
    for k_, v_ in summary:
        put(tbgr, f"{k_}: {v_}", 20, y, (255, 255, 255), 1.2, 3)
        y += 46

    cv2.imwrite(str(out / f"{prefix}_classes_pano.jpg"), cbgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(out / f"{prefix}_trees_objects_pano.jpg"), tbgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    np.save(out / f"{prefix}_class_map.npy", cls_map)
    (out / f"{prefix}_class_names.txt").write_text("\n".join(f"{i}\t{n}" for i, n in enumerate(names)))
    write_csv(out / f"{prefix}_trees.csv", tree_rows)
    write_csv(out / f"{prefix}_objects.csv", obj_rows)
    write_csv(out / f"{prefix}_class_areas.csv", area_rows)
    sm = [{"image": path.name, "item": k_, "count": v_} for k_, v_ in summary]
    write_csv(out / f"{prefix}_summary.csv", sm)
    print("  summary:", ", ".join(f"{k_}={v_}" for k_, v_ in summary))
    return tree_rows, obj_rows, area_rows, sm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", required=True, help="a panorama or a folder of them")
    ap.add_argument("--output", default=str(Path(__file__).resolve().parent / "results"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--camera-height", type=float, default=2.0,
                    help="camera height above the road in m (for tree distance), default 2.0")
    ap.add_argument("--max-dist-m", type=float, default=25.0,
                    help="trees farther than this are drawn as 'far' and not counted")
    ap.add_argument("--horizon-deg", type=float, default=2.0,
                    help="tree foot less than this below the horizon -> far (not counted)")
    ap.add_argument("--near-height-deg", type=float, default=25.0,
                    help="a tree this tall (angular, foot to top) is near and counted even if "
                         "its foot is hidden")
    ap.add_argument("--road-gap-deg", type=float, default=18.0,
                    help="a tree / lamp foot must reach road or footpath within this angle")
    ap.add_argument("--barrier-tol", type=float, default=0.3,
                    help="max share of building / wall between a foot and the road")
    ap.add_argument("--lamp-gap-deg", type=float, default=12.0,
                    help="a street lamp's foot must reach road / footpath within this angle")
    ap.add_argument("--lamp-min-m", type=float, default=6.0,
                    help="street lights shorter than this (m) are garden lamps -> ignored")
    ap.add_argument("--tree-min-m", type=float, default=3.0,
                    help="roadside plants shorter than this (m) are shrubs, not counted")
    ap.add_argument("--leftover-min-px", type=int, default=6000,
                    help="tree pixels no detector box covered, this big, become a tree")
    ap.add_argument("--tree-max-m", type=float, default=35.0,
                    help="estimated heights above this are not believable -> left blank")
    ap.add_argument("--min-tree-purity", type=float, default=0.5,
                    help="share of a tree's pixels SegFormer must call tree / palm")
    ap.add_argument("--min-tree-texture", type=float, default=0.0,
                    help="min leafy texture (local grey std) of a tree")
    ap.add_argument("--leaf-sep", type=float, default=7.0,
                    help="leaf colour difference (Lab a/b) needed to split one crown into two "
                         "trees; higher = fewer splits")
    ap.add_argument("--near-ground-deg", type=float, default=-50.0,
                    help="paved ground below this elevation (around the camera) is road")
    ap.add_argument("--max-tree-el", type=float, default=65.0,
                    help="tree pixels above this elevation (overhead canopy) are not given to "
                         "numbered trees")
    ap.add_argument("--group-min-deg", type=float, default=25.0,
                    help="crowns wider than this are checked for several trunks underneath")
    ap.add_argument("--tile-fov-deg", type=float, default=70.0,
                    help="close-up views over a wide canopy are at most this wide")
    ap.add_argument("--trunk-conf", type=float, default=0.2,
                    help="detector confidence for a 'tree trunk'")
    ap.add_argument("--trunk-reach-deg", type=float, default=8.0,
                    help="a trunk's bottom must be within this many degrees of the foot")
    ap.add_argument("--trunk-sep-deg", type=float, default=4.0,
                    help="trunks closer than this are one tree (forked stem)")
    ap.add_argument("--cloud-sat", type=float, default=0.22,
                    help="sky pixels with HSV saturation below this are 'cloud'")
    args = ap.parse_args()

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else \
            "mps" if torch.backends.mps.is_available() else "cpu"
    inp = Path(args.input)
    files = sorted(p for p in inp.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")) \
        if inp.is_dir() else [inp]
    print("device:", dev)
    seg = Segmenter("nvidia/segformer-b5-finetuned-ade-640-640", dev)
    det = Detector(dev)
    grid = PanoGrid()
    lut = build_stuff_lut(seg)
    all_t, all_o, all_a, all_s = [], [], [], []
    for f in files:
        t, o, a, s = process(f, args.output, seg, det, grid, lut, args)
        all_t += t; all_o += o; all_a += a; all_s += s
    write_csv(Path(args.output) / "trees.csv", all_t)
    write_csv(Path(args.output) / "objects.csv", all_o)
    write_csv(Path(args.output) / "class_areas.csv", all_a)
    write_csv(Path(args.output) / "summary.csv", all_s)


if __name__ == "__main__":
    main()
