"""Merge the per-photo results of scene_classifier/classify_scene.py into ONE GeoJSON file
that the IITR campus twin page can load.

Each photo becomes one Point feature placed on the campus map:
  * tree spots   (R02A_T3)    -> the tree with that tree-plan number in the twin (R02-a-T03)
  * road ends    (_Front/_Back) -> the start / end of that road section in the twin
  * lamp spots   (_P1 ...)    -> along the section, placed by the photo's time stamp between the
                                 moments the photographer left the start and reached the end
The camera has no GPS fix (EXIF GPS is 0,0) and no compass, so these are the best positions
the data allow; every feature says how it was placed and roughly how far off it may be.

Usage:
  python merge_results.py --results <results_all> --photos <photos> --twin <IITR_campus_twin.html>
                          --out <scene_classification.geojson> [--images <dir>]
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
NAME_RE = re.compile(r"^(R\d\d)([A-Z])_(Front|Back|T\d+|P\d+)$")
EARTH = 6371008.8


def load_twin_data(html_path):
    s = Path(html_path).read_text(encoding="utf-8")
    i = s.index("const DATA = ") + len("const DATA = ")
    data, _ = json.JSONDecoder().raw_decode(s, i)
    return data


def metres(a, b):
    """Distance in metres between two lon/lat points (equirectangular, fine at campus scale)."""
    k = math.cos(math.radians((a[1] + b[1]) / 2))
    return math.hypot((a[0] - b[0]) * k, a[1] - b[1]) * math.pi / 180 * EARTH


def along(line, d):
    """Point at distance d (m) along a polyline, clamped to its ends."""
    if d <= 0:
        return list(line[0])
    for p, q in zip(line, line[1:]):
        seg = metres(p, q)
        if d <= seg:
            t = d / seg if seg else 0
            return [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]
        d -= seg
    return list(line[-1])


def line_length(line):
    return sum(metres(p, q) for p, q in zip(line, line[1:]))


def taken(photo):
    ex = Image.open(photo).getexif().get_ifd(0x8769)
    t = ex.get(36867) or Image.open(photo).getexif().get(306)
    return datetime.strptime(t, "%Y:%m:%d %H:%M:%S") if t else None


def num(v, cast=float):
    if v is None or v == "":
        return None
    try:
        x = cast(v)
    except ValueError:
        return v
    return round(x, 2) if isinstance(x, float) else x


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--twin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", help="folder to write the classified 360 pictures into")
    ap.add_argument("--image-width", type=int, default=4096)
    ap.add_argument("--run-label", default="")
    args = ap.parse_args()

    res = Path(args.results)
    data = load_twin_data(args.twin)
    trees_by_id = {f["properties"]["tree_id"]: f for f in data["trees"]["features"]
                   if f["properties"].get("tree_id")}
    sections = {f["properties"]["section"]: f for f in data["routes"]["features"]}
    lamps = [f for f in data["places"]["features"] if f["properties"].get("kind") == "street_lamp"]

    summary = defaultdict(dict)
    for r in read_rows(res / "summary.csv"):
        summary[r["image"]][r["item"]] = int(r["count"])
    areas = defaultdict(dict)
    for r in read_rows(res / "class_areas.csv"):
        areas[r["image"]][r["class"]] = num(r["sphere_pct"])
    trees = defaultdict(list)
    for r in read_rows(res / "trees.csv"):
        trees[r["image"]].append(r)
    objs = defaultdict(list)
    for r in read_rows(res / "objects.csv"):
        objs[r["image"]].append(r)

    photos = {}
    for p in sorted(Path(args.photos).glob("*.jpg")):
        m = NAME_RE.match(p.stem)
        if m:
            photos[p.stem] = dict(path=p, route=m.group(1), section=f"{m.group(1)}-{m.group(2).lower()}",
                                  spot=m.group(3), taken=taken(p))

    # ---- where each photo was taken
    # corner shots: every Front/Back shot stands on a section end; the walk along a section
    # starts when the photographer leaves its start corner (the last shot taken there before
    # the lamp shots) and ends at its Back shot
    def node(sec, end):
        line = sections[sec]["geometry"]["coordinates"]
        return tuple(line[0] if end == "Front" else line[-1])

    corner_shots = defaultdict(list)
    for n, ph in photos.items():
        if ph["spot"] in ("Front", "Back") and ph["section"] in sections:
            corner_shots[node(ph["section"], ph["spot"])].append(ph["taken"])

    def walk_window(sec):
        """(leave start, reach end) times for the walk along this section, or None."""
        fr = photos.get(sec.replace("-", "").upper()[:3] + sec[-1].upper() + "_Front")
        bk = photos.get(sec.replace("-", "").upper()[:3] + sec[-1].upper() + "_Back")
        lamp_t = [ph["taken"] for ph in photos.values() if ph["section"] == sec and ph["spot"][0] == "P"]
        if not (fr and bk and lamp_t):
            return None
        t0 = max(t for t in corner_shots[node(sec, "Front")] if t <= min(lamp_t))
        t1 = bk["taken"]
        if not (t0 < min(lamp_t) and max(lamp_t) < t1):
            return None
        # only a continuous walk counts (the photographer may have gone round the block
        # between the start and end shots, as on R03-c)
        v = line_length(sections[sec]["geometry"]["coordinates"]) / (t1 - t0).total_seconds()
        return (t0, t1) if 0.2 <= v <= 1.5 else None

    # walking speed from the sections walked end to end
    speeds = []
    for sec in {ph["section"] for ph in photos.values()}:
        w = walk_window(sec)
        if w:
            speeds.append(line_length(sections[sec]["geometry"]["coordinates"]) /
                          (w[1] - w[0]).total_seconds())
    speed = sum(speeds) / len(speeds) if speeds else 0.45

    def locate(n, ph):
        sec = ph["section"]
        line = sections[sec]["geometry"]["coordinates"] if sec in sections else None
        spot = ph["spot"]
        if spot[0] == "T":
            tid = f"{sec}-T{int(spot[1:]):02d}"
            f = trees_by_id.get(tid)
            if f:
                return f["geometry"]["coordinates"], dict(
                    method=f"at tree {tid} of the twin's tree plan", uncertainty_m=5, tree_id=tid)
        if line is None:
            return None, dict(method="section not in the twin", uncertainty_m=None)
        L = line_length(line)
        if spot in ("Front", "Back"):
            return list(node(sec, spot)), dict(
                method=f"{'start' if spot == 'Front' else 'end'} of section {sec}", uncertainty_m=10)
        w = walk_window(sec)
        if w:
            frac = (ph["taken"] - w[0]).total_seconds() / (w[1] - w[0]).total_seconds()
            return along(line, frac * L), dict(
                method=f"along {sec} by photo time ({frac:.0%} of the way from its start)",
                uncertainty_m=15, along_m=round(frac * L, 1))
        # one end shot taken close in time: walk from it at the usual speed
        fr = photos.get(n.split("_")[0] + "_Front")
        bk = photos.get(n.split("_")[0] + "_Back")
        cands = []
        if bk and bk["taken"] >= ph["taken"]:
            cands.append((L - (bk["taken"] - ph["taken"]).total_seconds() * speed, bk, "end"))
        if fr and fr["taken"] <= ph["taken"]:
            cands.append(((ph["taken"] - fr["taken"]).total_seconds() * speed, fr, "start"))
        cands = [c for c in cands if 0 <= c[0] <= L]
        if cands:
            d, ref, which = min(cands, key=lambda c: abs((c[1]["taken"] - ph["taken"]).total_seconds()))
            return along(line, d), dict(
                method=f"along {sec}, {abs((ref['taken'] - ph['taken']).total_seconds()):.0f} s of walking "
                       f"from its {which} shot at {speed:.2f} m/s", uncertainty_m=20, along_m=round(d, 1))
        return along(line, L / 2), dict(method=f"middle of section {sec} (no time to place it)",
                                        uncertainty_m=round(L / 2))

    out_dir = Path(args.images) if args.images else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    feats = []
    for n, ph in sorted(photos.items()):
        img = n + ".jpg"
        if img not in summary:
            print("no results for", n)
            continue
        xy, loc = locate(n, ph)
        if xy is None:
            print("cannot place", n)
            continue
        s = summary[img]
        tr = trees[img]
        ob = objs[img]
        counted = [t for t in tr if t["counted"] == "1"]
        a = areas[img]
        green = sum(a.get(k, 0) or 0 for k in ("tree", "palm", "grass", "bush / plant"))
        near_twin_trees = sum(1 for f in data["trees"]["features"]
                              if metres(f["geometry"]["coordinates"], xy) <= 25)
        near_osm_lamps = sum(1 for f in lamps if metres(f["geometry"]["coordinates"], xy) <= 30)
        props = {
            "scene": n,
            "spot": {"T": "tree spot", "P": "lamp spot"}.get(ph["spot"][0],
                                                            "road start" if ph["spot"] == "Front" else "road end"),
            "section": ph["section"],
            "route": ph["route"],
            "taken": ph["taken"].strftime("%Y-%m-%d %H:%M") if ph["taken"] else None,
            "location": loc,
            "counts": {
                "roadside_trees": s.get("roadside trees counted", 0),
                "roadside_palms": sum(1 for t in counted if t["type"] == "palm"),
                "far_trees": s.get("trees far (not counted)", 0),
                "offroad_trees_or_shrubs": s.get("trees off the road / shrubs (not counted)", 0),
                "street_lamps": s.get("street_light", 0),
                "road_signs": s.get("road_sign", 0),
                "traffic_cones": s.get("traffic_cone", 0),
                "objects_ignored": s.get("objects ignored (inside / short lamps)", 0),
            },
            "class_pct": {k: v for k, v in a.items()},
            "greenery_pct": round(green, 1),
            "sky_pct": round((a.get("sky", 0) or 0) + (a.get("cloud", 0) or 0), 1),
            "twin_check": {"twin_trees_within_25m": near_twin_trees,
                           "osm_lamps_within_30m": near_osm_lamps},
            "trees": [{
                "id": t["tree_id"], "type": t["type"], "counted": t["counted"] == "1",
                "reason": t["reason"] or None, "dist_m": num(t["dist_m"]),
                "road_edge_dist_m": num(t["road_edge_dist_m"]), "height_m": num(t["height_m"]),
                "azimuth_deg": num(t["azimuth_deg"]), "width_deg": num(t["width_deg"]),
                "foot_hidden": t["foot_hidden"] == "1", "score": num(t["det_score"]),
                "pano_xy": [num(t["pano_x"], int), num(t["pano_y"], int)]} for t in tr],
            "objects": [{
                "id": o["obj_id"], "class": o["class"], "counted": o["counted"] == "1",
                "reason": o["reason"] or None, "height_m": num(o["height_m"]),
                "dist_m": num(o["dist_m"]), "conf": num(o["conf"]),
                "azimuth_deg": num(o["azimuth_deg"]), "elevation_deg": num(o["elevation_deg"]),
                "pano_xy": [num(o["pano_x"], int), num(o["pano_y"], int)]} for o in ob],
        }
        if out_dir:
            src = res / n / f"{n}_trees_objects_pano.jpg"
            if src.exists():
                im = Image.open(src).convert("RGB")
                w = min(args.image_width, im.width)
                im.resize((w, w // 2), Image.LANCZOS).save(out_dir / f"{n}_classified.jpg", quality=82)
                props["classified_pano"] = f"{out_dir.name}/{n}_classified.jpg"
        feats.append({"type": "Feature", "geometry": {"type": "Point",
                                                      "coordinates": [round(xy[0], 7), round(xy[1], 7)]},
                      "properties": props})

    fc = {"type": "FeatureCollection",
          "meta": {"what": "360 street-photo classification, one feature per photo spot",
                   "run": args.run_label, "walk_speed_m_s": round(speed, 2),
                   "photos": len(feats),
                   "notes": ["Counts are per photo. Neighbouring photos overlap, so they cannot be "
                             "summed into road totals.",
                             "class_pct is the share of the whole sphere around the camera.",
                             "No GPS or compass in the photos: positions come from the file names "
                             "and time stamps; see each feature's location.method."]},
          "features": feats}
    Path(args.out).write_text(json.dumps(fc, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {len(feats)} photo spots to {args.out}  (walk speed {speed:.2f} m/s)")


if __name__ == "__main__":
    main()
