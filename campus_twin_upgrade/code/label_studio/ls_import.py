"""Read corrected Label Studio annotations back into the merged results file.

Input: a Label Studio JSON export (Export > JSON) of the project made from ls_export.py, and
the merged scene_classification.geojson. For every photo that has a submitted annotation, the
reviewed numbers are recomputed from the corrected regions and written next to the model's:
  properties.review = {"source": "label_studio", "annotated_by", "updated_at",
                       "counts": {...}, "class_pct": {...}, "greenery_pct", "sky_pct"}
The model's own counts / class_pct stay as they are, so both can be compared.
Photos without a submitted annotation are left untouched.
Usage: python ls_import.py --export export.json --geojson scene_classification.geojson
                           --out scene_classification_reviewed.geojson
"""
import argparse, json
import numpy as np
from label_studio_converter import brush

KIND_KEYS = {"Tree (roadside, counted)": "roadside_trees", "Tree (far, not counted)": "far_trees",
             "Tree (off road / shrub)": "offroad_trees_or_shrubs", "Street light": "street_lamps",
             "Road sign": "road_signs", "Traffic cone": "traffic_cones", "Pole": "poles",
             "Car": "cars", "Motorcycle": "motorcycles", "Bicycle": "bicycles", "Person": "people"}
GREEN = ("tree", "palm", "grass", "bush / plant")
SKY = ("sky", "cloud")


def latest_annotation(task):
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    return max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")


def reviewed_numbers(result):
    counts = {v: 0 for v in KIND_KEYS.values()}
    lab, names, w, h = None, [], None, None
    for r in result:
        if r.get("type") != "brushlabels" or not r.get("value", {}).get("brushlabels"):
            continue
        label = r["value"]["brushlabels"][0]
        if r["from_name"] == "instances":
            if label in KIND_KEYS:
                counts[KIND_KEYS[label]] += 1
            continue
        if r["from_name"] != "classes":
            continue
        w, h = r["original_width"], r["original_height"]
        m = brush.decode_rle(r["value"]["rle"]).reshape(h, w, 4)[:, :, 3] > 0
        if lab is None:
            lab = np.full((h, w), -1, np.int16)
        if label not in names:
            names.append(label)
        lab[m] = names.index(label)              # later regions win where they overlap
    pct = {}
    if lab is not None:
        wt = np.cos(np.radians(90 - (np.arange(h) + 0.5) / h * 180))[:, None]
        tot = wt.sum() * w
        for i, n in enumerate(names):
            a = float((wt * (lab == i)).sum() / tot * 100)
            if a >= 0.005:
                pct[n] = round(a, 2)
        un = float((wt * (lab < 0)).sum() / tot * 100)
        if un >= 0.005:
            pct["unlabelled"] = round(un, 2)
    return counts, pct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--geojson", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = json.load(open(a.export))
    gj = json.load(open(a.geojson))
    by_scene = {f["properties"]["scene"]: f for f in gj["features"]}
    done = 0
    for t in tasks:
        photo = t["data"].get("photo")
        ann = latest_annotation(t)
        if not ann or photo not in by_scene:
            continue
        counts, pct = reviewed_numbers(ann["result"])
        who = ann.get("completed_by")
        if isinstance(who, dict):
            who = who.get("email") or who.get("id")
        by_scene[photo]["properties"]["review"] = {
            "source": "label_studio", "task_id": t.get("id"), "annotated_by": who,
            "updated_at": ann.get("updated_at") or ann.get("created_at"),
            "counts": counts, "class_pct": pct,
            "greenery_pct": round(sum(pct.get(k, 0) for k in GREEN), 1),
            "sky_pct": round(sum(pct.get(k, 0) for k in SKY), 1)}
        done += 1
    gj.setdefault("meta", {})["review"] = f"{done} photos reviewed in Label Studio"
    json.dump(gj, open(a.out, "w"))
    print(f"{done} reviewed photos written to {a.out}")


if __name__ == "__main__":
    main()
