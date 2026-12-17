"""Export classifier results as Label Studio pre-annotations (predictions).

For each photo folder written by classify_scene(_v2).py it adds:
  * one brush region per scene class (sky, cloud, tree, road, footpath ...), from <stem>_class_map.npy
  * one brush region per tree / object outline (T01, F02, L01 ...), from instances.npz (v2 only),
    labelled with its kind and carrying its id in the region's meta text
Writes, into --out:
  images/<stem>.jpg   the panorama at the class-map size (4096 x 2048), so masks line up
  tasks.json          Label Studio tasks with predictions
  config.xml          the matching labelling interface
Usage: python ls_export.py --runs RUN_DIR [RUN_DIR ...] --photos PHOTO_DIR --out OUT
       [--image-prefix "/data/local-files/?d=label_studio/images/"] [--model-version NAME]
"""
import argparse, csv, json, uuid
from pathlib import Path
import cv2, numpy as np
from label_studio_converter import brush

PANO_W, PANO_H = 4096, 2048
CLASS_COLOURS = {"sky": "#3C8CFF", "cloud": "#E6E6E6", "tree": "#1E8C1E", "palm": "#78C83C",
                 "grass": "#A0DC64", "bush / plant": "#3CA078", "earth / soil": "#A07850",
                 "road": "#FF6E78", "footpath": "#FFD700", "building": "#B4783C", "wall": "#C8A078",
                 "fence / railing": "#8C5A3C", "vehicle": "#781EFF", "person": "#FF0000",
                 "pole": "#B4B4B4", "street light": "#FFFF00", "signboard": "#FF8C00",
                 "water": "#00BFFF", "other": "#646464", "traffic cone": "#FF4500"}
KINDS = {"T": "Tree (roadside, counted)", "F": "Tree (far, not counted)",
         "X": "Tree (off road / shrub)", "L": "Street light", "S": "Road sign",
         "K": "Traffic cone", "P": "Pole", "V": "Car", "M": "Motorcycle", "B": "Bicycle",
         "H": "Person"}
KIND_COLOURS = ["#E6194B", "#AAAAAA", "#777777", "#FFE119", "#F58231", "#FF4500", "#BBBBBB",
                "#4363D8", "#911EB4", "#46F0F0", "#F032E6"]


def config_xml(class_names):
    cls = "\n".join(f'    <Label value="{n}" background="{CLASS_COLOURS.get(n, "#888888")}"/>'
                    for n in class_names)
    kinds = "\n".join(f'    <Label value="{k}" background="{c}"/>'
                      for k, c in zip(KINDS.values(), KIND_COLOURS))
    return f"""<View>
  <Header value="$photo: scene classes and trees / objects (classifier predictions, please correct)"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <Header value="Scene classes (every pixel)" size="5"/>
  <BrushLabels name="classes" toName="image">
{cls}
  </BrushLabels>
  <Header value="Trees and objects (one region each)" size="5"/>
  <BrushLabels name="instances" toName="image">
{kinds}
  </BrushLabels>
  <TextArea name="notes" toName="image" placeholder="Notes on this photo" rows="2" editable="true"/>
</View>
"""


def region(from_name, label, mask, rid=None, meta=None):
    r = {"id": rid or uuid.uuid4().hex[:10], "from_name": from_name, "to_name": "image",
         "type": "brushlabels", "original_width": mask.shape[1], "original_height": mask.shape[0],
         "image_rotation": 0,
         "value": {"format": "rle", "rle": brush.mask2rle((mask > 0).astype(np.uint8) * 255),
                   "brushlabels": [label]}}
    if meta:
        r["meta"] = {"text": [meta]}
    return r


def read_csv(p):
    return list(csv.DictReader(open(p))) if p.exists() else []


def export_photo(d, photos, out_img, prefix, model_version):
    stem = d.name
    cm = np.load(d / f"{stem}_class_map.npy")
    assert cm.shape == (PANO_H, PANO_W), cm.shape
    names = [l.split("\t", 1)[1] for l in (d / f"{stem}_class_names.txt").read_text().splitlines()]
    src = next(photos.glob(stem + ".*"))
    pano = cv2.resize(cv2.imread(str(src)), (PANO_W, PANO_H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_img / f"{stem}.jpg"), pano, [cv2.IMWRITE_JPEG_QUALITY, 90])
    res = []
    for ci, n in enumerate(names):
        m = cm == ci
        if m.sum() >= 50:
            res.append(region("classes", n, m))
    trees = {r["tree_id"]: r for r in read_csv(d / f"{stem}_trees.csv")}
    objs = {r["obj_id"]: r for r in read_csv(d / f"{stem}_objects.csv")}
    n_inst = 0
    if (d / "instances.npz").exists():
        inst = np.load(d / "instances.npz")
        for k in sorted(inst.files):
            m = np.zeros(PANO_H * PANO_W, np.uint8)
            m[inst[k]] = 1
            info = trees.get(k) or objs.get(k) or {}
            extra = []
            for key in ("dist_m", "height_m", "conf", "det_score", "reason"):
                if info.get(key):
                    extra.append(f"{key}={info[key]}")
            res.append(region("instances", KINDS[k[0]], m.reshape(PANO_H, PANO_W),
                              meta=" ".join([k] + extra)))
            n_inst += 1
    summ = {r["item"]: r["count"] for r in read_csv(d / f"{stem}_summary.csv")}
    task = {"data": {"image": prefix + f"{stem}.jpg", "photo": stem,
                     "summary": "; ".join(f"{k}: {v}" for k, v in summ.items())},
            "predictions": [{"model_version": model_version, "result": res}]}
    return task, len(res) - n_inst, n_inst, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-prefix", default="/data/local-files/?d=label_studio/images/")
    ap.add_argument("--model-version", default="classify_scene_v2")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    tasks, names = [], None
    for run in a.runs:
        for d in sorted(p for p in Path(run).iterdir() if p.is_dir()):
            if not (d / f"{d.name}_class_map.npy").exists():
                continue
            t, nc, ni, names = export_photo(d, Path(a.photos), out / "images", a.image_prefix,
                                            a.model_version)
            tasks.append(t)
            print(f"{d.name}: {nc} class regions, {ni} tree/object regions")
    json.dump(tasks, open(out / "tasks.json", "w"))
    (out / "config.xml").write_text(config_xml(names))
    print("tasks:", len(tasks), "->", out)


if __name__ == "__main__":
    main()
