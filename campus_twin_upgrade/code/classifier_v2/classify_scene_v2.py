"""Upgraded run of KrishnaKaranwal21/Classification scene_classifier, without editing it.

Changes against classify_scene.py (everything else, cloud logic included, is unchanged):
  1. Segmentation: SegFormer-B5 (ADE20K) and Mask2Former Swin-L (ADE20K) class
     probabilities averaged per pixel, instead of SegFormer alone.
  2. Detection: Grounding-DINO tiny kept (base was tried on 5 photos and dropped); V2_DINO=base switches it.
  3. Masks: SAM 2.1 large instead of tiny (image embedding computed once per view).
  4. Canopy-split guard: after split_canopy_group, neighbouring parts are merged back unless
     each has its own crown mass AND they are separated by trunk distance, a crown-top dip
     or clearly different leaves (HANDOFF known problem 1).
Usage: python classify_scene_v2.py --input photos/ --output out/ [classify_scene options]
       extra: --no-guard, --guard-sep-deg, --guard-dip, --guard-leaf, --guard-ratio
"""
import os, sys, math, pickle, hashlib
from pathlib import Path
REPO = Path(os.environ.get("CLS_REPO", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, str(REPO / "scene_classifier"))
sys.path.insert(0, str(REPO))
import classify_scene as cs  # noqa: E402
import detect_street_objects as dso  # noqa: E402
import numpy as np, torch, cv2  # noqa: E402
from PIL import Image  # noqa: E402

SEG_W_SEGFORMER = float(os.environ.get("SEG_W_SEGFORMER", "0.5"))
M2F_INPUT = int(os.environ.get("M2F_INPUT", "640"))
DUMP_DIR = os.environ.get("CANOPY_DUMP")      # pickle each canopy split for offline tuning


class EnsembleSegmenter(dso.Segmenter):
    def __init__(self, device):
        super().__init__("nvidia/segformer-b5-finetuned-ade-640-640", device)
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        name = "facebook/mask2former-swin-large-ade-semantic"
        self.m2f_proc = AutoImageProcessor.from_pretrained(name)
        self.m2f = Mask2FormerForUniversalSegmentation.from_pretrained(name).to(device).eval()
        a = {int(k): v for k, v in self.model.config.id2label.items()}
        b = {int(k): v for k, v in self.m2f.config.id2label.items()}
        assert len(a) == len(b) == 150, (len(a), len(b))
        same = sum(a[i].split(",")[0].strip().lower() == b[i].split(",")[0].strip().lower() for i in a)
        print(f"ensemble: {same}/150 ADE class names agree between SegFormer and Mask2Former")
        assert same >= 140

    def predict(self, view_rgb):
        torch_ = self.torch
        h, w = view_rgb.shape[:2]
        with torch_.no_grad():
            img = cv2.resize(view_rgb, (dso.SEG_INPUT, dso.SEG_INPUT), interpolation=cv2.INTER_AREA)
            x = self.processor(images=img, return_tensors="pt", do_resize=False)["pixel_values"]
            p1 = self.model(pixel_values=x.to(self.device)).logits.softmax(1)        # 1,150,256,256
            img2 = cv2.resize(view_rgb, (M2F_INPUT, M2F_INPUT), interpolation=cv2.INTER_AREA)
            x2 = self.m2f_proc(images=img2, return_tensors="pt", do_resize=False)["pixel_values"]
            o = self.m2f(pixel_values=x2.to(self.device))
            cls = o.class_queries_logits.softmax(-1)[..., :-1]                      # 1,Q,150
            msk = o.masks_queries_logits.sigmoid()                                   # 1,Q,h,w
            p2 = torch_.einsum("bqc,bqhw->bchw", cls, msk)
            p2 = p2 / p2.sum(1, keepdim=True).clamp_min(1e-6)
            p2 = torch_.nn.functional.interpolate(p2, size=p1.shape[-2:], mode="bilinear",
                                                  align_corners=False)
            p = SEG_W_SEGFORMER * p1 + (1 - SEG_W_SEGFORMER) * p2
            p = torch_.nn.functional.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
            return p.argmax(1)[0].cpu().numpy().astype(np.int32)


class BigDetector(cs.Detector):
    """Grounding-DINO (tiny by default, V2_DINO=base to try the larger one) + SAM 2.1 large,
    one SAM image embedding per view, and a colour pre-check on traffic cones."""

    def __init__(self, device):
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                                  Sam2Model, Sam2Processor)
        self.device = device
        # V2_DINO=tiny (default) keeps the repo's tuned box detector; base was tried on 5 photos
        # and merged rows of trees into one box and missed lamps at the repo's thresholds.
        name = "IDEA-Research/grounding-dino-" + os.environ.get("V2_DINO", "tiny")
        self.dproc = AutoProcessor.from_pretrained(name)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(device).eval()
        name = "facebook/sam2.1-hiera-large"
        self.sproc = Sam2Processor.from_pretrained(name)
        self.sam = Sam2Model.from_pretrained(name).to(device).eval()
        self._key, self._emb = None, None

    def _embed(self, img, inp):
        key = (img.shape, hashlib.md5(np.ascontiguousarray(img[::7, ::7]).tobytes()).hexdigest())
        if key != self._key:
            with torch.no_grad():
                self._emb = self.sam.get_image_embeddings(inp["pixel_values"])
            self._key = key
        return self._emb

    def _run(self, img, **prompts):
        inp = self.sproc(images=Image.fromarray(img), return_tensors="pt", **prompts).to(self.device)
        emb = self._embed(img, inp)
        kw = {k: v for k, v in inp.items() if k not in ("pixel_values", "original_sizes", "reshaped_input_sizes")}
        with torch.no_grad():
            out = self.sam(image_embeddings=emb, multimask_output=False, **kw)
        m = self.sproc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu())[0]
        return [mm[0].numpy() > 0 for mm in m]

    def masks(self, img, boxes):
        if not boxes:
            return []
        return self._run(img, input_boxes=[[list(map(float, b)) for b in boxes]])

    def boxes(self, img, prompts, thresholds):
        """Original box search, then drop 'traffic cone' boxes with almost no orange in them.
        The original paints every cone mask onto the class map before its own orange check,
        so a grey false cone near the camera left thousands of dotted 'cone' pixels."""
        dets = super().boxes(img, prompts, thresholds)
        if os.environ.get("CONE_PREFILTER", "1") == "0":
            return dets
        keep = []
        for d in dets:
            if d["prompt"] == "traffic cone":
                x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
                crop = img[max(y1, 0):max(y2, y1 + 1), max(x1, 0):max(x2, x1 + 1)]
                if crop.size:
                    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).reshape(-1, 3)
                    orange = ((hsv[:, 0] < 20) | (hsv[:, 0] > 165)) & (hsv[:, 1] > 110)
                    if orange.mean() < 0.10:
                        continue
            keep.append(d)
        return keep


def sam_prompted_v2(det, img, boxes, points, labels):
    if not boxes:
        return []
    if not isinstance(det, BigDetector):
        return _orig_sam_prompted(det, img, boxes, points, labels)
    return det._run(img, input_boxes=[[list(map(float, b)) for b in boxes]],
                    input_points=[[[list(map(float, p_)) for p_ in pts] for pts in points]],
                    input_labels=[[list(map(int, l_)) for l_ in labels]])


_orig_sam_prompted = cs.sam_prompted
cs.sam_prompted = sam_prompted_v2

# ---------------------------------------------------------------------------------------
GUARD = {"on": True, "sep_deg": 8.0, "dip": 0.12, "leaf": 1.0, "ratio": 0.25}
GUARD_LOG = []


def part_stats(p, u):
    ys, xs = np.divmod(p["own"], cs.PANO_W)
    rel = (xs - u + cs.PANO_W // 2) % cs.PANO_W
    return ys, rel


def pair_keep(a, b, u, leaf):
    """True if parts a (left) and b (right) look like two trees."""
    ya, ra = part_stats(a, u)
    yb, rb = part_stats(b, u)
    na, nb = len(a["own"]), len(b["own"])
    ratio = min(na, nb) / max(na, nb)
    ma, mb = np.median(ra), np.median(rb)
    sep_deg = abs(mb - ma) / cs.PANO_W * 360
    # crown-top profile across both parts
    rr = np.concatenate([ra, rb]).astype(int)
    yy = np.concatenate([ya, yb])
    x0 = rr.min()
    top = np.full(rr.max() - x0 + 1, np.iinfo(np.int32).max, np.int64)
    np.minimum.at(top, rr - x0, yy)
    valid = top < np.iinfo(np.int32).max
    top = top.astype(float)
    top[~valid] = np.nan
    lo, hi = int(min(ma, mb)) - x0, int(max(ma, mb)) - x0
    pa = np.nanmin(top[max(0, int(ra.min()) - x0):int(ra.max()) - x0 + 1])
    pb = np.nanmin(top[max(0, int(rb.min()) - x0):int(rb.max()) - x0 + 1])
    between = top[lo:hi + 1]
    between = between[~np.isnan(between)]
    crown_h = max(1.0, np.percentile(yy, 95) - min(pa, pb))
    dip = ((between.max() - max(pa, pb)) / crown_h) if len(between) else 0.0
    # leaf difference: distance of the two mean signatures over the spread inside each
    la, lb = leaf[a["own"]], leaf[b["own"]]
    spread = 0.5 * (np.linalg.norm(la - la.mean(0), axis=1).mean() +
                    np.linalg.norm(lb - lb.mean(0), axis=1).mean()) + 1e-6
    leafd = np.linalg.norm(la.mean(0) - lb.mean(0)) / spread
    keep = ratio >= GUARD["ratio"] and (sep_deg >= GUARD["sep_deg"] or dip >= GUARD["dip"]
                                        or leafd >= GUARD["leaf"])
    return keep, {"ratio": round(float(ratio), 3), "sep_deg": round(float(sep_deg), 2),
                  "dip": round(float(dip), 3), "leaf": round(float(leafd), 3), "keep": bool(keep)}


def merge_parts(a, b):
    own = np.union1d(a["own"], b["own"])
    raw = np.union1d(a["raw"], b["raw"])
    return {**a, "own": own, "idx": own, "raw": raw, "canopy_split": True}


def guard_parts(c, parts, leaf):
    ys, xs = np.divmod(c["own"], cs.PANO_W)
    u = cs.circ_mean_u(xs)
    parts = sorted(parts, key=lambda p: np.median(part_stats(p, u)[1]))
    changed = True
    while changed and len(parts) >= 2:
        changed = False
        for i in range(len(parts) - 1):
            keep, info = pair_keep(parts[i], parts[i + 1], u, leaf)
            GUARD_LOG.append(info)
            if not keep:
                parts[i:i + 2] = [merge_parts(parts[i], parts[i + 1])]
                changed = True
                break
    if len(parts) < 2:
        out = dict(c)
        return [out]
    return parts


_orig_split = cs.split_canopy_group
_dump_n = [0]


def split_canopy_group_v2(c, full, det, leaf, args, dbg_dir=None, lamp_az=()):
    parts = _orig_split(c, full, det, leaf, args, dbg_dir=dbg_dir, lamp_az=lamp_az)
    if DUMP_DIR and len(parts) >= 2:
        Path(DUMP_DIR).mkdir(parents=True, exist_ok=True)
        _dump_n[0] += 1
        with open(Path(DUMP_DIR) / f"{os.environ.get('CUR_PHOTO','x')}_{_dump_n[0]}.pkl", "wb") as f:
            pickle.dump({"c_own": c["own"], "c_raw": c["raw"],
                         "parts": [{"own": p["own"], "raw": p["raw"]} for p in parts],
                         "leaf_own": leaf[c["own"]]}, f)
    if not GUARD["on"] or len(parts) < 2:
        return parts
    n0 = len(parts)
    parts = guard_parts(c, parts, leaf)
    print(f"   canopy guard: {n0} parts -> {len(parts)}  {GUARD_LOG[-(n0 - 1):]}")
    return parts


cs.split_canopy_group = split_canopy_group_v2

# ---------------------------------------------------------------------------------------
# Capture each drawn tree / object outline with its id (contour() is always followed by the
# put() of that id), so per-instance masks can be exported (Label Studio, twin page).
import re as _re
_INST = {"pending": None, "masks": {}}
_ID_RE = _re.compile(r"^([TFXLSKPVMBH]\d{2})\b")
_orig_contour, _orig_put = cs.contour, cs.put


def contour_v2(bgr, idx, *a, **k):
    _INST["pending"] = np.asarray(idx)
    return _orig_contour(bgr, idx, *a, **k)


def put_v2(img, text, *a, **k):
    m = _ID_RE.match(str(text))
    if m and _INST["pending"] is not None:
        _INST["masks"][m.group(1)] = _INST["pending"]
        _INST["pending"] = None
    return _orig_put(img, text, *a, **k)


cs.contour, cs.put = contour_v2, put_v2

_orig_process = cs.process


def process_v2(path, *a, **k):
    os.environ["CUR_PHOTO"] = Path(path).stem
    out = Path(a[0]) / Path(path).stem
    done = out / ".done"
    if done.exists() and os.environ.get("RESUME") == "1":
        print("skip (done):", path)
        return [], [], [], []
    _INST["pending"], _INST["masks"] = None, {}
    r = _orig_process(path, *a, **k)
    np.savez_compressed(out / "instances.npz",
                        **{kk: v.astype(np.int32) for kk, v in _INST["masks"].items()})
    with open(out / "rows.pkl", "wb") as f:
        pickle.dump(r, f)
    done.write_text("ok")
    return r


cs.process = process_v2
_ORIG_SEG, _ORIG_DET = cs.Segmenter, cs.Detector
cs.Segmenter = lambda name, dev: EnsembleSegmenter(dev)
cs.Detector = BigDetector

if __name__ == "__main__":
    argv = sys.argv[1:]
    def pop(flag, cast):
        if flag in argv:
            i = argv.index(flag)
            v = cast(argv[i + 1]); del argv[i:i + 2]; return v
        return None
    if "--no-guard" in argv:
        argv.remove("--no-guard"); GUARD["on"] = False
    for fl, key in (("--guard-sep-deg", "sep_deg"), ("--guard-dip", "dip"),
                    ("--guard-leaf", "leaf"), ("--guard-ratio", "ratio")):
        v = pop(fl, float)
        if v is not None:
            GUARD[key] = v
    if os.environ.get("BASELINE") == "1":       # original models, same wrapper (for dumps)
        cs.Segmenter, cs.Detector = _ORIG_SEG, _ORIG_DET
        GUARD["on"] = "--guard-on-baseline" in sys.argv
    print("guard:", GUARD)
    sys.argv = [sys.argv[0]] + argv
    cs.main()
