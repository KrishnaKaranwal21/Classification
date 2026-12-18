# Handoff: 360° street-scene classifier (`scene_classifier/`)

Last updated: 2026-12-16

## Goal (from the user)

For each equirectangular 360° street photo:

- classify **every pixel**: road, footpath, sky, **cloud**, tree, palm, grass, soil, building,
  wall, fence, vehicle, person, pole, street light, signboard, traffic cone, …
- count **roadside trees only**. Far trees are recognised but **not counted**, and trees
  inside compounds are not counted. **Two touching trees must never be merged into one.**
- count **tall roadside street lamps only**, in their own colour (cyan). Short garden or
  compound lamps are ignored.
- also detect road signs and movable traffic cones.
- the user is happy with how clouds are handled; **don't change the cloud logic**.

The user reviews results visually in `results_all/compare_trees_objects/`, which holds all
`*_trees_objects_pano.jpg` images side by side. They compare each run with the previous one,
so check every image before claiming a change is an improvement.

## Files

| Path | What |
|---|---|
| `scene_classifier/classify_scene.py` | the whole pipeline (single script) |
| `detect_street_objects.py` (parent folder) | older pipeline; **imported for helpers only** (`PanoGrid`, `Segmenter`, `split_panorama`, `stitch_map`, `view_axes`, `smooth_view_seams`, `iou`, `view_point_to_pano`). Do not edit it. |
| `photos/` | the 34 panoramas (+ `T1_test.jpg`) at full 11968×5984, JPEG quality 92; **use these as input** |
| `scene_classifier/all_photos/` | (local only) symlinks to the full-size originals |
| `scene_classifier/results_all/` | latest run: one folder per photo + combined CSVs |
| `scene_classifier/results_all/compare_trees_objects/` | all 34 `*_trees_objects_pano.jpg` for side-by-side review |
| `scene_classifier/results/` | older single-photo test outputs (T1, test_photos), can be deleted |
| `T1.jpg` (parent folder) | first test photo |

## Repository

GitHub: https://github.com/KrishnaKaranwal21/Classification

**Not in the repo** (too big, or machine-specific):
- `venv/`: recreate it with `pip install -r requirements.txt`.
- Model weights: the `*.pt` files and `weights/clip` belong to the old YOLO/CLIP pipeline. The HuggingFace models are re-downloaded on first use; set `HF_HUB_OFFLINE=0` once.
- The full-size originals of the panoramas (11968×5984, about 35 MB each). They stay on the owner's machine at `~/Documents/Projects/Digital Twin/Panorama/<road>/{Trees,Street Lamps,Road}/*.jpg`.
  **The repo has them in `photos/`** (34 photos plus `T1_test.jpg`, 438 MB). They are at the **full 11968×5984 resolution**, re-saved as JPEG quality 92 with EXIF kept (about 13 MB each instead of about 35 MB) so they fit on GitHub. Re-saving changes the pixels slightly, so counts can differ from the originals by about ±1 per category. On R02A_P1 the original gives 19 trees, and quality 85 / 95 copies gave 18 / 19. **Do not shrink them.** An earlier 8192×4096 version lost 3–4 roadside trees per photo, because the trunk close-ups need full detail. `results_all/` was made from the untouched originals, which stay on the owner's machine.
- The `*.npy` class maps, the per-view images (`views/`) and `canopy_debug/`. Rerun the script to get them back.

**In the repo**: the code, this handoff, the CSVs, `*_trees_objects_pano.jpg`, `*_classes_pano.jpg`,
and `results_all/compare_trees_objects/`, the latest run for review.

## How to run

```bash
cd ~/Documents/Projects/Classification/scene_classifier
../venv/bin/python classify_scene.py --input ../photos --output results_all
mkdir -p results_all/compare_trees_objects && cp results_all/R*/*_trees_objects_pano.jpg results_all/compare_trees_objects/
```

- It runs on Apple GPU (MPS) and takes about 90 s per photo, so all 34 photos take about 50 minutes. Run it in the background.
- `rm -rf results_all` first if you want a clean run. Copy the compare images with
  `results_all/R*/…`, not `results_all/*/…`, because the latter also matches the compare folder itself.
- Debug switches: `CANOPY_DEBUG=1` writes `<photo>/canopy_debug/canopy_az*.jpg`, the trunk
  close-ups with the kept trunks boxed, and prints why trunks were rejected. `TRUNK_DEBUG=1`
  prints the crown-shape trunk finder's internals.
- Models load offline from the HuggingFace cache (`HF_HUB_OFFLINE=1` is set in the script):
  `nvidia/segformer-b5-finetuned-ade-640-640`, `IDEA-Research/grounding-dino-tiny`,
  `facebook/sam2.1-hiera-tiny`.

## Pipeline (in order)

1. **Views.** The pano is cut into 25 perspective views: 8 yaws at pitch 0, 25 and −45, plus one zenith view.
   `dso.VIEWS` is overridden at import. The −45 ring looks at the ground around the camera;
   before it was added, the road and footpath near the camera were guessed and came out as
   square blocks.
2. **Per view.**
   - SegFormer (ADE20K) labels every pixel, and the labels are grouped into `STUFF` classes.
   - Grounding-DINO finds `tree` and `palm tree` boxes, which are cut out with SAM 2 and clipped to SegFormer's tree pixels.
   - Lamps, signs and cones are detected with `OBJ_PROMPTS`.
   - Down views search only for cones; the zenith view only segments.
3. **Class map** (`vote_stitch`). Every view that sees a pano pixel votes for its label,
   with view-centre pixels weighted more. Unseen pixels get the nearest label. A 5 px median filter removes speckle.
   - Cloud = sky pixels with low saturation (`--cloud-sat`). The user is happy with this; leave it.
   - `clean_ground`: paved ground below −50° is road (the camera stands on the carriageway).
     An asphalt colour model then fixes road and footpath mix-ups at the edges.
4. **Trees** (`resolve_trees` → splits → `clean_islands`).
   - Detected instances are merged across views (`merge_views`). Boxes that contain 2 or more other trees are dropped as groups.
   - Where two instances overlap, each pixel goes to the tree whose leaves (Lab colour and texture) it matches, followed by a median filter.
   - Tree pixels above `--max-tree-el` (65°) are never given to numbered trees, so overhead canopy doesn't form giant blobs.
   - Splitting, in order:
     - `split_by_leaves`: two clearly different leaf types side by side (rarely fires).
     - `split_by_trunks`: several solid stems in the bottom 35%, **and** a dip in the crown top between them.
     - `split_canopy_group`: crowns wider than 25° are covered with ≤ 70° close-ups and searched for `"tree trunk"`. Trunks must be upright, reach the foot, sit under the crown, not be a lamp pole, and not be much thinner than a trunk within 8°. Each tree is then traced by SAM using a box, a positive point on its trunk and negative points on its neighbours' trunks.
     - `clean_islands`: small detached pieces are given to the surrounding tree.
   - Leftover tree pixels that no box explained become trees if they are upright, or are merged into the tree they touch.
5. **Counting a tree.**
   - **Roadside.** `roadside_check` casts rays down from the foot until they reach road or footpath. Buildings count fully as a barrier and walls or fences count half. The first stretch below the foot is skipped, because the building behind the trunk often shows there.
   - **Near/far.** Distance is taken to the road edge below the tree (`road_edge_distance`), capped by a size check: no tree is taller than `--tree-max-m`, so a tree that fills the picture must be near. A tree is near if that distance is ≤ `--max-dist-m` (25 m).
   - **Shrubs.** Plants shorter than `--tree-min-m` (3 m) are shrubs.
   - **Labels.** Counted trees are `T01…`. Far trees are `F01…`, shown dashed grey. Off-road trees and shrubs are `X01…`.
6. **Lamps.**
   - A lamp is counted only if it is at least `--lamp-min-m` (6 m) tall, stands within `--lamp-gap-deg` (12°) of the road, and is not on a building or wall.
   - It is drawn filled cyan (`LAMP_RGB`); tree colours exclude cyan and blue.
   - A lamp head and its pole at the same bearing are merged into one lamp.
   - Objects seen in two views are merged by outline overlap or by a shared foot position.
7. **Cones** must be orange (HSV check) and stand on road or footpath. **Signs** must be at the roadside.

## Outputs per photo (`results_all/<photo>/`)

- `*_trees_objects_pano.jpg`: the main picture, with road, footpath, sky and cloud tinted, numbered trees, cyan lamps, signs, cones and a summary box.
- `*_classes_pano.jpg`: the full class map with a legend.
- `*_class_map.npy` and `*_class_names.txt`: the class map as data.
- `*_trees.csv`: id, counted, reason, distances (`dist_m`, `road_edge_dist_m`, `max_dist_by_size_m`), `height_m` and angles.
- `*_objects.csv`, `*_class_areas.csv`, `*_summary.csv`.
- `views/`: the per-view detections.
- The top-level `trees.csv`, `objects.csv`, `class_areas.csv` and `summary.csv` combine all photos.

## Latest results (all 34 photos, run on 2026-12-16)

Roadside trees / far / lamps / signs / cones:

R02A_Back 15/6/4/2/0 · R02A_Front 10/11/3/2/3 · R02A_P1 19/8/3/4/6 · R02A_P2 13/6/5/2/1 ·
R02A_P3 11/11/2/2/0 · R02A_P4 12/3/3/1/0 · R02A_P5 17/8/2/2/1 · R02A_T1 15/9/2/2/2 ·
R02A_T3 10/4/4/2/2 · R02A_T4 7/7/3/4/1 · R02A_T5 7/8/1/2/0 · R02A_T6 8/6/1/1/0 ·
R02A_T7 20/4/0/3/0 · R03C_Back 12/4/6/2/0 · R03C_Front 11/10/4/3/1 · R03C_P1 7/9/3/6/5 ·
R03D_Front 12/5/4/4/0 · R03D_P1 13/6/6/6/0 · R03D_T1 12/4/2/4/0 · R03D_T2 14/3/2/6/1 ·
R03D_T3 14/7/1/6/2 · R10A_Back 8/8/4/3/0 · R10A_Front 9/12/5/1/0 · R10A_P1 8/13/4/2/0 ·
R10A_P2 12/8/5/2/0 · R10A_P3 9/6/5/5/0 · R10A_P4 10/11/2/5/0 · R10A_T1 7/11/3/4/0 ·
R10A_T2 9/10/2/4/0 · R13A_Back 12/11/4/2/0 · R13A_T1 13/4/2/2/0 · R13A_T2 15/6/3/3/0 ·
R13A_T3 15/8/3/2/0 · R13A_T4 19/6/3/0/0

Each photo is counted on its own. Neighbouring photos on the same road overlap, so these
counts can't be summed into road totals; that needs a cross-photo merge using GPS or heading.

## Known problems (most important first)

1. **The canopy splitter (`split_canopy_group`) over-splits some single big trees.** It
   enabled real splits of merged groups (R02A_T7's tree row, R02A_P3's right group, R02A_Back,
   R10A_P3), but it also cuts single large trees into 2–3 pieces, often with straight diagonal
   edges where SAM's outlines overlap. Confirmed cases are R02A_P1 (the left tree is
   T03/T04/T05, the centre tree is T06/T07/T08), R13A_T4 (T13/T14) and R10A_T1 (one banyan-like
   tree with hanging roots became T04/T05/T06). Tree counts jumped in this last run
   (R02A_T7 20, R02A_P1 19, R13A_T4 19), partly because of this. Ideas:
   - require each part to have its *own* crown mass, e.g. its SAM mask covers at least X % of its part, and drop the split otherwise;
   - require the trunks to be ≥ 8° apart (`--trunk-sep-deg 8`);
   - require a crown-top dip **or** clearly different leaves between neighbouring parts;
   - check with `CANOPY_DEBUG=1`, since the trunk boxes themselves have been accurate.

   Quick switches: `--group-min-deg 999` turns the canopy splitter off;
   `--trunk-sep-deg 8` makes it stricter.
2. **Flat-topped crowns** at about 65–79° on trees right next to the camera. This is a
   trade-off: letting tree pixels above 65° into numbered trees brought back giant overhead
   blobs, and the user said that run was worse.
3. **Tree heights** are often blank, because the foot is hidden; heights above 35 m are
   blanked rather than printed.
4. **Lamp counts dropped** compared with early versions (R02A_P1 had 5 and now has 3). The
   rejected lamps (`objects.csv`, `reason` column) haven't been checked one by one.
5. **Footpath** in open plazas (R10A_T1, R02A_T4 courtyard) is still mixed with paved or sandy areas.
6. **Small speckle** remains in a few places where two trees overlap (e.g. R13A_Back T01/T02).
7. The camera height is assumed to be 2.0 m (`--camera-height`). All distances scale with it,
   so measure the real height of the rig.

## History (what was tried and why)

- Started from `detect_street_objects.py` (trunk-based splitting on the SegFormer mask), which merged neighbouring trees.
- Switching to per-tree detection (DINO + SAM) fixed most merges.
- Roadside filter added, followed by the skip-below-foot fix: the building behind the trunk read as a barrier.
- Far rule went from the trunk-base distance (unreliable, trunks hidden) to the road-edge distance, then gained the size cap.
- Ground views and vote stitching fixed the square blocks in road and footpath.
- A zenith view plus the 65° cut removed the stripes at the top of the sky and the overhead blobs.
- Leaf-based border assignment, median filtering and `clean_islands` reduced the speckle.
- Splitting by trunks:
  - stem columns alone produced strips (it cut single trees);
  - adding the crown-dip check made it safe but rarely triggered;
  - trunk detection in close-ups, with SAM tracing each tree, is the current version. It is
    powerful but over-splits some single trees (known problem 1).
- A run the user called "worse than the last one" was caused by giant overhead blobs. The
  lesson: always review all 34 images after every change, not just the test photos.
