# Campus twin upgrade (added 17 Dec 2026)

Everything here is new and lives only in this folder. Nothing else in the repo was changed:
`scene_classifier/`, `detect_street_objects.py` and `photos/` are untouched, and the cloud
logic in HANDOFF.md is unchanged.

## What is in this folder

| Folder | What it holds |
|---|---|
| `code/classifier_v2/` | Upgraded classifier. Runs the repo's `scene_classifier/classify_scene.py` with stronger models, without editing it. |
| `code/comparison/` | Side-by-side comparison of the original and upgraded results for chosen photos. |
| `code/road_naming/` | One road at a time: places each photo on the road, projects its trees to the ground and gives a tree seen in several photos one name. |
| `code/twin_layer/` | Builds one merged results file (GeoJSON) and adds it to the campus twin HTML page. |
| `code/label_studio/` | Exports results to Label Studio for checking and reads the checked labels back. |
| `results_2026-12-17/comparison_5_photos/` | Original vs upgraded on 5 photos (R02A_P1, R02A_P3, R02A_T7, R10A_T1, R13A_T4). |
| `results_2026-12-17/classified_R02A/` | Upgraded classifier output for the 7 photos of road R02A (Front, P1 to P5, Back). |
| `results_2026-12-17/road_R02A/` | Road R02A: which road is R02A at each end (`front_roads.jpg`, `back_roads.jpg`) and the draft tree names. |
| `results_2026-12-17/twin_layer/` | The merged results file for the twin page (`scene_classification.geojson`). |

## Setup

    pip install -r requirements.txt pandas timm

Models download from Hugging Face on the first run: `nvidia/segformer-b5-finetuned-ade-640-640`,
`facebook/mask2former-swin-large-ade-semantic`, `IDEA-Research/grounding-dino-tiny`,
`facebook/sam2.1-hiera-large`. A GPU helps; on CPU each photo takes about 15 minutes.

All commands below are run from the repo root.

## How to run each step

### 1. Classify photos with the upgraded classifier

    mkdir -p r02a_in && for n in Front P1 P2 P3 P4 P5 Back; do cp photos/R02A_$n.jpg r02a_in/; done
    V2_DINO=tiny RESUME=1 python campus_twin_upgrade/code/classifier_v2/classify_scene_v2.py \
        --input r02a_in --output runs/r02a --no-guard

- `--no-guard` is the chosen setting. The extra "split guard" merged separate trees and was dropped.
- `RESUME=1` skips photos that already have results, so a stopped run can be started again.
- Output per photo: `<photo>_trees.csv`, `<photo>_objects.csv`, `<photo>_summary.csv`,
  class map and overlay pictures (`*_classes_pano.jpg`, `*_trees_objects_pano.jpg`).

### 2. Compare with the original classifier (optional)

    python scene_classifier/classify_scene.py --input r02a_in --output runs/original
    WORK_DIR=. python campus_twin_upgrade/code/comparison/compare5.py --photos R02A_P1 R02A_P3 --out comparison

### 3. Name the trees of one road (R02A)

    cd campus_twin_upgrade/code/road_naming
    python relrot.py R02A_Front R02A_P1 R02A_P2 R02A_P3 R02A_P4 R02A_P5 R02A_Back
    python road_v4.py --runs ../../../runs/r02a \
        --photos R02A_Front R02A_P1 R02A_P2 R02A_P3 R02A_P4 R02A_P5 R02A_Back \
        --south R02A_Front=82 R02A_P1=87 R02A_P2=85.5 R02A_P3=82 R02A_P5=88 R02A_Back=176 \
        --cp1 12 --lat-max 14 --out ../../../road_R02A
    python match_sheet.py ../../../road_R02A
    python map_plot.py ../../../road_R02A

- `relrot.py` finds how much each photo is turned against the others from far-away features it
  shares with them.
- `--south photo=az` is where R02A runs south in each picture (pano azimuth, 0 = picture centre,
  clockwise). Front and Back were checked by eye at the junctions. P1, P2, P3 and P5 come from
  the road edges. P4 follows from P3.
- `--cp1 12` puts P1 12 m from the north end. The other walk photos are placed by photo time.
- Trees beyond either junction (on the other roads) or more than 14 m from the road centre are
  left out.
- Output: `road_trees.csv` (one row per named tree), `detections.csv` (every tree in every photo
  with the name it got), `photo_placement.csv`, `road_map.png` and `check_sheets/` (crops of
  each merged tree from every photo, for checking by eye).
- Names: `R02A-W03` is the 3rd tree on the west side counted from the north end, and `E` is the
  east side. Where a tree falls on a tree in the twin's own tree plan, `twin_tree` gives that ID.

### 4. Put the results into the twin page

    python campus_twin_upgrade/code/twin_layer/merge_results.py --results runs/r02a --photos photos \
        --twin IITR_campus_twin.html --out scene_classification.geojson --images scene_images
    python campus_twin_upgrade/code/twin_layer/add_scene_layer.py --twin IITR_campus_twin.html \
        --scenes scene_classification.geojson --out IITR_campus_twin_classified.html --embed

The page shows the original panoramas by default. `--show classified` brings back the
classified pictures.

### 5. Label Studio (check and correct by hand)

    python campus_twin_upgrade/code/label_studio/ls_export.py --runs runs/r02a --photos photos --out label_studio
    # import label_studio/tasks.json into a local Label Studio, check, export, then:
    python campus_twin_upgrade/code/label_studio/ls_import.py --help

## What is done (17 Dec 2026)

- Upgraded classifier: SegFormer-B5 and Mask2Former together for the class map, SAM 2.1 large for
  the masks, and a colour check on traffic cones. The class maps are cleaner than before.
- 5-photo comparison: roadside tree counts are about the same as the original code (65 against
  63 in all), so the gain is in the class maps, not yet in the counts.
- One merged results file for the twin page. The page shows original panoramas, with the twin's
  own tree markers once each.
- Label Studio export and import scripts.
- Road R02A: all 7 photos classified, and which road is R02A at each end is confirmed.
- Road R02A tree names, draft: 37 trees found along R02A (23 west side, 14 east side), 19 of them seen in 2 or more photos.

## What is left

1. **Tree matching across photos is not reliable yet.** Spot checks of `check_sheets/` show that
   several merged trees are really different trees. The distance to a tree, worked out from
   where its trunk meets the ground, is off by several metres, and that is what the matching
   leans on. Treat the 37 names as a draft. Next: match on what the tree looks like as well as
   where it is, and check each merge in Label Studio.
2. Build the Label Studio tasks for the 7 R02A photos with the draft names, for checking by hand.
3. After R02A is right: the other roads, then linking names across roads at the junctions.
4. Rebuild the merged results file and the twin page from the new runs (step 4).
