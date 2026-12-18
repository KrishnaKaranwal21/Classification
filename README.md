# Classification: 360° street-scene classifier

This repo classifies every pixel of 360° (equirectangular) street photos: road, footpath, sky, cloud, trees and more. It counts **roadside trees** one by one: far trees are marked but not counted, and touching trees are kept apart. It also counts **tall roadside street lamps**, road signs and traffic cones.

- Code: [`scene_classifier/classify_scene.py`](scene_classifier/classify_scene.py), which uses helpers from `detect_street_objects.py`
- **Full handoff, covering the pipeline, settings, results, known problems and history: [`scene_classifier/HANDOFF.md`](scene_classifier/HANDOFF.md)**
- Latest results for all 34 photos: `scene_classifier/results_all/`. Images to compare side by side are in `scene_classifier/results_all/compare_trees_objects/`.

## Setup

```bash
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
```

Models (SegFormer-B5 ADE, Grounding-DINO tiny, SAM 2.1 tiny) are downloaded from HuggingFace on first use. The script sets `HF_HUB_OFFLINE=1`, so run once with `HF_HUB_OFFLINE=0` to download them.

## Run

```bash
cd scene_classifier
../venv/bin/python classify_scene.py --input ../photos --output results_all
```

`photos/` holds all 34 panoramas: roads R02A, R03C, R03D, R10A and R13A, with `_T*` for tree spots, `_P*` for lamp spots and `_Front`/`_Back` for road shots. There is also `T1_test.jpg`, the first test photo. They are at the **full 11968×5984 resolution**, re-saved as JPEG quality 92 with EXIF kept (about 13 MB each instead of about 35 MB) so they fit on GitHub. Re-saving changes the pixels slightly, so counts can differ from the originals by about ±1 per category. On R02A_P1 the original gives 19 trees, and quality 85 / 95 copies gave 18 / 19. **Do not shrink them.** An earlier 8192×4096 version lost 3–4 roadside trees per photo, because the trunk close-ups need full detail. `results_all/` was made from the untouched originals, which stay on the owner's machine.
