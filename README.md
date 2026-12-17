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
../venv/bin/python classify_scene.py --input <folder of panoramas> --output results_all
```

The raw panoramas (34 photos, about 35 MB each) are **not** in this repo. They live locally in `~/Documents/Projects/Digital Twin/Panorama/<road>/…`.
