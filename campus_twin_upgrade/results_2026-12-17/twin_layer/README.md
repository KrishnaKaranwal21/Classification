# Street classification in the IITR campus twin

Files here:

- `scene_classification.geojson`: all 34 photo spots in one file. One Point per photo with the counts
  (roadside trees, far trees, street lamps, road signs, cones), the share of each class around the camera,
  every tree and object found, a check against the twin (satellite trees within 25 m, OSM lamps within 30 m)
  and how the spot was placed on the map.
- `scene_images/`: the 360 photos as taken (`R02A_P1.jpg`) and the classified versions
  (`R02A_P1_classified.jpg`, numbered trees, cyan lamps, tinted road, footpath and sky).
- `IITR_campus_twin_classified.html`: the twin page with a new "Street classification" layer, pictures inside
  the page (one file, about 65 MB). Clicking a spot opens the photo as taken, with the counts beside it.
  Per-photo tree numbers are left off the page for now, because each photo numbers its trees on its own,
  so a tree seen from two spots gets two names. The classified pictures and tree lists stay in the GeoJSON.
  The 15 photos taken at trees are the twin's own pink photo markers, so they get no second marker: clicking
  one adds this photo's counts under the twin's own text. Two photos taken on the same corner share one marker,
  with a button to switch between them. So 15 classification markers plus the twin's 15 photo markers, one per place.
- `IITR_campus_twin_classified_linked.html`: the same page loading the pictures from `scene_images/`
  (keep the folder next to it).
- `tools/merge_results.py` and `tools/add_scene_layer.py`: rebuild both from a new classifier run.

Rebuild after a new run:

    python tools/merge_results.py --results <scene_classifier/results_all> --photos <photos> \
        --twin IITR_campus_twin.html --out scene_classification.geojson --images scene_images
    python tools/add_scene_layer.py --twin IITR_campus_twin.html --scenes scene_classification.geojson \
        --out IITR_campus_twin_classified.html --embed

`--show classified` brings back the classified pictures and tree numbers on the page.

Where the spots go (the photos carry no GPS fix and no compass):

- tree spots (R02A_T3) sit on that tree in the twin's tree plan (R02-a-T03), within about 5 m;
- `_Front` and `_Back` sit on the start and end of their road section. The time stamps confirm this: shots on
  shared corners were taken seconds apart (R02A_Back and R10A_Front, R10A_Back and R13A_Back, R03C_Back and R03D_Front);
- lamp spots are placed along the section by photo time between leaving the start corner and reaching the end
  (R02-a and R10-a were each walked at about 0.44 m/s), within about 15 to 20 m.

Counts are per photo. Neighbouring photos overlap, so they can't be added into road totals yet.
