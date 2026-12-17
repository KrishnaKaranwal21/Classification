# 5-photo comparison (17 Dec 2026)

Photos: R02A_P1, R13A_T4, R10A_T1 (big trees the old code splits into pieces), R02A_T7, R02A_P3 (rows of trees it splits well).

Runs compared:

- **16 Dec**: the repo's own results_all, made on another machine.
- **Original, rerun here**: the same repo code run again on this machine (CPU). It already differs from 16 Dec (for example 15 roadside trees in R02A_P1 instead of 19), so the machine alone moves the counts. Compare the upgrade with this row.
- **Upgraded**: two segmentation models combined (SegFormer-B5 and Mask2Former-Large), the larger SAM 2.1 mask model and a colour check that drops grey "traffic cones". The repo's own tree splitting is kept as it is.
- **Upgrade with split guard**: the same, plus a guard meant to stop one big tree being split into pieces. Dropped: it merged separate trees.
- **Upgrade first try**: as above but with the larger Grounding-DINO box detector. Dropped: it merged rows of trees into one box and missed lamps.

Files:

- `comparison.md` / `comparison.csv`: counts and class shares per photo and run. "Speckles" counts tiny islands of one class inside another on the class map (lower is cleaner).
- `<photo>_compare.jpg`: trees and objects drawn, 16 Dec over original rerun over upgraded.
- `<photo>_classes_compare.jpg`: the class map, original rerun over upgraded.

What the 5 photos show:

- The class map is cleaner with the upgrade: bare soil is no longer called footpath (R02A_T7 left side), building walls are no longer patchy "wall", and there are 6 to 21% fewer speckles in four photos (R10A_T1 is unchanged). Class shares move by up to 4 points (R02A_T7 building).
- The colour check removed a false traffic cone that had left thousands of dotted "cone" pixels in R02A_P1.
- Without the guard, the upgrade counts about the same roadside trees as the original code: 16, 11, 15, 6 and 17 against 15, 9, 16, 7 and 16 (65 against 63 in all). The guard had merged separate trees in R02A_T7 (down to 10) and did not fix the big-tree splits, so it is off.
- Nobody has counted these photos by hand, so a different number is not yet a better one. Correcting these 5 photos in Label Studio (see ../label_studio) would give true counts to score every run against.
