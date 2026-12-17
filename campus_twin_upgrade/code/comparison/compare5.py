"""Compare classifier runs for a few photos: 16 Dec results, original code rerun here, upgraded (v2).

python compare5.py --photos R02A_P1 ... --out DIR
Writes DIR/<photo>_compare.jpg (three panoramas stacked), DIR/comparison.csv and DIR/comparison.md.
"""
import argparse, csv, os
import os
from pathlib import Path
import cv2, numpy as np

W = Path(os.environ.get('WORK_DIR', '.'))
DEC16 = W / 'repo/scene_classifier/results_all'


def src_dirs(p):
    here = W / 'runs/orig_out' / p if (W / 'runs/orig_out' / p).exists() else W / 'runs/base_five' / p
    first = W / 'runs/v2_test' / p if (W / 'runs/v2_test' / p).exists() else W / 'runs/v2_five' / p
    upg = os.environ.get('UPG', 'runs/v2c_five')
    d = {'16 Dec': DEC16 / p, 'Original, rerun here': here, 'Upgraded': W / upg / p}
    if upg != 'runs/v2b_five':
        d['Upgrade with split guard'] = W / 'runs/v2b_five' / p
    d['Upgrade first try (larger box detector)'] = first
    return d


def rows(path):
    if not path.exists():
        return None
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def stats(d, p):
    t, o, a = rows(d / f'{p}_trees.csv'), rows(d / f'{p}_objects.csv'), rows(d / f'{p}_class_areas.csv')
    if t is None:
        return None
    s = {}
    counted = [r for r in t if r['counted'] == '1']
    s['roadside trees'] = len(counted)
    s['palms among them'] = sum(r['type'] == 'palm' for r in counted)
    s['heights filled'] = f"{sum(bool(r['height_m']) for r in counted)}/{len(counted)}"
    reasons = [r['reason'] for r in t if r['counted'] != '1']
    s['far trees'] = sum('far' in x for x in reasons)
    s['off road / shrub'] = len(reasons) - s['far trees']
    for cls, name in [('street_light', 'street lamps'), ('road_sign', 'road signs'), ('traffic_cone', 'traffic cones')]:
        s[name] = sum(r['class'] == cls and r['counted'] == '1' for r in (o or []))
    pct = {r['class']: float(r['sphere_pct']) for r in (a or [])}
    s['greenery %'] = round(sum(pct.get(k, 0) for k in ('tree', 'palm', 'grass', 'bush / plant')), 1)
    s['sky %'] = round(pct.get('sky', 0) + pct.get('cloud', 0), 1)
    for k in ('road', 'footpath', 'building'):
        s[f'{k} %'] = round(pct.get(k, 0), 1)
    m = d / f'{p}_class_map.npy'
    if m.exists():
        cm = np.load(m)
        small = 0
        for c in np.unique(cm):
            n, _, st, _ = cv2.connectedComponentsWithStats((cm == c).astype(np.uint8), connectivity=8)
            small += int((st[1:, cv2.CC_STAT_AREA] < 400).sum())
        s['speckles (<400 px)'] = small
    else:
        s['speckles (<400 px)'] = '-'
    return s


def panel(d, p, label, width=2048, kind='trees_objects'):
    im = cv2.imread(str(d / f'{p}_{kind}_pano.jpg'))
    if im is None:
        im = np.full((width // 2, width, 3), 60, np.uint8)
    im = cv2.resize(im, (width, width // 2), interpolation=cv2.INTER_AREA)
    bar = np.full((56, width, 3), 255, np.uint8)
    cv2.putText(bar, f'{p}   {label}', (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([bar, im])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--photos', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    table = []
    for p in a.photos:
        ds = src_dirs(p)
        cv2.imwrite(str(out / f'{p}_compare.jpg'), np.vstack([panel(d, p, k) for k, d in list(ds.items())[:3]]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        two = [(k, ds[k]) for k in ('Original, rerun here', 'Upgraded')]
        cv2.imwrite(str(out / f'{p}_classes_compare.jpg'),
                    np.vstack([panel(d, p, k + ', classes', kind='classes') for k, d in two]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        for k, d in ds.items():
            s = stats(d, p)
            if s:
                table.append({'photo': p, 'run': k, **s})
    keys = list(table[0].keys())
    with open(out / 'comparison.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(table)
    md = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    md += ['| ' + ' | '.join(str(r[k]) for k in keys) + ' |' for r in table]
    (out / 'comparison.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
