"""Side-by-side crops of each road tree as seen in every photo, to check the cross-photo merges."""
import os
RD = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.environ.get('PHOTOS_DIR', os.path.join(RD, '..', '..', '..', 'photos'))
GEOJSON = os.environ.get('TWIN_GEOJSON', os.path.join(RD, '..', '..', 'results_2026-12-17', 'twin_layer', 'scene_classification.geojson'))
import sys, os, cv2, numpy as np, pandas as pd
def crop(img, x, y, w=560, h=640):
    H, W = img.shape[:2]; xs = (np.arange(x-w//2, x+w//2)) % W
    y0 = int(np.clip(y-h*0.55, 0, H-h)); return img[y0:y0+h][:, xs]
def main(out, photos_dir=PHOTOS, only_multi=True):
    D = pd.read_csv(f'{out}/detections.csv'); T = pd.read_csv(f'{out}/road_trees.csv')
    os.makedirs(f'{out}/check_sheets', exist_ok=True); cache = {}
    for _, t in T.iterrows():
        d = D[D.road_tree == t['name']]
        if only_multi and len(d) < 2: continue
        tiles = []
        for _, r in d.iterrows():
            if r.photo not in cache: cache[r.photo] = cv2.imread(f'{photos_dir}/{r.photo}.jpg')
            k = cache[r.photo].shape[1]/4096
            c = cv2.resize(crop(cache[r.photo], int(r.pano_x*k), int(r.pano_y*k), int(560*k), int(640*k)), (560, 640))
            cv2.rectangle(c, (0, 0), (560, 34), (0, 0, 0), -1)
            cv2.putText(c, f'{r.photo} {r.tree_id_in_photo}  {r.dist_m:.0f} m', (8, 24), 0, 0.75, (255, 255, 255), 2)
            tiles.append(c)
        sheet = np.hstack(tiles)
        bar = np.zeros((44, sheet.shape[1], 3), np.uint8)
        cv2.putText(bar, f"{t['name']}  ({t['side']} side, {t['from_north_end_m']:.0f} m from the north end)", (8, 30), 0, 0.9, (255, 255, 255), 2)
        sheet = np.vstack([bar, sheet]); s = min(1.0, 2400/sheet.shape[1])
        cv2.imwrite(f"{out}/check_sheets/{t['name']}.jpg", cv2.resize(sheet, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 80])
if __name__ == '__main__': main(sys.argv[1])
