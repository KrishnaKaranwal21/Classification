"""Top-down map of the road: twin background, photo spots with facing arrows, named trees."""
import os
RD = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.environ.get('PHOTOS_DIR', os.path.join(RD, '..', '..', '..', 'photos'))
GEOJSON = os.environ.get('TWIN_GEOJSON', os.path.join(RD, '..', '..', 'results_2026-12-17', 'twin_layer', 'scene_classification.geojson'))
import sys, math, pickle, numpy as np, pandas as pd, cv2
sys.path.insert(0, RD); import world, road_trees as rt
def main(out, scale=10):
    W = pickle.load(open(RD + '/world.pkl', 'rb')); F = rt.road_frame()
    P = pd.read_csv(f'{out}/photo_placement.csv'); T = pd.read_csv(f'{out}/road_trees.csv'); D = pd.read_csv(f'{out}/detections.csv')
    # crop window in road frame: c -15..L+15, l -25..25 ; draw rotated so north is up (road nearly N-S)
    xs, ys = [], []
    for c in (-15, F['L']+15):
        for l in (-28, 28):
            x, y = F['to_xy'](c, l); xs.append(x); ys.append(y)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    Wd, Hd = int((x1-x0)*scale), int((y1-y0)*scale)
    def p(x, y): return int((x-x0)*scale), int((y1-y)*scale)
    img = np.full((Hd, Wd, 3), 245, np.uint8)
    # background from raster
    gx, gy = np.meshgrid(np.linspace(x0, x1, Wd), np.linspace(y1, y0, Hd))
    road = world.sample(W['road'], gx, gy); bh = world.sample(W['bh'], gx, gy); can = world.sample(W['can'], gx, gy)
    img[can > 0] = (200, 230, 200); img[road > 0] = (215, 215, 215); img[bh > 0] = (200, 205, 235)
    for tid, x, y, cr in W['trees']:
        if tid and tid.startswith('R02-a'):
            cv2.circle(img, p(x, y), int(cr*scale), (120, 170, 120), 1)
            cv2.putText(img, tid[-3:], (p(x, y)[0]+4, p(x, y)[1]-4), 0, 0.4, (90, 140, 90), 1)
    for _, t in T.iterrows():
        x, y = world.xy(t.lon, t.lat); col = (0, 110, 0) if t.n_photos > 1 else (0, 150, 220)
        cv2.circle(img, p(x, y), 7, col, -1)
        cv2.putText(img, t['name'][5:], (p(x, y)[0]+(10 if t.side == 'west' else -40), p(x, y)[1]+4), 0, 0.45, (20, 20, 20), 1)
    for _, r in P.iterrows():
        x, y = world.xy(r.lon, r.lat); q = p(x, y)
        h = math.radians(r.heading_deg); e = (int(q[0]+28*math.sin(h)), int(q[1]-28*math.cos(h)))
        cv2.arrowedLine(img, q, e, (200, 0, 0), 2, tipLength=0.35); cv2.circle(img, q, 6, (200, 0, 0), -1)
        cv2.putText(img, r.photo.replace('R02A_', ''), (q[0]+(-50 if r.from_centre_m >= 0 else 10), q[1]-8), 0, 0.5, (200, 0, 0), 2)
    lines = [('Road R02-a, north at top', (20, 20, 20)), ('Blue: photo spot, arrow = photo centre', (200, 0, 0)),
             ('Green dot: tree in 2+ photos', (0, 110, 0)), ('Orange dot: tree in 1 photo only', (0, 150, 220)),
             ('Ring: crown in the twin tree plan', (90, 140, 90)), ('W01 = R02A-W01 (west side, from north)', (20, 20, 20))]
    leg = np.full((24*len(lines)+12, Wd, 3), 255, np.uint8)
    for i, (txt, col) in enumerate(lines): cv2.putText(leg, txt, (10, 22+24*i), 0, 0.55, col, 1)
    cv2.imwrite(f'{out}/road_map.png', np.vstack([leg, img]))
if __name__ == '__main__': main(sys.argv[1])
