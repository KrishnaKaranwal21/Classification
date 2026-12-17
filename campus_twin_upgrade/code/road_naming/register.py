"""Find each panorama's compass heading (and a small position fix) by matching what it sees
(road far away, buildings, tree canopy, per 1° of azimuth) with the twin's map."""
import os
RD = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.environ.get('PHOTOS_DIR', os.path.join(RD, '..', '..', '..', 'photos'))
GEOJSON = os.environ.get('TWIN_GEOJSON', os.path.join(RD, '..', '..', 'results_2026-12-17', 'twin_layer', 'scene_classification.geojson'))
import numpy as np, pickle, sys, json, math
sys.path.insert(0, RD); import world
H, W = 2048, 4096
W_ = pickle.load(open(RD + '/world.pkl', 'rb'))
def observed(cm):
    el = 90 - (np.arange(H)+0.5)/H*180
    def frac(classes, lo, hi):
        b = (el > lo) & (el < hi)
        f = np.isin(cm[b], classes).mean(0)
        bins = (np.arange(W)*360)//W                # 1° bins, bin i = az -180+i .. -179+i
        return np.bincount(bins, f, 360)/np.bincount(bins, None, 360)
    return dict(road=frac((7, 8), -6, -1.5), bld=frac((9, 10), 2, 25), tree=frac((2, 3), 5, 40))
D = np.arange(1.0, 90, 0.5)
def predicted(x, y):
    b = np.radians(np.arange(360) + 0.5)          # bearing bins 0..359
    X = x + np.sin(b)[:, None]*D; Y = y + np.cos(b)[:, None]*D
    road = world.sample(W_['road'], X, Y); bh = world.sample(W_['bh'], X, Y); can = world.sample(W_['can'], X, Y)
    far = (D >= 19) & (D <= 70)
    p_road = road[:, far].mean(1)
    p_bld = np.zeros(360); p_tree = np.zeros(360)
    for i in range(360):
        hb = np.flatnonzero(bh[i] > 0)
        hc = np.flatnonzero(can[i, D <= 35] > 0)
        dc = D[hc[0]] if len(hc) else 1e9
        if len(hb):
            d = D[hb[0]]; top = math.degrees(math.atan((bh[i, hb[0]]-2)/d))
            p_bld[i] = np.clip((min(top, 25)-2)/23, 0, 1) * (0.4 if dc < d else 1.0)
        if len(hc):
            top = math.degrees(math.atan(6/dc)); p_tree[i] = np.clip((min(top, 40)-5)/35, 0, 1)
    return dict(road=p_road, bld=p_bld, tree=p_tree)
def zs(a):
    a = a - a.mean(); n = np.linalg.norm(a); return a/n if n > 0 else a
def score(obs, pred, wts=dict(road=1.0, bld=1.0, tree=0.6)):
    # circular cross-correlation: heading h means pano az a sits at bearing h + a
    # obs bin i <-> az = i-180 ; bearing = (h + i - 180) mod 360
    tot = np.zeros(360)
    for k, w in wts.items():
        o = zs(obs[k]); p = zs(pred[k])
        idx = (np.arange(360)[:, None] + np.arange(360)[None, :] - 180) % 360   # [h, i] -> bearing
        tot += w * (p[idx] * o[None, :]).sum(1)
    return tot
def register(cm, x0, y0, axis_deg, along=15, lat=4):
    obs = observed(cm)
    ux, uy = math.sin(math.radians(axis_deg)), math.cos(math.radians(axis_deg))
    best = []
    for s in np.arange(-along, along+0.1, 2.5):
        for t in np.arange(-lat, lat+0.1, 2.0):
            x = x0 + ux*s + uy*t; y = y0 + uy*s - ux*t
            sc = score(obs, predicted(x, y))
            h = int(sc.argmax()); best.append((sc[h], h, s, t, x, y, sc))
    best.sort(key=lambda r: -r[0])
    return best
