"""Relative heading between photos from far-away matched features (rotation only)."""
import os
RD = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.environ.get('PHOTOS_DIR', os.path.join(RD, '..', '..', '..', 'photos'))
GEOJSON = os.environ.get('TWIN_GEOJSON', os.path.join(RD, '..', '..', 'results_2026-12-17', 'twin_layer', 'scene_classification.geojson'))
import sys, os, pickle, math, itertools, numpy as np, cv2
sys.path.insert(0, RD); import relpose as R, persp
CACHE = RD + '/feats'
def get(p):
    os.makedirs(CACHE, exist_ok=True); f = f'{CACHE}/{p}.pkl'
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
    im = cv2.imread(f'{PHOTOS}/{p}.jpg', cv2.IMREAD_GRAYSCALE); F = persp.feats(im)
    pickle.dump(F, open(f, 'wb')); return F
def rot(a, b, tol=2.5):
    pa, pb = R.match(get(a), get(b), 0.8); xa, xb = R.bearing(pa), R.bearing(pb)
    best = []
    for psi in np.arange(-180, 180, 0.5):
        xbA = xb @ R.Rz(math.radians(psi)); d = np.degrees(np.arccos(np.clip((xa*xbA).sum(1), -1, 1)))
        best.append(((d < tol).sum(), psi))
    best.sort(reverse=True)
    second = next((n for n, p in best if abs(((p-best[0][1]+180) % 360)-180) > 10), 0)
    return dict(a=a, b=b, matches=len(pa), support=int(best[0][0]), psi=float(best[0][1]), second=int(second))
if __name__ == '__main__':
    ps = sys.argv[1:]
    res = [rot(a, b) for a, b in itertools.combinations(ps, 2)]
    pickle.dump(res, open(RD + '/relrot.pkl', 'wb'))
    for r in sorted(res, key=lambda r: -r['support']): print(r)
