"""R02-a one tree list, version 3.
1. Facing direction of each photo: heading differences between photos from shared far-away
   features (relrot.pkl), tied to the compass by the road direction seen in each photo and the
   twin map (roads, buildings, canopy).
2. Position: walk photos by photo time along the road, T photos at their twin tree, then a
   small fix against the twin map.
3. Trees: each counted tree goes to the ground by its direction and distance; detections of
   the same tree from different photos are merged (one photo can give a tree only once)."""
import os
RD = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.environ.get('PHOTOS_DIR', os.path.join(RD, '..', '..', '..', 'photos'))
GEOJSON = os.environ.get('TWIN_GEOJSON', os.path.join(RD, '..', '..', 'results_2026-12-17', 'twin_layer', 'scene_classification.geojson'))
import sys, os, json, math, pickle, argparse, numpy as np, pandas as pd
sys.path.insert(0, RD); import world, axis, register, road_trees as rt

def circmean(a, w=None, period=360.0):
    a = np.radians(np.asarray(a)*360.0/period); w = np.ones(len(a)) if w is None else np.asarray(w)
    return (math.degrees(math.atan2((w*np.sin(a)).sum(), (w*np.cos(a)).sum()))*period/360.0) % period
def wrap(a): return (a+180) % 360 - 180

def rel_headings(names, pairs, min_support=10):
    E = [(p['a'], p['b'], p['psi'], p['support']-p['second']) for p in pairs
         if p['a'] in names and p['b'] in names and p['support'] >= min_support and p['support'] >= 2*p['second']]
    E.sort(key=lambda e: -e[3]); comp = {n: n for n in names}
    def find(n):
        while comp[n] != n: n = comp[n]
        return n
    adj = {n: [] for n in names}
    for a, b, psi, w in E:
        adj[a].append((b, psi, w)); adj[b].append((a, -psi, w))
    r = {}; groups = []
    for n in names:
        if n in r: continue
        r[n] = 0.0; q = [n]; g = [n]
        while q:   # max-spanning BFS (edges sorted by weight already per node)
            u = q.pop(0)
            for v, psi, w in sorted(adj[u], key=lambda e: -e[2]):
                if v not in r: r[v] = r[u]+psi; q.append(v); g.append(v)
        groups.append(g)
    for it in range(20):   # refine with all edges
        for n in names:
            if not adj[n] or n == groups[[n in g for g in groups].index(True)][0]: continue
            r[n] = circmean([r[v]-psi for v, psi, w in adj[n]], [w for v, psi, w in adj[n]])
    resid = {n: [round(wrap(r[v]-psi-r[n]), 1) for v, psi, w in adj[n]] for n in names}
    return r, groups, resid

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=['runs/r02a', 'runs/v2c_five'])
    ap.add_argument('--photos', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--south', nargs='*', default=[], help='photo=az : known pano az of R02A going south (confirmed views)')
    ap.add_argument('--cp1', type=float, default=None, help='fix where P1 stands (m from north end)')
    ap.add_argument('--lat-max', type=float, default=12.0)
    ap.add_argument('--c-margin', type=float, default=2.0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    KNOWN = {k: float(v) for k, v in (x.split('=') for x in a.south)}
    global LATMAX, CMARGIN; LATMAX, CMARGIN = a.lat_max, a.c_margin
    F = rt.road_frame(); B = F['bearing']; L = F['L']
    photos = {P['photo']: P for P in rt.load_photos(a.runs, a.photos)}
    names = list(photos)
    twin = {}
    for tid, x, y, cr in F['trees']:
        c, l = F['to_road'](x, y)
        if -15 < c < L+15 and abs(l) < 25: twin[tid] = dict(id=tid, c=c, l=l, cr=cr)
    # --- prior positions
    walk = sorted([n for n in names if not photos[n]['meta'].get('tree_id') and not n.endswith('Front')], key=lambda n: rt.photo_time(n))
    for n, P in photos.items():
        P['t'] = rt.photo_time(n); P['obs'] = register.observed(P['cm']); P['mc'] = {}
        tid = P['meta'].get('tree_id'); P['anchor'] = twin.get(tid)
    def mscore(P, c, l, south):
        k = (int(round(c)), int(round(l)))
        if k not in P['mc']:
            x, y = F['to_xy'](*k); P['mc'][k] = register.score(P['obs'], register.predicted(x, y))
        return float(P['mc'][k][int(round(B-south)) % 360])
    def prior(cp1):
        pos = {}
        back = next((n for n in walk if n.endswith('Back')), None)
        t0 = photos[walk[0]]['t']; t1 = photos[back]['t'] if back else photos[walk[-1]]['t']
        v = (L-cp1)/max((t1-t0).total_seconds(), 1)
        for n in names:
            P = photos[n]
            if n in walk: pos[n] = (cp1 + v*(P['t']-t0).total_seconds(), 0.0)
            elif n.endswith('Front'): pos[n] = (0.0, 0.0)
            else: pos[n] = (P['anchor']['c'], 0.6*P['anchor']['l']) if P['anchor'] else rt.road_frame and (0.0, 0.0)
        return pos
    # --- headings
    pairs = pickle.load(open(RD + '/relrot.pkl', 'rb'))
    r, groups, resid = rel_headings(names, pairs)
    cp1 = 12.0
    def solve_abs(pos):
        south = {}
        for g in groups:
            kn = [n for n in g if n in KNOWN]
            if kn:
                G = circmean([B - r[n] - KNOWN[n] for n in kn])
                for n in g: south[n] = wrap(B - G - r[n])
                continue
            # g_abs: heading = G + r ; road direction in photo: south = B - G - r ; fit phi gives south mod 180
            G0 = circmean([B - r[n] - photos[n]['fit']['phi'] for n in g], [max(0.02, 0.2-photos[n]['fit']['resid']) for n in g], 180.0)
            best = None
            for G in (G0, G0+180):
                s = sum(mscore(photos[n], *pos[n], wrap(B-G-r[n])) for n in g)
                if best is None or s > best[0]: best = (s, G)
            for n in g: south[n] = wrap(B - best[1] - r[n])
        return south
    # choose cp1 (where P1 is) by the twin map with the headings found
    best = None
    for cp in ([a.cp1] if a.cp1 is not None else np.arange(0, 45.1, 2.5)):
        pos = prior(cp); south = solve_abs(pos)
        s = sum(mscore(photos[n], *pos[n], south[n]) for n in walk)
        if best is None or s > best[0]: best = (s, cp, pos, south)
    _, cp1, pos, south = best
    # small per-photo fix against the twin map
    final = {}
    for n in names:
        c0, l0 = pos[n]; rng_c = 5 if n in walk else 4
        cand = [(mscore(photos[n], c0+dc, l0+dl, south[n]) - 0.03*abs(dc) - 0.03*abs(dl), c0+dc, l0+dl)
                for dc in np.arange(-rng_c, rng_c+0.1, 1) for dl in (-4, -2, 0, 2, 4)]
        s, c, l = max(cand); final[n] = (c, l, s)
    # --- trees to the ground
    dets = []
    for n in names:
        P = photos[n]; c0, l0, _ = final[n]
        for t in rt.photo_trees(P['trees'], south[n]):
            dets.append(dict(photo=n, **t, c=c0+t['dc'], l=l0+t['dl'], cam=(c0, l0), cam_sig=1.5 if n.endswith(('Front', 'Back')) else 3.0))
    # same tree found twice in one photo (duplicate boxes): keep one
    keep = []
    for dt in sorted(dets, key=lambda x: -(x['height_m'] or 0)):
        dup = next((k for k in keep if k['photo'] == dt['photo'] and abs(wrap(k['az']-dt['az'])) < 3 and abs(k['d']-dt['d']) < 2.5), None)
        if dup: dup.setdefault('dups', []).append(dt['tree_id'])
        else: keep.append(dt)
    dets = keep
    trees, dets = cluster(dets, L, twin)
    write(a.out, F, photos, names, south, final, groups, resid, r, trees, dets, cp1)

def cov(dt, cam_sig=3.0):
    """Position uncertainty of a detection: long along its ray (distance is rough), narrow across it."""
    d = dt['d']; u = np.array([dt['dc'], dt['dl']])/max(d, 1e-6); v = np.array([-u[1], u[0]])
    sr, st = 1.0 + 0.30*d, 0.8 + 0.06*d
    C = sr**2*np.outer(u, u) + st**2*np.outer(v, v)
    C[0, 0] += cam_sig**2; C[1, 1] += 1.0
    return C
def mdist(A, B):
    dv = np.array([A['c']-B['c'], A['l']-B['l']]); C = A['C'] + B['C']
    return float(dv @ np.linalg.solve(C, dv))
def cluster(dets, L, twin, chi=5.99):
    for dt in dets: dt['C'] = cov(dt, dt.get('cam_sig', 3.0))
    edges = []
    for i in range(len(dets)):
        for j in range(i+1, len(dets)):
            A, Bd = dets[i], dets[j]
            if A['photo'] == Bd['photo'] or A['l']*Bd['l'] <= 0: continue
            if A['type'] != Bd['type'] and 'palm' in (A['type'], Bd['type']): continue
            m = mdist(A, Bd)
            if m < chi: edges.append((m, i, j))
    edges.sort(); par = list(range(len(dets))); mem = {i: {dets[i]['photo']} for i in range(len(dets))}
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for s, i, j in edges:
        a, b = f(i), f(j)
        if a == b or mem[a] & mem[b]: continue
        A = [k for k in range(len(dets)) if f(k) == a]; Bm = [k for k in range(len(dets)) if f(k) == b]
        if any(mdist(dets[x], dets[y]) > 2*chi for x in A for y in Bm): continue
        par[b] = a; mem[a] |= mem.pop(b)
        for k in A + Bm: dets[k]['link'] = max(dets[k].get('link', 0), s)
    groups = {}
    for i in range(len(dets)): groups.setdefault(f(i), []).append(dets[i])
    trees = []
    for D in groups.values():
        Wi = [np.linalg.inv(d['C']) for d in D]; Ws = sum(Wi)
        c, l = np.linalg.solve(Ws, sum(W_ @ np.array([d['c'], d['l']]) for W_, d in zip(Wi, D))); c, l = float(c), float(l)
        if not (-CMARGIN <= c <= L+CMARGIN) or abs(l) > LATMAX:
            for d in D: d['name'] = 'left out: on another road or set back'
            continue
        trees.append(dict(c=c, l=l, dets=D))
    trees.sort(key=lambda t: t['c']); nW = nE = 0
    for t in trees:
        if t['l'] > 0: nW += 1; t['name'] = f'R02A-W{nW:02d}'; t['side'] = 'west'
        else: nE += 1; t['name'] = f'R02A-E{nE:02d}'; t['side'] = 'east'
        for d in t['dets']: d['name'] = t['name']
        cand = sorted((math.hypot(w['c']-t['c'], w['l']-t['l']), k) for k, w in twin.items() if w['l']*t['l'] > 0 and k.startswith('R02-a'))
        t['twin'] = cand[0] if cand and cand[0][0] < max(4.0, twin[cand[0][1]]['cr']) else None
    by = {}
    for t in trees:
        if t['twin']: by.setdefault(t['twin'][1], []).append(t)
    for k, ts in by.items():
        ts.sort(key=lambda t: (-len(t['dets']), t['twin'][0]))
        for t in ts[1:]: t['twin'] = None
    return trees, dets

def write(out, F, photos, names, south, final, groups, resid, r, trees, dets, cp1):
    rows = []
    for n in sorted(names, key=lambda n: final[n][0]):
        c, l, s = final[n]; x, y = F['to_xy'](c, l); lon, lat = world.lonlat(x, y)
        g = next(i for i, gg in enumerate(groups) if n in gg)
        rows.append(dict(photo=n, chainage_m=round(c, 1), from_centre_m=round(l, 1), heading_deg=round((F['bearing']-south[n]) % 360, 1),
                         road_south_at_pano_az=round(south[n], 1), linked_group=g, heading_check_deg=' '.join(map(str, resid[n])),
                         map_score=round(s, 2), lon=round(lon, 7), lat=round(lat, 7)))
    pd.DataFrame(rows).to_csv(f'{out}/photo_placement.csv', index=False)
    T = []
    for t in trees:
        x, y = F['to_xy'](t['c'], t['l']); lon, lat = world.lonlat(x, y)
        ph = sorted({d['photo'] for d in t['dets']}); hs = [d['height_m'] for d in t['dets'] if d['height_m']]
        conf = 'seen in %d photos' % len(ph) if len(ph) > 1 else 'one photo only'
        T.append(dict(name=t['name'], side=t['side'], from_north_end_m=round(t['c'], 1), from_centre_m=round(abs(t['l']), 1),
                      n_photos=len(ph), photos=' '.join(ph), confidence=conf,
                      ids_in_photos=' '.join(f"{d['photo']}:{'+'.join([d['tree_id']]+d.get('dups', []))}" for d in sorted(t['dets'], key=lambda d: d['photo'])),
                      type='palm' if sum(d['type'] == 'palm' for d in t['dets'])*2 > len(t['dets']) else 'tree',
                      height_m=round(float(np.median(hs)), 1) if hs else '', twin_tree=t['twin'][1] if t['twin'] else '',
                      lon=round(lon, 7), lat=round(lat, 7)))
    pd.DataFrame(T).to_csv(f'{out}/road_trees.csv', index=False)
    D = pd.DataFrame([dict(photo=d['photo'], tree_id_in_photo='+'.join([d['tree_id']]+d.get('dups', [])), road_tree=d['name'], azimuth_deg=round(d['az'], 1), dist_m=round(d['d'], 1),
                           from_north_end_m=round(d['c'], 1), from_centre_m=round(d['l'], 1), pano_x=d['pano_x'], pano_y=d['pano_y']) for d in dets]).sort_values(['photo', 'tree_id_in_photo'])
    D.to_csv(f'{out}/detections.csv', index=False)
    print('P1 at', cp1); print(pd.DataFrame(rows).drop(columns=['lon', 'lat']).to_string())
    print(pd.DataFrame(T).drop(columns=['lon', 'lat', 'ids_in_photos']).to_string())
    print('detections', len(D), 'trees', len(T))
if __name__ == '__main__': main()
