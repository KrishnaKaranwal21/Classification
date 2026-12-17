"""One tree list for road R02-a: place every photo on the road, project its counted trees to
the ground, and merge detections of the same tree seen from several photos into one named tree.

Road frame: chainage c (m) from the north end (R02A_Front) going south, and lateral l (m),
positive to the west (right hand when facing south)."""
import os
RD = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.environ.get('PHOTOS_DIR', os.path.join(RD, '..', '..', '..', 'photos'))
GEOJSON = os.environ.get('TWIN_GEOJSON', os.path.join(RD, '..', '..', 'results_2026-12-17', 'twin_layer', 'scene_classification.geojson'))
import sys, json, math, argparse, numpy as np, pandas as pd
sys.path.insert(0, RD); import world, axis, register
CAM_H = 2.0
MAP_W = 5.0
GEO = GEOJSON

def road_frame(section='R02-a'):
    import pickle
    W = pickle.load(open(RD + '/world.pkl', 'rb'))
    (ax, ay), (bx, by) = W['route'][section][0], W['route'][section][-1]
    L = math.hypot(bx-ax, by-ay); ux, uy = (bx-ax)/L, (by-ay)/L
    bearing = math.degrees(math.atan2(ux, uy)) % 360
    def to_road(x, y):
        dx, dy = x-ax, y-ay; c = dx*ux+dy*uy; l = -(dx*(-uy)+dy*ux)   # west positive when heading south
        return c, l
    def to_xy(c, l):
        return ax+ux*c+uy*l, ay+uy*c-ux*l
    return dict(L=L, bearing=bearing, to_road=to_road, to_xy=to_xy, trees=W['trees'])

def tree_dist(r):
    fe = r['foot_el_deg']; d = None
    if pd.notna(fe) and fe < -2.0: d = CAM_H/math.tan(math.radians(-fe))
    e = r['road_edge_dist_m']
    if (d is None or d > 35) and pd.notna(e): d = float(e)
    return d

def photo_trees(trees, south_az):
    """Counted trees in road coordinates relative to the camera."""
    out = []
    for _, r in trees.iterrows():
        if r['counted'] != 1: continue
        d = tree_dist(r)
        if d is None or d > 35: continue
        az = r['foot_az_deg'] if pd.notna(r['foot_az_deg']) else r['azimuth_deg']
        a = math.radians(az - south_az)
        out.append(dict(tree_id=r['tree_id'], type=r['type'], az=float(az), d=float(d),
                        dc=d*math.cos(a), dl=d*math.sin(a),
                        height_m=r['height_m'] if pd.notna(r['height_m']) else None,
                        pano_x=int(r['pano_x']), pano_y=int(r['pano_y'])))
    return out

def match_count(A, B, tc=3.5, tl=3.0):
    """Greedy one-to-one matches between two lists of (c, l) trees on the same side."""
    pairs = []
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            if a['l']*b['l'] <= 0: continue
            dc, dl = abs(a['c']-b['c']), abs(abs(a['l'])-abs(b['l']))
            if dc < tc and dl < tl: pairs.append((dc/tc+dl/tl, i, j))
    pairs.sort(); ui, uj, m = set(), set(), []
    for s, i, j in pairs:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); m.append((i, j, s))
    return m

def load_photos(runs, photos):
    g = json.load(open(GEO)); loc = {f['properties']['scene']: (f['geometry']['coordinates'], f['properties'].get('location', {})) for f in g['features']}
    out = []
    for p in photos:
        run = next(r for r in runs if __import__('os').path.exists(f'{r}/{p}/{p}_class_map.npy'))
        cm = np.load(f'{run}/{p}/{p}_class_map.npy'); fit = axis.fit(axis.edge_profile(cm))
        t = pd.read_csv(f'{run}/{p}/{p}_trees.csv')
        (lon, lat), meta = loc[p]
        out.append(dict(photo=p, run=run, fit=fit, trees=t, lonlat=(lon, lat), meta=meta, cm=cm))
    return out

def place(photos, frame, iters=6, restarts=40, seed=0):
    rng = np.random.default_rng(seed)
    twin = []
    for tid, x, y, cr in frame['trees']:
        c, l = frame['to_road'](x, y)
        if -15 < c < frame['L']+15 and abs(l) < 25: twin.append(dict(id=tid, c=c, l=l, cr=cr))
    for P in photos:
        x, y = world.xy(*P['lonlat']); P['c0'], P['l0'] = frame['to_road'](x, y)
        tid = P['meta'].get('tree_id')
        P['anchor'] = next((t for t in twin if t['id'] == tid), None)
        P['shift_range'] = 6 if P['anchor'] else (12 if P['photo'].endswith(('Front', 'Back')) else 30)
        P['opts'] = []
        import register
        obs = register.observed(P['cm']); mapsc = {}
        for dc in np.arange(-P['shift_range'], P['shift_range']+0.1, 1.0):
            for dl in (-3, 0, 3):
                xx, yy = frame['to_xy'](P['c0']+dc, P['l0']+dl)
                mapsc[(dc, dl)] = register.score(obs, register.predicted(xx, yy))
        for flip in (0, 1):
            south = (P['fit']['phi'] - 180*flip + 180) % 360 - 180
            rel = photo_trees(P['trees'], south)
            for dc in np.arange(-P['shift_range'], P['shift_range']+0.1, 1.0):
                for dl in (-3, 0, 3):
                    h = int(round(frame['bearing'] - south)) % 360
                    P['opts'].append(dict(flip=flip, south=south, dc=dc, dl=dl, rel=rel, map=float(mapsc[(dc, dl)][h])))
    def trees_of(P, o):
        return [dict(c=P['c0']+o['dc']+r['dc'], l=P['l0']+o['dl']+r['dl']) for r in o['rel']]
    def arr(P, o):
        if 'arr' not in o:
            o['arr'] = np.array([[r['dc'], r['dl']] for r in o['rel']]).reshape(-1, 2) + [P['c0']+o['dc'], P['l0']+o['dl']]
        return o['arr']
    def fast(A, B, tc=3.5, tl=3.0):
        if not len(A) or not len(B): return 0
        same = (A[:, None, 1]*B[None, :, 1]) > 0
        ok = same & (np.abs(A[:, None, 0]-B[None, :, 0]) < tc) & (np.abs(np.abs(A[:, None, 1])-np.abs(B[None, :, 1])) < tl)
        return min(ok.any(1).sum(), ok.any(0).sum())
    def local(i, o, cur):
        P = photos[i]; A = trees_of(P, o); s = 0.0; Aa = arr(P, o)
        for j, Q in enumerate(photos):
            if j == i: continue
            s += fast(Aa, arr(Q, cur[j]))
        if P['anchor']:
            a = P['anchor']; cam_c, cam_l = P['c0']+o['dc'], P['l0']+o['dl']
            # the photo is taken at its twin tree: a detected tree within 4 m of the camera should sit on it
            near = [t for t in A if math.hypot(t['c']-cam_c, t['l']-cam_l) < 6]
            if any(abs(t['c']-a['c']) < 4 and t['l']*a['l'] > 0 for t in near): s += 2
            s -= 0.05*math.hypot(cam_c-a['c'], cam_l-a['l'])
        s += MAP_W*o['map']
        s -= 0.02*abs(o['dc']) + 0.05*abs(o['dl'])
        return s
    best = None
    for r in range(restarts):
        cur = [P['opts'][rng.integers(len(P['opts']))] if r else min(P['opts'], key=lambda o: abs(o['dc'])+abs(o['dl'])+o['flip'] * 0) for P in photos]
        for it in range(iters):
            changed = False
            for i in rng.permutation(len(photos)):
                sc = [local(i, o, cur) for o in photos[i]['opts']]
                k = int(np.argmax(sc))
                if photos[i]['opts'][k] is not cur[i]: cur[i] = photos[i]['opts'][k]; changed = True
            if not changed: break
        tot = sum(local(i, cur[i], cur) for i in range(len(photos)))
        if best is None or tot > best[0]: best = (tot, list(cur))
    tot, cur = best
    for i, P in enumerate(photos):
        P['place'] = cur[i]
        # how much better is this flip than the other one (margin), given the others
        other = [local(i, o, cur) for o in P['opts'] if o['flip'] != cur[i]['flip']]
        P['flip_margin'] = local(i, cur[i], cur) - max(other)
        P['support'] = sum(len(match_count(trees_of(P, cur[i]), trees_of(Q, cur[j]))) for j, Q in enumerate(photos) if j != i)
    return tot, twin

def cluster(photos, frame, twin, tc=3.5, tl=3.0):
    dets = []
    for i, P in enumerate(photos):
        o = P['place']
        for r in o['rel']:
            dets.append(dict(photo=P['photo'], pi=i, **r, c=P['c0']+o['dc']+r['dc'], l=P['l0']+o['dl']+r['dl']))
    edges = []
    for a in range(len(dets)):
        for b in range(a+1, len(dets)):
            A, B = dets[a], dets[b]
            if A['pi'] == B['pi'] or A['l']*B['l'] <= 0: continue
            dc, dl = abs(A['c']-B['c']), abs(abs(A['l'])-abs(B['l']))
            if dc < tc and dl < tl: edges.append((dc/tc+dl/tl, a, b))
    edges.sort(); parent = list(range(len(dets))); members = {i: {dets[i]['pi']} for i in range(len(dets))}
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for s, a, b in edges:
        ra, rb = find(a), find(b)
        if ra == rb or members[ra] & members[rb]: continue
        parent[rb] = ra; members[ra] |= members.pop(rb)
    groups = {}
    for i in range(len(dets)): groups.setdefault(find(i), []).append(i)
    trees = []
    for g in groups.values():
        D = [dets[i] for i in g]
        c = float(np.mean([d['c'] for d in D])); l = float(np.mean([d['l'] for d in D]))
        if not (-8 <= c <= frame['L']+8) or abs(l) > 22: 
            for d in D: d['name'] = 'off this road'
            continue
        trees.append(dict(c=c, l=l, dets=D))
    trees.sort(key=lambda t: t['c'])
    nW = nE = 0
    for t in trees:
        side = 'W' if t['l'] > 0 else 'E'
        if side == 'W': nW += 1; n = nW
        else: nE += 1; n = nE
        t['name'] = f'R02A-{side}{n:02d}'; t['side'] = 'west' if side == 'W' else 'east'
        for d in t['dets']: d['name'] = t['name']
        cand = [(math.hypot(w['c']-t['c'], w['l']-t['l']), w['id']) for w in twin if w['l']*t['l'] > 0]
        cand = [c for c in cand if c[0] < 5]
        t['twin_id'] = min(cand)[1] if cand else ''
        t['twin_dist'] = round(min(cand)[0], 1) if cand else None
    # a twin tree should map to one tree: keep the nearest
    by = {}
    for t in trees:
        if t['twin_id']: by.setdefault(t['twin_id'], []).append(t)
    for k, ts in by.items():
        ts.sort(key=lambda t: t['twin_dist'])
        for t in ts[1:]: t['twin_id'] = ''; t['twin_dist'] = None
    return trees, dets

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=['runs/r02a', 'runs/v2c_five'])
    ap.add_argument('--photos', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import os, cv2; os.makedirs(a.out, exist_ok=True)
    frame = road_frame(); photos = load_photos(a.runs, a.photos)
    tot, twin, cp1 = place2(photos, frame); print('P1 placed at chainage', cp1)
    trees, dets = cluster(photos, frame, twin)
    # photo placements
    rows = []
    for P in photos:
        o = P['place']; c, l = P['c0']+o['dc'], P['l0']+o['dl']; x, y = frame['to_xy'](c, l); lon, lat = world.lonlat(x, y)
        rows.append(dict(photo=P['photo'], chainage_m=round(c, 1), lateral_m=round(l, 1), 
                         south_at_pano_az=round(o['south'], 1), heading_deg=round((frame['bearing']-o['south']) % 360, 1),
                         matched_trees=P['support'], flip_margin=round(P['flip_margin'], 2),
                         road_fit_resid=round(P['fit']['resid'], 3), map_score=round(o['map'], 2), lon=round(lon, 7), lat=round(lat, 7)))
    pd.DataFrame(rows).to_csv(f'{a.out}/photo_placement.csv', index=False)
    trows = []
    for t in trees:
        x, y = frame['to_xy'](t['c'], t['l']); lon, lat = world.lonlat(x, y)
        ph = sorted({d['photo'] for d in t['dets']})
        hs = [d['height_m'] for d in t['dets'] if d['height_m']]
        trows.append(dict(name=t['name'], side=t['side'], chainage_m=round(t['c'], 1), from_centre_m=round(abs(t['l']), 1),
                          n_photos=len(ph), photos=' '.join(ph),
                          ids_in_photos=' '.join(f"{d['photo']}:{d['tree_id']}" for d in sorted(t['dets'], key=lambda d: d['photo'])),
                          type='palm' if sum(d['type'] == 'palm' for d in t['dets']) > len(t['dets'])/2 else 'tree',
                          height_m=round(float(np.median(hs)), 1) if hs else '',
                          spread_m=round(float(max(np.ptp([d['c'] for d in t['dets']]), np.ptp([abs(d['l']) for d in t['dets']]))), 1) if len(t['dets']) > 1 else '',
                          twin_tree=t['twin_id'], lon=round(lon, 7), lat=round(lat, 7)))
    T = pd.DataFrame(trows); T.to_csv(f'{a.out}/road_trees.csv', index=False)
    D = pd.DataFrame([dict(photo=d['photo'], tree_id_in_photo=d['tree_id'], road_tree=d['name'], azimuth_deg=round(d['az'], 1),
                           dist_m=round(d['d'], 1), chainage_m=round(d['c'], 1), lateral_m=round(d['l'], 1), pano_x=d['pano_x'], pano_y=d['pano_y'])
                      for d in dets]).sort_values(['photo', 'tree_id_in_photo'])
    D.to_csv(f'{a.out}/detections.csv', index=False)
    json.dump(dict(total=tot), open(f'{a.out}/run.json', 'w'))
    print(pd.DataFrame(rows).to_string()); print(T.drop(columns=['lon', 'lat', 'ids_in_photos']).to_string())
    print('detections', len(D), 'trees', len(T), 'off road', (D.road_tree == 'off this road').sum())

def photo_time(p):
    from PIL import Image
    import datetime
    s = Image.open(f'{PHOTOS}/{p}.jpg').getexif().get_ifd(0x8769).get(36867)
    return datetime.datetime.strptime(s, '%Y:%m:%d %H:%M:%S')

def place2(photos, frame, iters=6, restarts=6, seed=0):
    """Walk photos (P1..P5, Back) were taken on one walk: their spacing follows the photo times.
    One unknown, where P1 is, places them all (each may still move 5 m). Front and Back sit at the
    road ends; T photos at their twin tree. Score = trees agreeing across photos + match with the
    twin map (roads, buildings, canopy) + small cost for moving."""
    rng = np.random.default_rng(seed)
    twin = []
    for tid, x, y, cr in frame['trees']:
        c, l = frame['to_road'](x, y)
        if -15 < c < frame['L']+15 and abs(l) < 25: twin.append(dict(id=tid, c=c, l=l, cr=cr))
    walk = [P for P in photos if not P['meta'].get('tree_id') and not P['photo'].endswith('Front')]
    for P in photos:
        P['time'] = photo_time(P['photo'])
        x, y = world.xy(*P['lonlat']); P['geo_c'], P['l0'] = frame['to_road'](x, y)
        tid = P['meta'].get('tree_id')
        P['anchor'] = next((t for t in twin if t['id'] == tid), None)
        if P['photo'].endswith(('Front', 'Back')): P['l0'] = 0.0
        if not P['anchor']: P['l0'] = 0.0
        P['rng'] = 6 if P['anchor'] else 5
        P['obs'] = register.observed(P['cm']); P['mapc'] = {}
        P['rel'] = {f: photo_trees(P['trees'], (P['fit']['phi'] - 180*f + 180) % 360 - 180) for f in (0, 1)}
    back = next((P for P in photos if P['photo'].endswith('Back')), None)
    p1 = min(walk, key=lambda P: P['time']) if walk else None
    def set_c0(cp1):
        for P in photos:
            if P in walk:
                t_end = (back['time'] if back else max(Q['time'] for Q in walk))
                c_end = frame['L'] if back else cp1 + 80
                span = (t_end - p1['time']).total_seconds() or 1
                P['c0'] = cp1 + (c_end - cp1) * (P['time'] - p1['time']).total_seconds() / span
            elif P['photo'].endswith('Front'): P['c0'] = 0.0
            else: P['c0'] = P['anchor']['c'] if P['anchor'] else P['geo_c']
    def mapscore(P, c, l, south):
        key = (int(round(c)), int(round(l)))
        if key not in P['mapc']:
            xx, yy = frame['to_xy'](*key); P['mapc'][key] = register.score(P['obs'], register.predicted(xx, yy))
        return float(P['mapc'][key][int(round(frame['bearing'] - south)) % 360])
    def opts(P):
        out = []
        for f in (0, 1):
            south = (P['fit']['phi'] - 180*f + 180) % 360 - 180
            for dc in np.arange(-P['rng'], P['rng']+0.1, 1.0):
                for dl in (-3, 0, 3):
                    c, l = P['c0']+dc, P['l0']+dl
                    A = np.array([[r['dc'], r['dl']] for r in P['rel'][f]]).reshape(-1, 2) + [c, l]
                    out.append(dict(flip=f, south=south, dc=dc, dl=dl, c=c, l=l, rel=P['rel'][f], arr=A, map=mapscore(P, c, l, south)))
        return out
    def fast(A, B, tc=3.5, tl=3.0):
        if not len(A) or not len(B): return 0
        same = (A[:, None, 1]*B[None, :, 1]) > 0
        ok = same & (np.abs(A[:, None, 0]-B[None, :, 0]) < tc) & (np.abs(np.abs(A[:, None, 1])-np.abs(B[None, :, 1])) < tl)
        return min(ok.any(1).sum(), ok.any(0).sum())
    def local(i, o, cur):
        P = photos[i]; s = 0.0
        for j in range(len(photos)):
            if j != i: s += 0.5*fast(o['arr'], cur[j]['arr'])      # each pair counted from both sides
        if P['anchor']:
            a = P['anchor']
            near = [r for r in o['rel'] if r['d'] < 6]
            if any(abs(o['c']+r['dc']-a['c']) < 4 and (o['l']+r['dl'])*a['l'] > 0 for r in near): s += 2
        s += MAP_W*o['map'] - 0.05*abs(o['dc']) - 0.05*abs(o['dl'])
        return s
    best = None
    lo = 0.0; hi = 70.0
    for cp1 in (np.arange(lo, hi+0.1, 2.5) if walk else [0]):
        set_c0(cp1); O = [opts(P) for P in photos]
        for r in range(restarts):
            cur = [max(O[i], key=lambda o: o['map'] - 0.01*abs(o['dc'])) if r == 0 else O[i][rng.integers(len(O[i]))] for i in range(len(photos))]
            for it in range(iters):
                changed = False
                for i in rng.permutation(len(photos)):
                    k = int(np.argmax([local(i, o, cur) for o in O[i]]))
                    if O[i][k] is not cur[i]: cur[i] = O[i][k]; changed = True
                if not changed: break
            tot = sum(local(i, cur[i], cur) for i in range(len(photos)))
            if best is None or tot > best[0]: best = (tot, cp1, list(cur), O)
    tot, cp1, cur, O = best
    set_c0(cp1)
    for i, P in enumerate(photos):
        P['place'] = cur[i]; P['c0'] = 0.0; P['l0'] = 0.0
        cur[i]['dc_abs'] = cur[i]['c']
        other = [local(i, o, cur) for o in O[i] if o['flip'] != cur[i]['flip']]
        P['flip_margin'] = local(i, cur[i], cur) - max(other)
        P['support'] = int(sum(fast(cur[i]['arr'], cur[j]['arr']) for j in range(len(photos)) if j != i))
    # store placements as absolute (c0 = 0) so cluster() and main() use o['dc'] = c, o['dl'] = l
    for P in photos:
        o = P['place']; o['dc'], o['dl'] = o['c'], o['l']
    return tot, twin, cp1

if __name__ == '__main__': main()
