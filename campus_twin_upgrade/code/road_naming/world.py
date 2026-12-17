"""Local raster of the twin around a road: buildings (height), roads, canopy, plus tree points."""
import json, math, numpy as np, cv2
LON0, LAT0 = 77.89687, 29.86356
KX = 111320*math.cos(math.radians(LAT0)); KY = 110574
RES = 0.5; X0, Y0, NX, NY = -200, -250, 800, 1000
def xy(lon, lat): return ((lon-LON0)*KX, (lat-LAT0)*KY)
def lonlat(x, y): return (LON0 + x/KX, LAT0 + y/KY)
def px(x, y): return ((x-X0)/RES, (NY-1)-(y-Y0)/RES)
def rings(geom):
    t, c = geom['type'], geom['coordinates']
    if t == 'Polygon': return [c[0]]
    if t == 'MultiPolygon': return [p[0] for p in c]
    return []
def lines(geom):
    t, c = geom['type'], geom['coordinates']
    if t == 'LineString': return [c]
    if t == 'MultiLineString': return c
    return []
def build(data='twin/data.json', road_w=7.0):
    d = json.load(open(data))
    bh = np.zeros((NY, NX), np.float32); road = np.zeros((NY, NX), np.uint8); can = np.zeros((NY, NX), np.uint8)
    def poly(r): return np.array([px(*xy(*c)) for c in r], np.float32).round().astype(np.int32)
    for f in d['buildings']['features']:
        h = f['properties'].get('height') or 8.0
        for r in rings(f['geometry']):
            m = np.zeros_like(road); cv2.fillPoly(m, [poly(r)], 1); bh[m > 0] = np.maximum(bh[m > 0], h)
    for f in d['canopy']['features']:
        for r in rings(f['geometry']): cv2.fillPoly(can, [poly(r)], 1)
    for key in ('roads', 'routes'):
        for f in d[key]['features']:
            for l in lines(f['geometry']):
                cv2.polylines(road, [poly(l)], False, 1, max(1, int(round(road_w/RES))))
    trees = [(f['properties'].get('tree_id') or f['properties'].get('tid'), *xy(*f['geometry']['coordinates']),
              f['properties'].get('crown_r', 3)) for f in d['trees']['features']]
    route = {f['properties']['section']: [xy(*c) for c in f['geometry']['coordinates']] for f in d['routes']['features']}
    return dict(bh=bh, road=road, can=can, trees=trees, route=route)
def sample(grid, x, y):
    c, r = px(x, y); c = np.clip(np.round(c).astype(int), 0, NX-1); r = np.clip(np.round(r).astype(int), 0, NY-1)
    return grid[r, c]
