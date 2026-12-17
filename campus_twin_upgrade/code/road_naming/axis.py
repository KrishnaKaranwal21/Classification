"""Road axis in a panorama from the road edges: a straight edge at lateral distance w shows as
tan(depression) = (CAM_H/w)*|sin(az - phi)|. Fit phi (road direction, mod 180) and w left/right."""
import numpy as np, math
H, W = 2048, 4096; CAM_H = 2.0
PAVED = (7, 8); OCCL = (12, 13, 19, 18, 14)   # vehicle, person, cone, other, pole: look through
def edge_profile(cm, start_el=-55):
    el = 90 - (np.arange(H)+0.5)/H*180
    r0 = int((90-start_el)/180*H)
    ok = np.isin(cm, PAVED+OCCL)
    e = np.full(W, np.nan)
    for u in range(0, W, 4):
        col = ok[:r0, u][::-1]               # from start_el upwards
        if not col[0]: continue
        bad = np.flatnonzero(~col)
        # first run of >= 6 non-paved pixels
        k = None
        for i in bad:
            if i+6 <= len(col) and not col[i:i+6].any(): k = i; break
        if k is None: continue
        e[u] = el[r0-1-k]
    return e
def fit(e, cam_h=CAM_H):
    u = np.flatnonzero(np.isfinite(e)); az = np.radians((u+0.5)/W*360-180); t = np.tan(np.radians(-e[u]))
    t = np.clip(t, 0, 3)
    best = None
    for phi in np.radians(np.arange(0, 180, 0.5)):
        s = np.sin(az-phi); L = s > 0.25; R = s < -0.25
        res = 0; ks = []
        for m in (L, R):
            if m.sum() < 20: res += 1e3; ks.append(np.nan); continue
            a = np.abs(s[m]); k = np.median(t[m]/a)
            r = np.abs(t[m]-k*a); res += np.mean(np.minimum(r, 0.3)); ks.append(k)
        if best is None or res < best[0]: best = (res, math.degrees(phi), ks)
    res, phi, (kL, kR) = best
    return dict(phi=phi, resid=res, wL=cam_h/kL if kL else None, wR=cam_h/kR if kR else None)
