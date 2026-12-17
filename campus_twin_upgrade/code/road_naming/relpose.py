"""Relative yaw and direction of travel between two upright 360° photos from SIFT matches.
Bearing vectors: x east-ish of pano frame: az measured clockwise from pano centre, el up."""
import os
RD = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.environ.get('PHOTOS_DIR', os.path.join(RD, '..', '..', '..', 'photos'))
GEOJSON = os.environ.get('TWIN_GEOJSON', os.path.join(RD, '..', '..', 'results_2026-12-17', 'twin_layer', 'scene_classification.geojson'))
import cv2, numpy as np, math
W, H = 4096, 2048
def load(p):
    im = cv2.imread(f'{PHOTOS}/{p}.jpg', cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
def feats(im, band=(-50, 40)):
    r0 = int((90-band[1])/180*H); r1 = int((90-band[0])/180*H)
    mask = np.zeros_like(im); mask[r0:r1] = 255
    sift = cv2.SIFT_create(nfeatures=8000)
    kp, de = sift.detectAndCompute(im, mask)
    pts = np.array([k.pt for k in kp], np.float32)
    return pts, de
def bearing(pts):
    az = np.radians((pts[:, 0]+0.5)/W*360-180); el = np.radians(90-(pts[:, 1]+0.5)/H*180)
    # frame: x = sin(az)cos(el) (right), y = cos(az)cos(el) (forward), z = sin(el) (up); az clockwise
    return np.stack([np.sin(az)*np.cos(el), np.cos(az)*np.cos(el), np.sin(el)], 1)
def match(fa, fb, ratio=0.75):
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(fa[1], fb[1], k=2)
    good = [a for a, b in m if a.distance < ratio*b.distance]
    return fa[0][[g.queryIdx for g in good]], fb[0][[g.trainIdx for g in good]]
def Rz(psi):
    c, s = math.cos(psi), math.sin(psi)
    # rotate bearing in A's frame into B's frame: az_B = az_A - psi  (psi = yaw of B relative to A, clockwise)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def solve(xa, xb, thr=0.01):
    """Find psi (B's heading minus A's heading, deg) and theta (direction of travel A->B as an
    azimuth in A's pano, deg) maximising epipolar inliers, upright cameras, level travel."""
    best = (0, 0, 0)
    th = np.radians(np.arange(-180, 180, 1.0)); T = np.stack([np.sin(th), np.cos(th)], 1)   # t in A frame
    def count(psi_deg, thetas=T, ret=False):
        R = Rz(math.radians(psi_deg))
        xbA = xb @ R            # B bearings expressed in A frame (R orthonormal: R^T applied)
        m = np.cross(xa, xbA)   # t . m = 0
        mn = np.linalg.norm(m, axis=1, keepdims=True)+1e-9; m = m/mn
        r = np.abs(m[:, :2] @ thetas.T)      # N x thetas
        # cheirality: rays must converge in front: B is displaced along t
        c = (r < thr).sum(0)
        return c
    for psi in np.arange(-180, 180, 1.0):
        c = count(psi); k = int(c.argmax())
        if c[k] > best[0]: best = (int(c[k]), psi, math.degrees(th[k]))
    # refine
    n, psi0, th0 = best
    for psi in np.arange(psi0-1, psi0+1.01, 0.1):
        tt = np.radians(np.arange(th0-2, th0+2.01, 0.1)); TT = np.stack([np.sin(tt), np.cos(tt)], 1)
        c = count(psi, TT); k = int(c.argmax())
        if c[k] > best[0]: best = (int(c[k]), psi, math.degrees(tt[k]))
    return best
def cheiral(xa, xb, psi, theta_deg, thr=0.01):
    """Decide the sign of travel: triangulate inliers for t and -t, keep the one with depths > 0."""
    R = Rz(math.radians(psi)); xbA = xb @ R
    out = {}
    for sgn in (1, -1):
        t = sgn*np.array([math.sin(math.radians(theta_deg)), math.cos(math.radians(theta_deg)), 0])
        m = np.cross(xa, xbA); mn = np.linalg.norm(m, axis=1)+1e-9
        inl = np.abs(m[:, :2] @ t[:2])/mn < thr
        # solve s*xa - u*xbA = t  (least squares) for each inlier
        ok = 0
        for a, b in zip(xa[inl], xbA[inl]):
            M = np.stack([a, -b], 1); su, *_ = np.linalg.lstsq(M, t, rcond=None)
            ok += (su[0] > 0) and (su[1] > 0)
        out[sgn] = ok
    return out
if __name__ == '__main__':
    import sys, time
    a, b = sys.argv[1], sys.argv[2]; t0 = time.time()
    fa, fb = feats(load(a)), feats(load(b))
    pa, pb = match(fa, fb); xa, xb = bearing(pa), bearing(pb)
    n, psi, th = solve(xa, xb)
    ch = cheiral(xa, xb, psi, th)
    print(a, b, 'matches', len(pa), 'inliers', n, 'psi %.1f theta %.1f' % (psi, th), 'cheirality', ch, '%.0fs' % (time.time()-t0))
