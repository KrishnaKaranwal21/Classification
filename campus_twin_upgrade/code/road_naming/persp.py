import os
RD = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.environ.get('PHOTOS_DIR', os.path.join(RD, '..', '..', '..', 'photos'))
GEOJSON = os.environ.get('TWIN_GEOJSON', os.path.join(RD, '..', '..', 'results_2026-12-17', 'twin_layer', 'scene_classification.geojson'))
import cv2, numpy as np, math
def views(img, yaws=range(-180, 180, 45), pitch=0, fov=90, size=1024):
    H, W = img.shape[:2]; f = size/2/math.tan(math.radians(fov/2))
    u, v = np.meshgrid(np.arange(size)+0.5-size/2, np.arange(size)+0.5-size/2)
    out = []
    for yaw in yaws:
        # camera: forward y, right x, up z ; pixel (u right, v down)
        x = u; y = np.full_like(u, f); z = -v
        p = math.radians(pitch); y2 = y*math.cos(p)-z*math.sin(p); z2 = y*math.sin(p)+z*math.cos(p)
        a = math.radians(yaw); x3 = x*math.cos(a)+y2*math.sin(a); y3 = -x*math.sin(a)+y2*math.cos(a)
        az = np.degrees(np.arctan2(x3, y3)); el = np.degrees(np.arctan2(z2, np.hypot(x3, y3)))
        mx = ((az+180)/360*W).astype(np.float32) % W; my = ((90-el)/180*H).astype(np.float32)
        out.append((yaw, cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP), mx, my))
    return out
def feats(img, n=4000):
    sift = cv2.SIFT_create(nfeatures=n); P = []; D = []
    H, W = img.shape[:2]
    for yaw, v, mx, my in views(img):
        kp, de = sift.detectAndCompute(v, None)
        if de is None: continue
        for k, d in zip(kp, de):
            x, y = int(k.pt[0]), int(k.pt[1])
            P.append((mx[y, x]/W*4096, my[y, x]/H*2048)); D.append(d)
    return np.array(P, np.float32), np.array(D, np.float32)
