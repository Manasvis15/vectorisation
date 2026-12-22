import json, cv2, numpy as np
from pathlib import Path

OUT = Path("clean"); OUT.mkdir(exist_ok=True)
BA = Path("eval/before_after"); BA.mkdir(parents=True, exist_ok=True)

def deskew(gray):
    """Not used for now: our scans are already straight."""
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=200,
                            minLineLength=gray.shape[1] // 4, maxLineGap=20)
    if lines is None: return gray, 0.0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < 10: angles.append(a)
    if len(angles) < 5: return gray, 0.0
    angle = float(np.median(angles))
    if abs(angle) < 0.3: return gray, 0.0
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderValue=255), angle

def crop_border(gray, pad=20):
    ys, xs = np.where(gray < 200)
    if len(xs) == 0: return gray
    y0, y1 = max(ys.min() - pad, 0), ys.max() + pad
    x0, x1 = max(xs.min() - pad, 0), xs.max() + pad
    return gray[y0:y1, x0:x1]

def preprocess(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    den = cv2.fastNlMeansDenoising(gray, h=10)
    binar = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 31, 15)
    return {"gray": gray, "denoise": den, "binary": crop_border(binar)}

rows = [json.loads(l) for l in open("manifest.jsonl")]
for i, r in enumerate(rows):
    if not r.get("is_scan", True): continue
    variants = preprocess(r["png"])
    for name, img in variants.items():
        d = OUT / name; d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / f"{r['id']}.png"), img)
    if i < 20:
        a = variants["gray"]
        b = cv2.resize(variants["binary"], (a.shape[1], a.shape[0]))
        cv2.imwrite(str(BA / f"{r['id']}.jpg"), np.hstack([a, b]))
    print(r["id"], "done")