import json, time
from collections import defaultdict
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()
rows = [json.loads(l) for l in open("manifest.jsonl")]

picked, per_folder = [], defaultdict(int)
for r in rows:
    folder = r["src"].rsplit("/", 1)[0]
    if not r["has_text_layer"] and per_folder[folder] < 2:
        picked.append(r); per_folder[folder] += 1

results = []
for r in picked:
    t = time.time()
    res, _ = ocr(r["png"])
    text = " ".join(x[1] for x in (res or []))
    conf = sum(x[2] for x in res) / len(res) if res else 0
    secs = time.time() - t
    results.append({**r, "secs": round(secs, 1), "chars": len(text),
                    "avg_conf": round(conf, 2), "text": text})
    print(f'{r["id"]}  {secs:5.1f}s  conf={conf:.2f}  chars={len(text):5d}  {r["src"][:45]}')
    print("   ", text[:150], "\n")

with open("eval/ocr_baseline.jsonl", "w") as f:
    for x in results: f.write(json.dumps(x) + "\n")