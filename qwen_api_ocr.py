import argparse, base64, csv, io, time
from pathlib import Path
from openai import OpenAI
from PIL import Image
import os

PROMPT = ("Transcribe all text in this scanned page exactly as written, in reading order. "
          "Include small print, table cells, stamps, CAD title-block fields, dimensions and "
          "diagram labels. Do not summarise, translate, correct or add anything. Output plain text only.")

ap = argparse.ArgumentParser()
ap.add_argument("--pages", required=True)
ap.add_argument("--out", default="ocr/qwen")
ap.add_argument("--gt", default=None)
ap.add_argument("--size", type=int, default=1024)
args = ap.parse_args()

client = OpenAI(base_url=os.environ["QWEN_URL"], api_key="EMPTY")
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
rows = []
for p in sorted(Path(args.pages).iterdir()):
    if p.suffix.lower() not in EXTS: continue
    img = Image.open(p).convert("RGB"); img.thumbnail((args.size, args.size))
    buf = io.BytesIO(); img.save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    t = time.time()
    r = client.chat.completions.create(
        model=MODEL, temperature=0, max_tokens=2048,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": PROMPT}]}])
    secs = round(time.time() - t, 2)
    text = r.choices[0].message.content
    (out / f"{p.stem}.txt").write_text(text, encoding="utf-8")
    cer = None
    if args.gt and (g := Path(args.gt) / f"{p.stem}.txt").exists():
        import jiwer; cer = round(jiwer.cer(g.read_text(encoding="utf-8"), text), 4)
    rows.append([p.name, secs, len(text), cer]); print(p.name, secs, cer)

with open(out / "results.csv", "w", newline="") as f:
    csv.writer(f).writerows([["page", "seconds", "chars", "cer"], *rows])