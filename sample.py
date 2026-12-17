from pathlib import Path
import json, pymupdf, pandas as pd

df = pd.read_csv("eval/inventory.csv").dropna(subset=["folder"])
sample = df.sample(frac=1, random_state=42).groupby("folder").head(50)
sample.to_csv("eval/sample.csv", index=False)
print(sample.groupby("folder").size(), "\ntotal:", len(sample))

out = Path("pages"); out.mkdir(exist_ok=True)
with open("manifest.jsonl", "w") as f:
    for i, r in enumerate(sample.itertuples()):
        doc = pymupdf.open(Path("raw") / r.path)
        png = out / f"{i:04d}.png"
#        doc[r.page - 1].get_pixmap(dpi=300).save(png)
        p = doc[r.page - 1]
        longest_in = max(p.rect.width, p.rect.height) / 72
        dpi = min(300, int(10000 / longest_in))   # big sheets get lower DPI
        try:
            p.get_pixmap(dpi=dpi).save(png)
        except Exception as e:
            print("skip", r.path, r.page, e); continue
        f.write(json.dumps({"id": f"{i:04d}", "png": str(png), "src": r.path,
                            "page": r.page, "has_text_layer": bool(r.has_text_layer),
                            "est_dpi": r.est_dpi}) + "\n")