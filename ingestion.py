from pathlib import Path
import pymupdf, pandas as pd

RAW = Path("raw")
rows = []
for pdf in RAW.rglob("*"):
    if pdf.suffix.lower() != ".pdf":
        continue
    try:
        doc = pymupdf.open(pdf)
    except Exception as e:
        rows.append({"path": str(pdf), "error": str(e)}); continue
    for i, page in enumerate(doc):
        imgs = page.get_images(full=True)
        page_area = page.rect.get_area()

        dpi = None
        cov = 0.0
        if imgs:
            # estimate scan DPI from the largest image vs page width
            w = max(doc.extract_image(x[0])["width"] for x in imgs)
            dpi = round(w / (page.rect.width / 72))
            # how much of the page the biggest image covers (1.0 = full-page scan)
            for x in imgs:
                for rect in page.get_image_rects(x[0]):
                    cov = max(cov, rect.get_area() / page_area)

        rows.append({
            "path": str(pdf.relative_to(RAW)),
            "folder": str(pdf.parent.relative_to(RAW)),
            "page": i + 1,
            "width_pt": round(page.rect.width), "height_pt": round(page.rect.height),
            "text_chars": len(page.get_text().strip()),
            "n_images": len(imgs), "est_dpi": dpi,
            "img_coverage": round(min(cov, 1.0), 2),
            "encrypted": doc.is_encrypted,
        })

df = pd.DataFrame(rows)
df["has_text_layer"] = df["text_chars"] > 50
df["is_scan"] = df["img_coverage"] > 0.8
Path("eval").mkdir(exist_ok=True)
df.to_csv("eval/inventory.csv", index=False)

pd.set_option("display.width", 200)
print(df.groupby("folder").agg(
    pdfs=("path", "nunique"),
    pages=("page", "count"),
    text_layer_pct=("has_text_layer", "mean"),
    scan_pct=("is_scan", "mean"),
).round(2))
print("\nDPI of true scans only:")
print(df.loc[df["is_scan"], "est_dpi"].describe())