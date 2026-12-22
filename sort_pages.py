"""Step 1: sort pages into text_only, image_only, image_and_text and tables.

    python sort_pages.py --pages pages              # a folder of page images
    python sort_pages.py --pages raw/handbook.pdf   # or a PDF

Pages are COPIED into sorted/<type>/. The originals are not touched.
sorted/labels.csv records what was seen on every page.
Run it again to continue after a stop; finished pages are skipped.
"""
import argparse
import csv
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from qwen_client import ModelError, Qwen, list_pages, load_sources

FOLDERS = ["text_only", "image_only", "image_and_text", "tables", "needs_review"]
FIELDS = ["page", "folder", "has_text", "has_table", "has_image", "main_content", "description", "file"]

PROMPT = """Look at this scanned page and say what is on it.

description: one short sentence on what the page is.
has_text: true if there are full sentences, paragraphs or lists of body text. Labels inside a drawing, captions, headings, page numbers and title blocks do NOT count.
has_table: true if there is data in rows and columns, with or without lines. A drawing's title block does NOT count.
has_image: true if there is a drawing, diagram, plan, chart, graph, map or photo. Logos, stamps, signatures and borders do NOT count.
main_content: what fills most of the page. Use "blank" only for an empty page."""

SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "has_text": {"type": "boolean"},
        "has_table": {"type": "boolean"},
        "has_image": {"type": "boolean"},
        "main_content": {"type": "string", "enum": ["text", "table", "image", "blank"]},
    },
    "required": ["description", "has_text", "has_table", "has_image", "main_content"],
    "additionalProperties": False,
}

# The sample dataset has folders already sorted by a person: free answers to check against.
KNOWN = {"Image Only": "image_only", "Image and Text": "image_and_text", "Table": "tables"}


def choose_folder(seen):
    text, table, image = seen["has_text"], seen["has_table"], seen["has_image"]
    if seen["main_content"] == "blank" or not (text or table or image):
        return "needs_review"
    if table and (not image or seen["main_content"] == "table"):
        return "tables"
    if image:
        return "image_and_text" if (text or table) else "image_only"
    return "text_only"


def pdf_to_pages(pdf, out):
    import pymupdf
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    print(f"Turning {len(doc)} PDF pages into images in {out}/")
    for i, page in enumerate(doc, 1):
        png = out / f"{pdf.stem}_p{i:04d}.png"
        if not png.exists():
            longest = max(page.rect.width, page.rect.height) / 72
            page.get_pixmap(dpi=min(300, int(10000 / longest))).save(png)
    return out


def check_known(rows):
    """Compare with the folders a person already sorted, if the manifest lists them."""
    sources = load_sources()
    right, wrong = 0, []
    for r in rows:
        src = sources.get(r["page"])
        want = KNOWN.get(Path(src[0]).parent.name) if src else None
        if want == r["folder"]:
            right += 1
        elif want:
            wrong.append(f"  {r['page']}: folder says {want}, model says {r['folder']} ({r['description']})")
    if right + len(wrong):
        print(f"\nCheck against your hand-sorted folders: {right} of {right + len(wrong)} agree")
        print("\n".join(wrong[:20]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="folder of page images, or a PDF")
    ap.add_argument("--out", default="sorted")
    ap.add_argument("--limit", type=int, help="only the first N pages, for a quick try")
    ap.add_argument("--workers", type=int, default=4, help="pages sent at the same time")
    ap.add_argument("--redo", action="store_true", help="sort finished pages again")
    args = ap.parse_args()

    out, source = Path(args.out), Path(args.pages)
    for name in FOLDERS:
        (out / name).mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == ".pdf":
        source = pdf_to_pages(source, Path("pages") / source.stem)
    pages = list_pages(source)[:args.limit]

    labels = out / "labels.csv"
    done = {}
    if labels.exists():
        done = {r["page"]: r for r in csv.DictReader(open(labels, encoding="utf-8"))}
    todo = [p for p in pages if args.redo or p.stem not in done]
    print(f"{len(pages)} pages, {len(todo)} to sort")

    qwen = Qwen() if todo else None

    def sort_one(path):
        with Image.open(path) as img:
            seen, _ = qwen.ask(PROMPT, image=img, schema=SCHEMA, max_tokens=200, image_tokens=1200)
        return {"page": path.stem, "folder": choose_folder(seen), "file": str(path), **seen}

    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(sort_one, p): p for p in todo}
        for n, job in enumerate(as_completed(jobs), 1):
            path = jobs[job]
            try:
                row = job.result()
            except (ModelError, OSError) as e:
                failed.append(path.name)
                print(f"[{n}/{len(todo)}] {path.name}  FAILED  {e}")
                continue
            old = done.get(path.stem)
            if old and old["folder"] != row["folder"]:      # label changed: remove our old copy
                (out / old["folder"] / path.name).unlink(missing_ok=True)
            shutil.copy2(path, out / row["folder"] / path.name)
            done[path.stem] = row
            print(f"[{n}/{len(todo)}] {path.name}  {row['folder']:15} {row['description'][:70]}")
            if n % 20 == 0 or n == len(todo):
                save(labels, done)
    save(labels, done)

    print("\nPages per folder")
    counts = Counter(r["folder"] for r in done.values())
    for name in FOLDERS:
        print(f"  {name:15} {counts[name]}")
    if failed:
        print(f"{len(failed)} pages failed. Run the same command again to retry them.")
    check_known(done.values())


def save(path, done):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(done[k] for k in sorted(done))


if __name__ == "__main__":
    main()
