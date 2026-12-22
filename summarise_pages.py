"""Step 2: summarise pages in three different ways and compare them.

    python summarise_pages.py --per-folder 3                 # try all 3 on a few pages
    python summarise_pages.py --approach by_type --all       # then the winner on every page

direct    one call: page image -> summary. Fastest.
ocr_first two calls: page image -> text, then text -> summary. Ignores pictures.
by_type   3 to 7 calls: reads the page in enlarged pieces, reads tables and diagrams
          with their own prompts, then combines the notes into a summary.

Needs sorted/labels.csv from sort_pages.py.
Output: summaries/<approach>/<page>.json, summaries/compare.html, summaries/scores.csv
"""
import argparse
import csv
import html
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from qwen_client import ModelError, Qwen, load_sources, tiles

APPROACHES = ["direct", "ocr_first", "by_type"]
TEXTS = {"type": "array", "items": {"type": "string"}}


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


STRING = {"type": "string"}
SUMMARY = obj(summary=STRING, key_points=TEXTS)
FULL_SUMMARY = obj(summary=STRING, key_points=TEXTS, questions_answered=TEXTS)
INFERENCES = {"type": "array", "items": obj(inference=STRING, based_on=STRING)}
TABLE = obj(title=STRING, what_it_shows=STRING, column_meanings=TEXTS, important_values=TEXTS,
            inferences=INFERENCES)
DIAGRAM = obj(kind=STRING, title=STRING, what_it_shows=STRING, labelled_parts=TEXTS,
              connections=TEXTS, values_read=TEXTS, inferences=INFERENCES)

HONEST = "Use only what is on the page. If something is unreadable, say so. Never guess a number or a name."

P_DIRECT = f"""Summarise this handbook page for someone who cannot see it.
summary: 2 to 4 sentences. key_points: up to 6 facts with exact numbers, names and limits.
Include what any table or diagram shows. {HONEST}"""

P_READ = """Transcribe all text in this image exactly as written, in reading order. Write tables as Markdown tables. Include labels, dimensions and small print. Do not summarise, correct or add anything. If there is no text, reply NONE."""

P_FROM_TEXT = f"""Below is the text of one handbook page. Summarise it.
summary: 2 to 4 sentences. key_points: up to 6 facts with exact numbers, names and limits. {HONEST}"""

P_TABLE = f"""Study the table or tables on this page.
title: the table's title, or "" if it has none.
what_it_shows: one or two sentences.
column_meanings: up to 8, as "column: meaning (unit)".
important_values: up to 8 limits, maximums, minimums or totals, naming the row and column.
inferences: up to 4 conclusions a careful reader can draw, such as trends, comparisons or exceptions. In based_on give the cells that support it.
{HONEST} The text already read from the page is below; trust the image where they differ."""

P_DIAGRAM = f"""Study the drawing, diagram, chart or photo on this page.
kind: for example piping diagram, deck plan, line graph, photo.
title: its title, or "" if it has none.
what_it_shows: two or three sentences.
labelled_parts: up to 12 parts or labels, with where they are.
connections: up to 8, as "A -> B: how they are linked". Follow the lines and arrows.
values_read: up to 8 dimensions, ratings or points read from it, with units.
inferences: up to 4 conclusions about how it works or what it means. In based_on name the parts that support it.
{HONEST} The text already read from the page is below; trust the image where they differ."""

P_COMBINE = f"""Below are notes on one handbook page: its text, and what was read from its tables and diagrams. Combine them.
summary: 3 to 5 sentences covering the text, tables and diagrams.
key_points: up to 8 facts with exact numbers, names and limits.
questions_answered: up to 6 questions a reader could answer from this page, in everyday words.
{HONEST}"""


def direct(qwen, img, label):
    result, _ = qwen.ask(P_DIRECT, image=img, schema=SUMMARY)
    return result


def ocr_first(qwen, img, label):
    text, cut = qwen.ask(P_READ, image=img, max_tokens=1800)
    result, _ = qwen.ask(P_FROM_TEXT, text=text, schema=SUMMARY)
    return {**result, "transcript": text, "text_cut_off": cut}


def by_type(qwen, img, label):
    drawing_only = label["folder"] == "image_only"
    texts, cut = [], False
    for piece in tiles(img, 4 if drawing_only else 2):
        text, c = qwen.ask(P_READ, image=piece, max_tokens=1200 if drawing_only else 1800)
        cut = cut or c
        if text.strip().upper().rstrip(".") != "NONE":
            texts.append(text)
    record = {"transcript": "\n\n".join(texts), "text_cut_off": cut, "table": None, "diagram": None}
    if label["has_table"] == "True":
        record["table"], _ = qwen.ask(P_TABLE, image=img, text=record["transcript"],
                                      schema=TABLE, max_tokens=900)
    if label["has_image"] == "True":
        record["diagram"], _ = qwen.ask(P_DIAGRAM, image=img, text=record["transcript"],
                                        schema=DIAGRAM, max_tokens=1000)
    # Table and diagram notes go first, so a long transcript is what gets shortened.
    notes = "\n\n".join(f"{name.upper()} NOTES: {json.dumps(record[name], ensure_ascii=False)}"
                        for name in ("table", "diagram") if record[name])
    result, _ = qwen.ask(P_COMBINE, text=f"{notes}\n\nTEXT: {record['transcript']}",
                         schema=FULL_SUMMARY, max_tokens=900)
    return {**result, **record}


RUN = {"direct": direct, "ocr_first": ocr_first, "by_type": by_type}


def bullets(items):
    return "<ul>" + "".join(f"<li>{html.escape(str(i))}</li>" for i in items) + "</ul>" if items else ""


def show(rec):
    if rec is None:
        return "<i>not run</i>"
    parts = [f"<p class=n>{rec['seconds']} s, {rec['calls']} calls</p><p>{html.escape(rec['summary'])}</p>",
             bullets(rec["key_points"])]
    if rec.get("text_cut_off"):
        parts.append("<p class=w>The text of this page was cut off, so parts may be missing.</p>")
    for name in ("table", "diagram"):
        if rec.get(name):
            d = rec[name]
            parts.append(f"<h4>{name.title()}</h4><p>{html.escape(d['what_it_shows'])}</p>")
            for key in ("important_values", "connections", "values_read"):
                parts.append(bullets(d.get(key)))
            if d["inferences"]:
                parts.append("<b>Inferred, not stated on the page</b>" + bullets(
                    f"{i['inference']} (from: {i['based_on']})" for i in d["inferences"]))
    return "".join(parts)


def write_comparison(out, labels):
    records = {a: {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (out / a).glob("*.json")}
               for a in APPROACHES}
    # Only pages that more than one approach has done are worth comparing.
    pages = [p for p in sorted(labels) if sum(p in records[a] for a in APPROACHES) > 1]
    if not pages:
        return
    rows = []
    for p in pages:
        src = html.escape(os.path.relpath(labels[p]["file"], out))
        cells = "".join(f"<td>{show(records[a].get(p))}</td>" for a in APPROACHES)
        rows.append(f"<tr><td><b>{html.escape(p)}</b><br>{labels[p]['folder']}<br>"
                    f"<a href='{src}'><img src='{src}' loading=lazy></a></td>{cells}</tr>")
    (out / "compare.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Summary comparison</title><style>"
        "body{font:15px/1.45 system-ui;margin:24px}table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ccc;padding:10px;vertical-align:top;text-align:left}img{width:260px}"
        "td:not(:first-child){width:27%}.n{color:#666}.w{color:#a33}ul{padding-left:18px}</style>"
        "<h1>Summary comparison</h1><table><tr><th>Page</th>"
        + "".join(f"<th>{a}</th>" for a in APPROACHES) + "</tr>" + "".join(rows) + "</table>", encoding="utf-8")

    # Keep the scores already typed in when the file is rebuilt.
    path, cols = out / "scores.csv", ["correct_1_to_5", "missed_something", "made_something_up"]
    old = {(r["page"], r["approach"]): r for r in csv.DictReader(open(path, encoding="utf-8"))} if path.exists() else {}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["page", "folder", "approach", "seconds", "calls", *cols])
        for p in pages:
            for a in APPROACHES:
                if p in records[a]:
                    r = records[a][p]
                    w.writerow([p, labels[p]["folder"], a, r["seconds"], r["calls"],
                                *(old.get((p, a), {}).get(c, "") for c in cols)])
    print(f"\nOpen {out / 'compare.html'} to compare, and score each summary in {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sorted", default="sorted", help="output folder of sort_pages.py")
    ap.add_argument("--out", default="summaries")
    ap.add_argument("--approach", choices=["all_three", *APPROACHES], default="all_three")
    ap.add_argument("--per-folder", type=int, default=3, help="pages to take from each folder")
    ap.add_argument("--all", action="store_true", help="every page, not a few per folder")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    labels_file, out = Path(args.sorted) / "labels.csv", Path(args.out)
    if not labels_file.exists():
        sys.exit(f"{labels_file} not found. Run sort_pages.py first.")
    labels = {r["page"]: r for r in csv.DictReader(open(labels_file, encoding="utf-8"))}
    by_folder = {}
    for r in labels.values():
        if r["folder"] != "needs_review":
            by_folder.setdefault(r["folder"], []).append(r)
    chosen = [r for rows in by_folder.values() for r in (rows if args.all else rows[:args.per_folder])]
    sources = load_sources()

    jobs = []
    for a in APPROACHES if args.approach == "all_three" else [args.approach]:
        (out / a).mkdir(parents=True, exist_ok=True)
        jobs += [(a, r) for r in chosen if args.redo or not (out / a / f"{r['page']}.json").exists()]
    print(f"{len(chosen)} pages, {len(jobs)} summaries to make")
    qwen = Qwen() if jobs else None

    def run(approach, label):
        qwen.start_count()
        with Image.open(label["file"]) as img:
            img = img.convert("RGB")
        rec = {"page": label["page"], "folder": label["folder"], "file": label["file"],
               "source": sources.get(label["page"]), **RUN[approach](qwen, img, label), **qwen.read_count()}
        (out / approach / f"{label['page']}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        return rec

    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        running = {pool.submit(run, a, r): (a, r["page"]) for a, r in jobs}
        for n, job in enumerate(as_completed(running), 1):
            approach, page = running[job]
            try:
                rec = job.result()
                print(f"[{n}/{len(jobs)}] {page}  {approach:9} {rec['seconds']:5.1f}s  {rec['summary'][:70]}")
            except (ModelError, OSError) as e:
                failed += 1
                print(f"[{n}/{len(jobs)}] {page}  {approach:9} FAILED  {e}")
    if failed:
        print(f"{failed} failed. Run the same command again to retry them.")
    write_comparison(out, labels)


if __name__ == "__main__":
    main()
