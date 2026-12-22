"""Step 3: ask questions about the handbook and get answers with page references.

    python ask_handbook.py "What is the maximum working pressure of the fire main?"
    python ask_handbook.py                        # keep asking, one question per line
    python ask_handbook.py --test questions.csv   # score it on questions you know the answer to

How it works: search the page notes for the best pages, let the model look at each of
those page images with the question, then combine what it found into one answer.

Needs summaries/by_type/ from:  python summarise_pages.py --approach by_type --all
questions.csv has the columns question,page  (page = the image name without .png)
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from qwen_client import ModelError, Qwen

STOP = set("a an and are as at be by can do does for from how i in is it its me my of on or should that the "
           "their there this to was we what when where which who why will with you your".split())

P_WORDS = """A user is searching a technical handbook with the question below. List up to 10 search words: the important words of the question, plus synonyms and technical terms the handbook might use instead.
Question: """

P_PAGE = """Can this handbook page help to answer the question? Check the text, the tables and the diagrams.
helps: true only if this page contains information that answers all or part of the question.
answer: what this page says about it, with exact numbers and units. "" if it does not help.
evidence: the sentence, table cells or diagram parts you used.
inferred: false if the page states it directly, true if you worked it out, for example from a diagram.
Never use outside knowledge. Notes made earlier from this page are below; trust the image where they differ.
Question: """

P_FINAL = """Answer the question using only the findings below, which come from pages of one handbook. Be direct and short, and keep exact numbers and units. Put the page name in square brackets after each fact. If findings disagree, say so. If they answer only part of the question, say what is missing. Say when something was inferred and not stated.
Question: """


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


WORDS = obj(words={"type": "array", "items": {"type": "string"}})
FINDING = obj(helps={"type": "boolean"}, answer={"type": "string"}, evidence={"type": "string"},
              inferred={"type": "boolean"})


def words(text):
    """'Valves V-101' -> valve, v-101, v, 101"""
    out = []
    for w in re.findall(r"[a-z0-9]+(?:[-./][a-z0-9]+)*", text.lower()):
        parts = re.split(r"[-./]", w)
        for p in [w, *parts] if len(parts) > 1 else [w]:
            if len(p) > 3 and p.endswith("s") and not p.endswith("ss"):
                p = p[:-1]
            if p and p not in STOP:
                out.append(p)
    return out


def page_text(rec):
    """Everything known about a page, as one searchable text."""
    parts = [rec["summary"], *rec["key_points"], *rec.get("questions_answered", [])]
    for name in ("table", "diagram"):
        if rec.get(name):
            parts.append(name.upper() + ": " + json.dumps(rec[name], ensure_ascii=False))
    parts.append(rec.get("transcript", ""))
    return "\n".join(parts)


class Search:
    """BM25 keyword search: rare words count more, long pages get no advantage."""

    def __init__(self, texts):
        self.docs = {k: Counter(words(t)) for k, t in texts.items()}
        self.size = {k: sum(c.values()) for k, c in self.docs.items()}
        self.avg = sum(self.size.values()) / len(self.docs) or 1
        self.df = Counter(w for c in self.docs.values() for w in c)

    def top(self, query, n):
        """query: {word: weight}"""
        scores = {}
        for k, c in self.docs.items():
            s = 0
            for w, weight in query.items():
                if w in c:
                    idf = math.log(1 + (len(self.docs) - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    s += weight * idf * c[w] * 2.5 / (c[w] + 1.5 * (0.25 + 0.75 * self.size[k] / self.avg))
            if s:
                scores[k] = s
        return sorted(scores, key=scores.get, reverse=True)[:n]


class Handbook:
    def __init__(self, folder, top):
        files = sorted(Path(folder).glob("*.json"))
        if not files:
            sys.exit(f"No page notes in {folder}. Run:  python summarise_pages.py --approach by_type --all")
        self.pages = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in files}
        self.texts = {k: page_text(r) for k, r in self.pages.items()}
        self.search, self.top, self.qwen = Search(self.texts), top, Qwen()

    def where(self, page):
        src = self.pages[page].get("source")
        return f"{page} ({src[0]}, page {src[1]})" if src else page

    def check_page(self, question, page):
        rec = self.pages[page]
        try:
            with Image.open(rec["file"]) as img:
                found, _ = self.qwen.ask(P_PAGE + question, image=img, text=self.texts[page],
                                         schema=FINDING, max_tokens=500)
        except (ModelError, OSError) as e:
            print(f"  could not check {page}: {e}", file=sys.stderr)
            return None
        return {"page": page, **found}

    def ask(self, question):
        """Returns (answer, findings used, pages checked)."""
        query = {w: 1.0 for w in words(question)}
        try:
            extra, _ = self.qwen.ask(P_WORDS + question, schema=WORDS, max_tokens=200)
            for w in words(" ".join(extra["words"])):
                query.setdefault(w, 0.4)            # synonyms count less than the user's own words
        except ModelError:
            pass                                    # search still works without them
        pages = self.search.top(query, self.top)
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda p: self.check_page(question, p), pages))
        if pages and not any(results):
            raise ModelError("none of the pages could be checked, so there is no answer")
        found = [r for r in results if r and r["helps"]]
        if not found:
            return "I could not find this in the handbook.", [], pages
        answer, _ = self.qwen.ask(P_FINAL + question, text=json.dumps(found, ensure_ascii=False), max_tokens=500)
        return answer, found, pages


def show(book, question):
    try:
        answer, found, pages = book.ask(question)
    except ModelError as e:
        print(f"\nFailed: {e}\n")
        return
    print(f"\n{answer}\n")
    for f in found:
        print(f"  {book.where(f['page'])}{'  [inferred]' if f['inferred'] else ''}\n      {f['evidence'][:200]}")
    if not found:
        print("  Pages checked: " + (", ".join(pages) or "none matched"))
    print()


def test(book, path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    if not rows or not {"question", "page"} <= set(rows[0]):
        sys.exit(f"{path} needs the columns question,page")
    results = []
    for r in rows:
        try:
            answer, found, pages = book.ask(r["question"])
        except ModelError as e:
            answer, found, pages = f"FAILED: {e}", [], []
        results.append({"question": r["question"], "page": r["page"], "answer": answer,
                        "page_found_by_search": r["page"] in pages,
                        "page_used_in_answer": r["page"] in [f["page"] for f in found],
                        "answer_correct": ""})
        print(f"{'ok  ' if results[-1]['page_used_in_answer'] else 'MISS'} {r['question']}")
    out = Path(path).with_name(Path(path).stem + "_results.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    n = len(results)
    print(f"\nSearch found the right page:  {sum(r['page_found_by_search'] for r in results)} of {n}")
    print(f"Answer used the right page:   {sum(r['page_used_in_answer'] for r in results)} of {n}")
    print(f"Read the answers in {out} and fill in answer_correct")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--notes", default="summaries/by_type")
    ap.add_argument("--top", type=int, default=6, help="pages to look at for each question")
    ap.add_argument("--test", metavar="CSV")
    args = ap.parse_args()
    book = Handbook(args.notes, args.top)
    print(f"{len(book.pages)} pages loaded")
    if args.test:
        test(book, args.test)
    elif args.question:
        show(book, args.question)
    else:
        while True:
            try:
                q = input("Question (Enter to stop): ").strip()
            except EOFError:
                break
            if not q:
                break
            show(book, q)


if __name__ == "__main__":
    main()
