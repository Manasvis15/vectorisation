# Handbook question answering

Page images go in, answers with page references come out.

| Step | Script | What it makes |
|---|---|---|
| 1. Sort | `sort_pages.py` | `sorted/text_only`, `image_only`, `image_and_text`, `tables`, `needs_review`, and `labels.csv` |
| 2. Summarise | `summarise_pages.py` | one JSON file of notes per page, plus `compare.html` and `scores.csv` |
| 3. Ask | `ask_handbook.py` | an answer, the pages it came from and the evidence on each page |

`qwen_client.py` is shared by all three. It sends the requests to the Qwen model.

## Set up

```
pip install openai pillow pymupdf
export QWEN_URL="http://<server>:8000/v1"
printf '\n%s\n' 'sorted/' 'summaries/' 'eval/' >> .gitignore
```

The server address is only read from `QWEN_URL`. Never write it in a file that goes to git.
`sorted/` and `summaries/` hold handbook content, so keep them out of git too.

## Run

```
python sort_pages.py --pages pages --limit 20      # try 20 pages, look in sorted/
python sort_pages.py --pages pages                 # the rest
python summarise_pages.py --per-folder 3           # 3 approaches on 3 pages of each type
python summarise_pages.py --approach by_type --all # notes for every page
python ask_handbook.py "your question"
python ask_handbook.py --test eval/questions.csv   # columns: question,page
```

`--pages` also takes a PDF. Every script can be stopped and run again; finished pages are skipped.
Add `--redo` to steps 1 and 2 to do finished pages again.

## How pages are sorted

The model says whether a page has body text, a table and an image. Fixed rules then pick the folder:

- a table, and no image or the table fills most of the page: `tables`
- an image plus text or a smaller table: `image_and_text`
- an image alone, including a drawing with labels: `image_only`
- text alone: `text_only`
- blank or unclear: `needs_review`

If `manifest.jsonl` is present, the result is checked against the sample folders that were already
sorted by hand (Image Only, Image and Text, Table).

## The three ways to summarise

| Approach | How it works | Calls per page | Good for | Weak at |
|---|---|---|---|---|
| `direct` | page image to summary | 1 | speed, simple pages | small print, dense tables |
| `ocr_first` | page image to text, text to summary | 2 | text pages | diagrams: it never interprets the picture |
| `by_type` | enlarged pieces to text, separate prompts for tables and diagrams, then combine | 3 to 7 | tables, diagrams, small print | speed |

The good/weak columns are what to expect from the design. `scores.csv` is where you find out whether it is true.
Step 3 uses the `by_type` notes, because only those keep the full text and the table and diagram details.
Conclusions the model worked out itself are stored under `inferences`, with what they are based on,
separate from facts printed on the page.

## Limits

- The server allows 4,096 tokens per request for image, prompt and answer together. The scripts shrink
  images and shorten text to fit, so very dense pages can lose detail. If the limit on the server is
  raised, the scripts notice, and longer page text is sent automatically.
- Search matches words, plus synonyms suggested by the model. Embeddings are the next thing to add if
  `--test` shows that search misses pages.
