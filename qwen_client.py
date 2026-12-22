"""Shared helper: sends page images and prompts to the Qwen model on the DGX box.

The server address is read from the QWEN_URL environment variable, so it never
ends up in git:   export QWEN_URL="http://<server>:8000/v1"
"""
import base64
import io
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI
from PIL import Image

Image.MAX_IMAGE_PIXELS = None          # big CAD sheets are expected here
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
PIXELS_PER_TOKEN = 32 * 32             # Qwen3-VL uses 1 token per 32x32 pixels


class ModelError(Exception):
    """One request failed. The page is reported and the run carries on."""


class Qwen:
    def __init__(self):
        url = os.environ.get("QWEN_URL")
        if not url:
            sys.exit('QWEN_URL is not set. Run:  export QWEN_URL="http://<server>:8000/v1"')
        self.client = OpenAI(base_url=url, api_key=os.environ.get("QWEN_KEY", "EMPTY"),
                             timeout=180, max_retries=2)
        try:
            model = self.client.models.list().data[0]
        except (APIConnectionError, APITimeoutError):
            sys.exit("Cannot reach the model. Check QWEN_URL and that you are on the office network or VPN.")
        self.model = model.id
        # Image + prompt + answer must all fit in this many tokens.
        self.context = getattr(model, "max_model_len", None) or 4096
        self._local = threading.local()

    # Each worker thread counts its own calls, so per-page numbers are right.
    def start_count(self):
        self._local.calls, self._local.tokens, self._local.t0 = 0, 0, time.perf_counter()

    def read_count(self):
        return {"calls": self._local.calls, "output_tokens": self._local.tokens,
                "seconds": round(time.perf_counter() - self._local.t0, 1)}

    def ask(self, prompt, image=None, text="", schema=None, max_tokens=700, image_tokens=1500):
        """Send one request. Returns (answer, was_cut_off).

        text   : extra page text; it is shortened if it does not fit
        schema : a JSON schema; the answer is then returned as a dict
        """
        content, used = [], 0
        if image is not None:
            image = fit(image, image_tokens)
            used = image.width * image.height // PIXELS_PER_TOKEN
            content.append({"type": "image_url", "image_url": {"url": to_data_url(image)}})
        extra = {}
        if schema:
            extra["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "page", "schema": schema}}
        # About 2.5 characters per token is a safe guess for text with many numbers.
        room = self.context - used - max_tokens - len(prompt) // 3 - 100
        text = text[:max(0, int(room * 2.5))]
        temperature = 0
        for attempt in range(4):
            full = prompt + (f"\n\n<page_text>\n{text}\n</page_text>" if text else "")
            try:
                r = self.client.chat.completions.create(
                    model=self.model, temperature=temperature, max_tokens=max_tokens,
                    messages=[{"role": "user", "content": content + [{"type": "text", "text": full}]}],
                    **extra)
            except BadRequestError as e:
                # Usually "too many tokens": send less text and ask for a shorter answer.
                if attempt < 3 and re.search(r"token|context|length", str(e), re.I):
                    text, max_tokens = text[:len(text) // 2], int(max_tokens * 0.8)
                    continue
                raise ModelError(f"request refused: {e}") from e
            except Exception as e:
                raise ModelError(f"{type(e).__name__}: {e}") from e
            self._local.calls = getattr(self._local, "calls", 0) + 1
            self._local.tokens = getattr(self._local, "tokens", 0) + (r.usage.completion_tokens if r.usage else 0)
            answer = (r.choices[0].message.content or "").strip()
            cut = r.choices[0].finish_reason == "length"
            if not schema:
                return (drop_loops(answer) if cut else answer), cut
            try:
                return json.loads(answer), cut
            except json.JSONDecodeError:       # cut off part-way: ask for less
                prompt += "\nKeep every field very short."
                temperature = 0.2
        raise ModelError("the model did not return a complete answer")


def fit(img, max_tokens):
    """Shrink an image so it costs at most max_tokens. Never enlarges it."""
    img = img.convert("RGB")
    scale = min(1.0, (max_tokens * PIXELS_PER_TOKEN / (img.width * img.height)) ** 0.5)
    w = max(32, int(img.width * scale) // 32 * 32)
    h = max(32, int(img.height * scale) // 32 * 32)
    return img.resize((w, h), Image.LANCZOS)


def to_data_url(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def tiles(img, parts, overlap=0.06):
    """Cut a page into overlapping pieces so that small print stays readable.

    parts=2 halves the long side; parts=4 makes a 2 x 2 grid.
    """
    if parts == 1:
        return [img]
    cols, rows = (2, 2) if parts == 4 else ((2, 1) if img.width > img.height else (1, 2))
    w, h = img.width / cols, img.height / rows
    dx, dy = w * overlap, h * overlap
    return [img.crop((int(max(0, c * w - dx)), int(max(0, r * h - dy)),
                      int(min(img.width, (c + 1) * w + dx)), int(min(img.height, (r + 1) * h + dy))))
            for r in range(rows) for c in range(cols)]


def drop_loops(text, keep=3):
    """A cut-off answer is often one line repeated for ever. Keep the first few."""
    out, run = [], 0
    for line in text.splitlines():
        run = run + 1 if out and line == out[-1] else 0
        if run < keep:
            out.append(line)
    return "\n".join(out)


def list_pages(folder):
    folder = Path(folder)
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")
    pages = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not pages:
        sys.exit(f"No page images in {folder}")
    return pages


def load_sources(path="manifest.jsonl"):
    """page id -> (original PDF, page number), from the manifest sample.py wrote."""
    if not Path(path).exists():
        return {}
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return {r["id"]: (r["src"], r["page"]) for r in rows if "src" in r}
