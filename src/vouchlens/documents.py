"""Read source documents: text with word positions, page images, and quote lookup.

Digital PDFs use their own text layer. Image-only pages go through Tesseract when it is
installed; without it they simply have no machine-readable text, and callers can tell.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image
from rapidfuzz import fuzz

Box = tuple[float, float, float, float]  # left, top, right, bottom as fractions of the page
SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg"}
MAX_PAGES = 20
os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one core per Tesseract; we parallelise across pages
_pdfium_lock = threading.RLock()  # pdfium is not thread-safe


@dataclass
class Word:
    text: str
    box: Box


@dataclass
class Page:
    number: int
    words: list[Word]
    source: str  # "text", "ocr" or "none"

    @property
    def lines(self) -> list[list[Word]]:
        """Words grouped into visual lines, top to bottom and left to right."""
        out: list[list[Word]] = []
        for w in sorted(self.words, key=lambda w: (w.box[1] + w.box[3]) / 2):
            mid = (w.box[1] + w.box[3]) / 2
            if out and mid < out[-1][0].box[3] and mid > out[-1][0].box[1]:
                out[-1].append(w)
            else:
                out.append([w])
        return [sorted(line, key=lambda w: w.box[0]) for line in out]

    @property
    def text(self) -> str:
        return "\n".join(" ".join(w.text for w in line) for line in self.lines)


@dataclass
class Document:
    doc_id: str
    path: Path
    pages: list[Page] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.pages)

    @property
    def is_scan(self) -> bool:
        return any(p.source != "text" for p in self.pages)


def _pdf_words(page) -> list[Word]:
    tp = page.get_textpage()
    w, h = page.get_size()
    words, chars, box = [], [], None
    n = tp.count_chars()
    text = tp.get_text_range(0, n) if n else ""
    for i, ch in enumerate(text[:n]):
        if ch.isspace():
            if chars:
                words.append(Word("".join(chars), box))
            chars, box = [], None
            continue
        left, bottom, right, top = tp.get_charbox(i, loose=True)
        b = (left / w, 1 - top / h, right / w, 1 - bottom / h)
        box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
        chars.append(ch)
    if chars:
        words.append(Word("".join(chars), box))
    return words


def _ocr_words(img: Image.Image) -> list[Word]:
    import pytesseract

    if img.width < 1500:
        k = 1500 / img.width
        img = img.resize((1500, round(img.height * k)), Image.LANCZOS)
    data = pytesseract.image_to_data(img, config="--psm 4", output_type=pytesseract.Output.DICT)
    out = []
    for text, x, y, w, h in zip(*(data[k] for k in ("text", "left", "top", "width", "height")), strict=True):
        if text.strip():
            out.append(Word(text.strip(), (x / img.width, y / img.height, (x + w) / img.width, (y + h) / img.height)))
    return out


def load_document(path: Path) -> Document:
    doc = Document(path.stem, path)
    if path.suffix.lower() == ".pdf":
        with _pdfium_lock:
            pdf = pdfium.PdfDocument(path)
            if len(pdf) > MAX_PAGES:
                raise ValueError(f"{path.name} has more than {MAX_PAGES} pages")
            raw = []
            for page in pdf:
                words = _pdf_words(page)
                raw.append((words, None if words else page.render(scale=2).to_pil()))
    else:
        raw = [([], Image.open(path).convert("RGB"))]
    for i, (words, img) in enumerate(raw, 1):
        source = "text"
        if img is not None:
            source = "ocr" if shutil.which("tesseract") else "none"
            words = _ocr_words(img) if source == "ocr" else []
        doc.pages.append(Page(i, words, source))
    return doc


class Library:
    """The engagement's evidence folder, read lazily and cached."""

    def __init__(self, folder: Path):
        self.paths = {p.stem: p for p in sorted(folder.iterdir()) if p.suffix.lower() in SUFFIXES}
        self._docs: dict[str, Document] = {}
        self._lock = threading.Lock()

    def __iter__(self):
        return iter(self.paths)

    def __len__(self):
        return len(self.paths)

    def __contains__(self, doc_id):
        return doc_id in self.paths

    def get(self, doc_id: str) -> Document:
        if doc_id not in self.paths:
            raise KeyError(f"no document {doc_id}")
        if doc_id not in self._docs:
            doc = load_document(self.paths[doc_id])
            with self._lock:
                self._docs.setdefault(doc_id, doc)
        return self._docs[doc_id]

    def preload(self, workers: int = 4) -> None:
        """Read everything up front. OCR runs in subprocesses, so threads do help."""
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(self.get, self.paths))


def page_count(path: Path) -> int:
    if path.suffix.lower() != ".pdf":
        return 1
    with _pdfium_lock:
        return len(pdfium.PdfDocument(path))


@lru_cache(maxsize=256)
def page_png(path: Path, page: int, width: int = 1100) -> bytes:
    if path.suffix.lower() == ".pdf":
        with _pdfium_lock:
            p = pdfium.PdfDocument(path)[page - 1]
            img = p.render(scale=width / p.get_width()).to_pil()
    else:
        img = Image.open(path).convert("RGB")
        img.thumbnail((width, width * 2))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", s).casefold()


def locate(page: Page, quote: str) -> tuple[str, list[Box]]:
    """Find a quote on a page.

    "exact" needs the same letters and digits, starting and ending on word boundaries, so a
    quoted 246.69 does not pass by hiding inside 1,246.69. "approximate" is for OCR text only.
    """
    target = norm(quote)
    if not target or not page.words:
        return "not_found", []
    for words in (page.words, [w for line in page.lines for w in line]):
        joined, owner = "", []
        for i, w in enumerate(words):
            n = norm(w.text)
            joined += n
            owner += [i] * len(n)
        start = joined.find(target)
        while start >= 0:
            end = start + len(target)
            if (start == 0 or owner[start - 1] != owner[start]) and (
                end == len(joined) or owner[end] != owner[end - 1]
            ):
                return "exact", _merge([words[i] for i in sorted(set(owner[start:end]))])
            start = joined.find(target, start + 1)
        if page.source == "ocr" and len(target) >= 5 and len(joined) >= len(target):
            hit = fuzz.partial_ratio_alignment(target, joined, score_cutoff=82)
            if hit and hit.dest_end > hit.dest_start:
                return "approximate", _merge([words[i] for i in sorted(set(owner[hit.dest_start : hit.dest_end]))])
    return "not_found", []


def _merge(words: list[Word]) -> list[Box]:
    """One box per visual line of the matched words."""
    out: list[Box] = []
    for w in words:
        b = w.box
        if out and abs((out[-1][1] + out[-1][3]) / 2 - (b[1] + b[3]) / 2) < 0.008:
            a = out[-1]
            out[-1] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
        else:
            out.append(b)
    return [tuple(round(v, 4) for v in b) for b in out]
