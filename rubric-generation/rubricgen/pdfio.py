"""Provide both extracted text and real page images to vision models."""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import threading

import pymupdf
from .pdf_lock import PDF_LOCK


class PDFDocument:
    def __init__(self, path: Path, dpi: int = 120):
        self.path = Path(path).resolve(strict=True)
        if not 60 <= dpi <= 180:
            raise ValueError("PDF DPI must be between 60 and 180")
        self.dpi = dpi
        if self.path.stat().st_size > 50 * 1024 * 1024:
            raise ValueError("Input PDF exceeds the 50 MiB limit; split it before generation")
        data = self.path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        with PDF_LOCK:
            self._doc = pymupdf.open(stream=data, filetype="pdf")

            if self._doc.needs_pass:
                raise ValueError("Input PDF is password protected")
            self.page_count = len(self._doc)
        if not 1 <= self.page_count <= 60:
            raise ValueError("Input PDF must contain 1–60 pages; split larger inputs")
        self._cache = {}

    def content(self, pages: list[int] | None = None, role: str = "exam") -> list[dict]:
        pages = list(range(1, self.page_count + 1)) if pages is None else pages
        if len(set(pages)) != len(pages) or any(type(p) is not int or p < 1 or p > self.page_count for p in pages):
            raise ValueError("Invalid or duplicate physical PDF page requested")
        result = []
        with PDF_LOCK:
            for number in pages:
                if number not in self._cache:
                    page = self._doc[number - 1]
                    # Bound pixel area even for unusual poster-sized PDF pages.
                    scale = min(self.dpi / 72, (4_000_000 / max(page.rect.width * page.rect.height, 1)) ** 0.5)
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                    data = base64.b64encode(pix.tobytes("jpeg", jpg_quality=75)).decode("ascii")
                    self._cache[number] = (page.get_text(sort=True), data)
                text, image = self._cache[number]
                result.extend([
                    {"type": "text", "text": f"SOURCE {role}; PHYSICAL PDF PAGE {number}/{self.page_count}. Extracted text (may omit diagrams):\n{text}\nEND PAGE TEXT. The following image is the same physical page."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
                ])
        return result

    def text_content(self, pages: list[int] | None = None, role: str = "exam") -> list[dict]:
        """Original extracted text only; does not rasterize or hide omitted images."""
        pages = list(range(1, self.page_count + 1)) if pages is None else pages
        if len(set(pages)) != len(pages) or any(type(p) is not int or p < 1 or p > self.page_count for p in pages):
            raise ValueError("Invalid or duplicate physical PDF page requested")

        with PDF_LOCK:
            content = [{"type": "text", "text": f"SOURCE {role}; PHYSICAL PDF PAGE {number}/{self.page_count}. Original extracted text; visual evidence is supplied separately:\n{self._doc[number - 1].get_text(sort=True)}"}
                    for number in pages]

        return content

    def close(self):
        with PDF_LOCK:
            self._doc.close()

