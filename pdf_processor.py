"""PDF upload, text extraction, cleaning, and chunking module.

Uses PyMuPDF (fitz) to extract page-wise text from PDF documents and splits
it into overlapping, boundary-aware chunks while preserving source and page
metadata for accurate RAG citations.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pymupdf  # PyMuPDF

UPLOAD_DIR = Path("uploaded_pdfs")
DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 120
OCR_MIN_CONFIDENCE = 0.45
OCR_TILE_HEIGHT_PX = 1600
OCR_TILE_OVERLAP_PX = 120

_ocr_engine = None


def _get_ocr_engine():
    """Lazily initialize RapidOCR (ONNXRuntime) only when image/scanned pages need OCR."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        cpu_threads = max(1, min(4, (os.cpu_count() or 2)))
        try:
            _ocr_engine = RapidOCR(
                det_use_cuda=False,
                cls_use_cuda=False,
                rec_use_cuda=False,
                intra_op_num_threads=cpu_threads,
                inter_op_num_threads=1,
            )
        except TypeError:
            _ocr_engine = RapidOCR()
    return _ocr_engine


def _lines_from_ocr_result(result: Optional[List]) -> List[str]:
    """Sort OCR bounding-box detections into natural top-to-bottom, left-to-right lines."""
    if not result:
        return []

    items = []
    for entry in result:
        if len(entry) < 3:
            continue
        bbox, text, score = entry[0], str(entry[1]).strip(), float(entry[2])
        if not text or score < OCR_MIN_CONFIDENCE:
            continue
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        y_top = min(ys)
        y_bottom = max(ys)
        y_center = (y_top + y_bottom) / 2.0
        height = max(1.0, y_bottom - y_top)
        items.append((y_center, min(xs), height, text))

    if not items:
        return []

    items.sort(key=lambda it: (it[0], it[1]))

    # Group words/boxes that sit on roughly the same horizontal baseline.
    lines: List[List[Tuple[float, float, float, str]]] = []
    for item in items:
        y_center, _, height, _ = item
        if lines:
            prev_y = lines[-1][0][0]
            prev_h = max(it[2] for it in lines[-1])
            tolerance = max(10.0, 0.6 * min(height, prev_h))
            if abs(y_center - prev_y) <= tolerance:
                lines[-1].append(item)
                continue
        lines.append([item])

    rendered: List[str] = []
    for line_items in lines:
        line_items.sort(key=lambda it: it[1])
        rendered.append(" ".join(it[3] for it in line_items))
    return rendered


def _ocr_pdf_page(
    page: pymupdf.Page,
    page_num: int = 1,
    total_pages: int = 1,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> str:
    """Render a PDF page (tiling very tall pages) and extract text via RapidOCR."""
    engine = _get_ocr_engine()
    rect = page.rect
    if rect.width <= 0 or rect.height <= 0:
        return ""

    # Target ~1350-1500 px width: keeps text sharp while running ~2x faster on CPU.
    if rect.width < 1100:
        zoom = min(2.5, 1400.0 / rect.width)
    elif rect.width > 1500:
        zoom = 1450.0 / rect.width
    else:
        zoom = 1.0

    matrix = pymupdf.Matrix(zoom, zoom)
    total_px_h = rect.height * zoom
    tile_h_pt = OCR_TILE_HEIGHT_PX / zoom
    overlap_pt = OCR_TILE_OVERLAP_PX / zoom

    # Build vertical bands so tall screenshot PDFs stay readable without downscaling.
    bands: List[pymupdf.Rect] = []
    if total_px_h <= OCR_TILE_HEIGHT_PX * 1.35:
        bands.append(rect)
    else:
        y0 = rect.y0
        while y0 < rect.y1:
            y1 = min(rect.y1, y0 + tile_h_pt)
            bands.append(pymupdf.Rect(rect.x0, y0, rect.x1, y1))
            if y1 >= rect.y1:
                break
            y0 = y1 - overlap_pt

    all_lines: List[str] = []
    recent_norm_lines: List[str] = []

    for band_idx, band in enumerate(bands, start=1):
        if progress_callback:
            band_frac = (band_idx - 1) / max(1, len(bands))
            page_frac = ((page_num - 1) + band_frac) / max(1, total_pages)
            progress_callback(
                0.08 + 0.62 * page_frac,
                f"Running OCR on page {page_num}/{total_pages} (section {band_idx}/{len(bands)})...",
            )
        pix = page.get_pixmap(matrix=matrix, clip=band, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        result, _ = engine(img)
        band_lines = _lines_from_ocr_result(result)

        for line in band_lines:
            norm = re.sub(r"\s+", " ", line).strip().lower()
            if not norm:
                continue
            # Deduplicate repeated lines captured inside the vertical tile overlap.
            if norm in recent_norm_lines[-12:]:
                continue
            all_lines.append(line)
            recent_norm_lines.append(norm)

    return "\n".join(all_lines)


def ensure_upload_dir(upload_dir: Path = UPLOAD_DIR) -> Path:
    """Ensure the PDF upload directory exists."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal components and unsafe characters from a filename."""
    base_name = os.path.basename(filename).strip()
    base_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base_name)
    if not base_name:
        base_name = "document.pdf"
    if not base_name.lower().endswith(".pdf"):
        base_name = f"{base_name}.pdf"
    return base_name


def compute_bytes_hash(data: bytes) -> str:
    """Compute a SHA-256 hex digest for raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_hash(file_path: Path) -> str:
    """Compute a SHA-256 hex digest for a file on disk."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as file_handle:
        for block in iter(lambda: file_handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def save_uploaded_pdf(
    filename: str,
    file_bytes: bytes,
    upload_dir: Path = UPLOAD_DIR,
) -> Tuple[Path, str]:
    """Save uploaded PDF bytes to disk and return (saved_path, sha256_hash)."""
    ensure_upload_dir(upload_dir)
    safe_name = sanitize_filename(filename)
    file_hash = compute_bytes_hash(file_bytes)
    target_path = upload_dir / safe_name

    # If a different file already uses this name, disambiguate using a short hash suffix.
    if target_path.exists() and compute_file_hash(target_path) != file_hash:
        stem = target_path.stem
        suffix = target_path.suffix
        target_path = upload_dir / f"{stem}_{file_hash[:8]}{suffix}"

    target_path.write_bytes(file_bytes)
    return target_path, file_hash


def clean_text(text: str) -> str:
    """Normalize whitespace and strip non-printable control characters."""
    if not text:
        return ""
    # Replace null bytes and stray control chars except newlines and tabs.
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Fix hyphenated line breaks typical in multi-column PDFs (e.g. "retrieval-\naugmented").
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    # Normalize horizontal whitespace per line.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Collapse 3+ consecutive blank lines into a single blank line.
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_text_from_pdf(
    file_path: Path,
    enable_ocr: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[Dict], int, int]:
    """Extract cleaned text from every page of a PDF, falling back to OCR when needed.

    Returns:
        (pages, total_page_count, ocr_pages_count) where each entry in pages is:
        {"page": int (1-indexed), "text": str, "ocr": bool}
    """
    pages: List[Dict] = []
    ocr_pages = 0
    with pymupdf.open(file_path) as document:
        if document.needs_pass:
            raise ValueError(f"'{file_path.name}' is password-protected and cannot be read.")
        total_pages = len(document)
        for page_index, page in enumerate(document, start=1):
            if progress_callback:
                progress_callback(
                    0.05 + 0.65 * ((page_index - 1) / max(1, total_pages)),
                    f"Extracting text from page {page_index}/{total_pages}...",
                )
            raw_text = page.get_text("text") or ""
            cleaned = clean_text(raw_text)
            used_ocr = False
            if not cleaned and enable_ocr:
                ocr_text = _ocr_pdf_page(
                    page,
                    page_num=page_index,
                    total_pages=total_pages,
                    progress_callback=progress_callback,
                )
                cleaned = clean_text(ocr_text)
                if cleaned:
                    used_ocr = True
                    ocr_pages += 1
            if cleaned:
                pages.append({"page": page_index, "text": cleaned, "ocr": used_ocr})
    return pages, total_pages, ocr_pages


def _split_into_chunks(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text into overlapping chunks preferring paragraph, sentence, or word breaks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            # Look backward inside the second half of the window for a clean boundary.
            search_start = start + int(chunk_size * 0.5)
            window = text[search_start:end]

            split_pos: Optional[int] = None
            for separator in ("\n\n", ". ", "? ", "! ", "\n", "; ", " "):
                idx = window.rfind(separator)
                if idx != -1:
                    split_pos = search_start + idx + len(separator)
                    break

            if split_pos is not None and split_pos > start:
                end = split_pos

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Advance to the start of the next word if we landed mid-word.
        if next_start > 0 and text[next_start - 1].isalnum() and text[next_start].isalnum():
            space_idx = text.find(" ", next_start, end)
            if space_idx != -1:
                next_start = space_idx + 1
        start = next_start

    return chunks


def process_pdf(
    file_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    source_name: Optional[str] = None,
    file_hash: Optional[str] = None,
    enable_ocr: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[Dict], Dict]:
    """Extract and chunk a PDF document, returning (chunks, document_info).

    Uses RapidOCR automatically on pages that have no selectable text when
    `enable_ocr=True`. Raises ValueError if encrypted or still empty.
    """
    source = source_name or file_path.name
    doc_hash = file_hash or compute_file_hash(file_path)
    pages, total_pages, ocr_pages = extract_text_from_pdf(
        file_path,
        enable_ocr=enable_ocr,
        progress_callback=progress_callback,
    )

    if not pages:
        hint = (
            "No readable text was found even after OCR."
            if enable_ocr
            else "Enable OCR fallback in the sidebar for scanned/image-only PDFs."
        )
        raise ValueError(f"No selectable text found in '{source}'. {hint}")

    chunks: List[Dict] = []
    chunk_index = 0
    for page_entry in pages:
        page_num = page_entry["page"]
        page_chunks = _split_into_chunks(page_entry["text"], chunk_size, chunk_overlap)
        for text_chunk in page_chunks:
            chunks.append(
                {
                    "chunk_id": f"{doc_hash[:12]}_{chunk_index}",
                    "text": text_chunk,
                    "source": source,
                    "page": page_num,
                    "doc_hash": doc_hash,
                    "char_count": len(text_chunk),
                }
            )
            chunk_index += 1

    doc_info = {
        "source": source,
        "file_path": str(file_path),
        "doc_hash": doc_hash,
        "total_pages": total_pages,
        "pages_with_text": len(pages),
        "ocr_pages": ocr_pages,
        "chunk_count": len(chunks),
        "file_size_bytes": file_path.stat().st_size if file_path.exists() else 0,
    }
    return chunks, doc_info


def delete_pdf_file(source_name: str, upload_dir: Path = UPLOAD_DIR) -> bool:
    """Remove a PDF file from the upload directory if it exists."""
    safe_name = sanitize_filename(source_name)
    file_path = upload_dir / safe_name
    if file_path.exists() and file_path.is_file():
        file_path.unlink()
        return True
    return False
