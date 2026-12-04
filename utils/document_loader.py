"""
NeuroLearn AI — Multi-format material ingestion & OCR
=====================================================
Extracts structured text segments from:

* digital PDFs (PyMuPDF, with PyPDF2 fallback)
* scanned PDFs (automatic per-page RapidOCR fallback)
* images of notes / handwritten pages (.png, .jpg, .jpeg, .webp)
* PowerPoint decks (.pptx, slide bodies + speaker notes)
* typed notes (.txt, .md)

The default OCR engine is pure Python (`rapidocr-onnxruntime`) so Windows 10/11
users never need an external `tesseract.exe`.  If a vision-capable LLM is
configured (`VISION_OCR_MODEL` + `OPENROUTER_API_KEY`), it is used as an
additional fallback when RapidOCR returns nothing or has very low confidence.

Every extractor returns a list of dictionaries:

    {
        "source_name": str,
        "source_type": "pdf" | "image" | "pptx" | "text",
        "page_or_slide": int | str,
        "text": str,
        "ocr_used": bool,
        "confidence": float
    }
"""

from __future__ import annotations

import base64
import io
import os
import re
from typing import Any, Dict, List, Optional

# Pillow is optional at import time so a text-only install keeps working.
try:  # pragma: no cover - import availability differs per machine
    from PIL import Image, ImageOps, ImageFilter
except Exception:  # pragma: no cover
    Image = None  # type: ignore
    ImageOps = None  # type: ignore
    ImageFilter = None  # type: ignore

# PyMuPDF is the primary PDF engine.
try:  # pragma: no cover
    import fitz  # type: ignore
except Exception:  # pragma: no cover
    fitz = None  # type: ignore

try:  # pragma: no cover
    from PyPDF2 import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None  # type: ignore

try:  # pragma: no cover
    from pptx import Presentation
except Exception:  # pragma: no cover
    Presentation = None  # type: ignore

_RAPID_OCR_ENGINE = None
_RAPID_OCR_IMPORT_ATTEMPTED = False
_MIN_PAGE_TEXT_CHARS = 40
_OCR_MAX_PDF_PAGES = int(os.getenv("OCR_MAX_PDF_PAGES", "20"))
_OCR_TIME_BUDGET_SEC = float(os.getenv("OCR_TIME_BUDGET_SEC", "65"))
_SUPPORTED_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".pptx", ".txt", ".md",
}


def _safe_source_name(name: str) -> str:
    return os.path.basename(name or "material").strip() or "material"


def _segment(
    source_name: str,
    source_type: str,
    page_or_slide: Any,
    text: str,
    ocr_used: bool = False,
    confidence: float = 1.0,
) -> Dict[str, Any]:
    cleaned = re.sub(r"\r\n?", "\n", (text or "")).strip()
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return {
        "source_name": source_name,
        "source_type": source_type,
        "page_or_slide": page_or_slide,
        "text": cleaned,
        "ocr_used": bool(ocr_used),
        "confidence": round(max(0.0, min(1.0, float(confidence or 0.0))), 4),
    }


# ---------------------------------------------------------------------------
# OCR helpers
# ---------------------------------------------------------------------------

def _get_rapid_ocr():
    """Lazily create the RapidOCR engine (first call downloads/loads models)."""
    global _RAPID_OCR_ENGINE, _RAPID_OCR_IMPORT_ATTEMPTED
    if os.getenv("DISABLE_LOCAL_OCR", "0").strip() == "1":
        return None
    if _RAPID_OCR_ENGINE is not None:
        return _RAPID_OCR_ENGINE
    if _RAPID_OCR_IMPORT_ATTEMPTED:
        return None
    _RAPID_OCR_IMPORT_ATTEMPTED = True
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        _RAPID_OCR_ENGINE = RapidOCR()
        print("[OCR] RapidOCR ONNX engine ready")
    except Exception as exc:  # pragma: no cover - depends on optional install
        print(f"[OCR] RapidOCR unavailable: {exc}")
        _RAPID_OCR_ENGINE = None
    return _RAPID_OCR_ENGINE


def _preprocess_image_bytes(image_bytes: bytes) -> bytes:
    """Pillow preprocessing improves photos of handwriting and low-contrast scans."""
    if Image is None:
        return image_bytes
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # Keep dimensions bounded for low-RAM hosts while ensuring enough detail for OCR.
        max_dim = max(image.size)
        if max_dim < 1000:
            scale = 1200.0 / max_dim
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.LANCZOS,
            )
        elif max_dim > 1800:
            scale = 1800.0 / max_dim
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.LANCZOS,
            )
        gray = ImageOps.grayscale(image)
        gray = ImageOps.autocontrast(gray, cutoff=1)
        gray = gray.filter(ImageFilter.SHARPEN)
        out = io.BytesIO()
        gray.save(out, format="PNG", optimize=True)
        return out.getvalue()
    except Exception as exc:
        print(f"[OCR] Image preprocessing warning: {exc}")
        return image_bytes


def _vision_llm_ocr(image_bytes: bytes, mime: str = "image/png") -> str:
    """Optional Vision-LLM OCR fallback. Disabled unless explicitly configured."""
    model = os.getenv("VISION_OCR_MODEL", "").strip()
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not model or not api_key:
        return ""
    try:
        # Imported lazily to avoid a circular import at module load time.
        from utils.ai_processor import call_llm

        data_url = f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")
        prompt = (
            "Transcribe every visible word from this image exactly as written. "
            "Preserve line breaks. Return only the transcription, no commentary."
        )
        text = call_llm(
            "You are a precise OCR engine for handwritten and printed study notes.",
            prompt,
            model=model,
            retries=1,
            image_data_url=data_url,
            force_openrouter=True,
        )
        return (text or "").strip()
    except Exception as exc:
        print(f"[OCR] Vision-LLM fallback skipped: {exc}")
        return ""


def _ocr_image_bytes(image_bytes: bytes, allow_vision_fallback: bool = True) -> Dict[str, Any]:
    """Run RapidOCR on image bytes, then optional vision-LLM fallback."""
    processed = _preprocess_image_bytes(image_bytes)
    text_parts: List[str] = []
    confidences: List[float] = []

    engine = _get_rapid_ocr()
    if engine is not None:
        try:
            result, _elapse = engine(processed)
            for item in result or []:
                # RapidOCR returns [box, text, score]
                if not item or len(item) < 3:
                    continue
                txt = str(item[1] or "").strip()
                score = float(item[2] or 0.0)
                if txt:
                    text_parts.append(txt)
                    confidences.append(score)
        except Exception as exc:  # pragma: no cover
            print(f"[OCR] RapidOCR inference error: {exc}")

    text = "\n".join(text_parts).strip()
    confidence = (sum(confidences) / len(confidences)) if confidences else 0.0

    # Low-confidence or empty OCR -> optionally ask a vision model.
    if allow_vision_fallback and (not text or confidence < 0.45):
        vision_text = _vision_llm_ocr(processed)
        if vision_text:
            # Prefer vision text when RapidOCR produced nothing; otherwise append
            # any genuinely new lines.
            if not text:
                text = vision_text
            else:
                known = {line.strip().lower() for line in text.splitlines()}
                extra = [ln for ln in vision_text.splitlines() if ln.strip().lower() not in known]
                if extra:
                    text = text + "\n" + "\n".join(extra)
            confidence = max(confidence, 0.55)

    return {"text": text, "ocr_used": True, "confidence": confidence}


# ---------------------------------------------------------------------------
# Individual format extractors
# ---------------------------------------------------------------------------

def _extract_pdf(file_bytes: bytes, source_name: str) -> List[Dict[str, Any]]:
    import time
    segments: List[Dict[str, Any]] = []

    if fitz is not None:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        ocr_pages_used = 0
        ocr_started = time.monotonic()
        try:
            for page_index in range(doc.page_count):
                page = doc.load_page(page_index)
                text = (page.get_text("text") or "").strip()
                ocr_used = False
                confidence = 1.0

                within_budget = (
                    ocr_pages_used < _OCR_MAX_PDF_PAGES
                    and (time.monotonic() - ocr_started) < _OCR_TIME_BUDGET_SEC
                )
                if len(text) < _MIN_PAGE_TEXT_CHARS and within_budget:
                    pix = None
                    try:
                        pix = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
                        image_bytes = pix.tobytes("png")
                        pix = None
                        ocr = _ocr_image_bytes(image_bytes)
                        ocr_pages_used += 1
                        if ocr.get("text"):
                            text = ocr["text"]
                            ocr_used = True
                            confidence = ocr.get("confidence", 0.0)
                        elif not text:
                            text = ""
                    except Exception as exc:
                        print(f"[PDF] OCR fallback failed on page {page_index + 1}: {exc}")
                    finally:
                        pix = None

                segments.append(
                    _segment(
                        source_name,
                        "pdf",
                        page_index + 1,
                        text,
                        ocr_used=ocr_used,
                        confidence=confidence,
                    )
                )
        finally:
            doc.close()
        return segments

    # PyPDF2 fallback (digital text only — no page rendering)
    if PdfReader is None:
        raise ValueError("No PDF engine available. Install pymupdf or PyPDF2.")
    reader = PdfReader(io.BytesIO(file_bytes))
    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        segments.append(
            _segment(source_name, "pdf", page_index + 1, text, ocr_used=False, confidence=1.0)
        )
    return segments


def _extract_image(file_bytes: bytes, source_name: str) -> List[Dict[str, Any]]:
    ocr = _ocr_image_bytes(file_bytes)
    return [
        _segment(
            source_name,
            "image",
            1,
            ocr.get("text", ""),
            ocr_used=True,
            confidence=ocr.get("confidence", 0.0),
        )
    ]


def _extract_pptx(file_bytes: bytes, source_name: str) -> List[Dict[str, Any]]:
    if Presentation is None:
        raise ValueError("python-pptx is required to read .pptx files.")
    prs = Presentation(io.BytesIO(file_bytes))
    segments: List[Dict[str, Any]] = []

    for slide_index, slide in enumerate(prs.slides, start=1):
        body_parts: List[str] = []
        image_text_parts: List[str] = []
        confidences: List[float] = []

        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
                txt = "\n".join(
                    p.text for p in shape.text_frame.paragraphs if p.text and p.text.strip()
                ).strip()
                if txt:
                    body_parts.append(txt)

            # OCR pictures embedded in slides (diagrams, photographed notes).
            try:
                if getattr(shape, "image", None) is not None:
                    blob = shape.image.blob
                    mime = getattr(shape.image, "content_type", "image/png")
                    extracted = _ocr_image_bytes(blob)
                    if extracted.get("text"):
                        image_text_parts.append(extracted["text"])
                        confidences.append(extracted.get("confidence", 0.0))
            except Exception:
                # `shape.image` raises for non-picture shapes; ignore quietly.
                pass

        notes_text = ""
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes_text = slide.notes_slide.notes_text_frame.text.strip()
        except Exception:
            pass

        parts = body_parts
        if notes_text:
            parts = parts + [f"Speaker notes:\n{notes_text}"]
        if image_text_parts:
            parts = parts + ["Text found in slide images:\n" + "\n".join(image_text_parts)]

        text = "\n\n".join(p for p in parts if p)
        confidence = (sum(confidences) / len(confidences)) if confidences else 1.0
        segments.append(
            _segment(
                source_name,
                "pptx",
                slide_index,
                text,
                ocr_used=bool(image_text_parts),
                confidence=confidence,
            )
        )
    return segments


def _extract_text(file_bytes: bytes, source_name: str) -> List[Dict[str, Any]]:
    text = ""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            break
        except Exception:
            continue
    return [_segment(source_name, "text", 1, text, ocr_used=False, confidence=1.0)]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_segments(file_obj: Any, filename: Optional[str] = None) -> List[Dict[str, Any]]:
    """Extract structured segments from a path, bytes, file-like object or FileStorage."""
    # Flask FileStorage
    if hasattr(file_obj, "read") and not isinstance(file_obj, (bytes, bytearray)):
        name = filename or getattr(file_obj, "filename", None) or "material"
        try:
            if hasattr(file_obj, "stream"):
                file_bytes = file_obj.stream.read()
            else:
                file_bytes = file_obj.read()
        finally:
            try:
                if hasattr(file_obj, "stream"):
                    file_obj.stream.seek(0)
                else:
                    file_obj.seek(0)
            except Exception:
                pass
    elif isinstance(file_obj, (bytes, bytearray)):
        name = filename or "material"
        file_bytes = bytes(file_obj)
    else:
        name = filename or str(file_obj)
        with open(file_obj, "rb") as handle:
            file_bytes = handle.read()

    source_name = _safe_source_name(name)
    ext = os.path.splitext(source_name)[1].lower()

    if ext not in _SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. Supported: "
            + ", ".join(sorted(_SUPPORTED_EXTENSIONS))
        )

    if ext == ".pdf":
        return _extract_pdf(file_bytes, source_name)
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        return _extract_image(file_bytes, source_name)
    if ext == ".pptx":
        return _extract_pptx(file_bytes, source_name)
    if ext in {".txt", ".md"}:
        return _extract_text(file_bytes, source_name)

    raise ValueError(f"Unhandled file type: {ext}")


def extract_text_from_file(file_obj: Any, filename: Optional[str] = None) -> str:
    """Convenience helper returning one joined text blob."""
    return "\n\n".join(
        seg["text"] for seg in extract_segments(file_obj, filename) if seg.get("text")
    )


def summarize_segments(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Small, session/Firestore-friendly upload summary (no full text)."""
    summary = []
    for seg in segments or []:
        summary.append(
            {
                "source_name": seg.get("source_name"),
                "source_type": seg.get("source_type"),
                "page_or_slide": seg.get("page_or_slide"),
                "ocr_used": bool(seg.get("ocr_used")),
                "confidence": seg.get("confidence", 0.0),
                "chars": len(seg.get("text", "")),
            }
        )
    return summary
