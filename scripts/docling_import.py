# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["docling-slim[convert-core,format-markdown,format-pdf,format-docx,format-xlsx]==2.159.1"]
# ///
"""Convert one local file to a reviewable POST /documents body. Never upload it."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

LIMIT = 2_000_000
FORMATS = {".md": "md", ".docx": "docx", ".xlsx": "xlsx", ".pdf": "pdf"}


def convert(path: Path, document_id: str, title: str, *, ocr: bool = False) -> dict:
    suffix = path.suffix.lower()
    if suffix not in FORMATS or (ocr and suffix != ".pdf") or not path.is_file():
        raise ValueError("Expected local Markdown, DOCX, XLSX or PDF. OCR is PDF-only.")
    if not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", document_id) or not 1 <= len(title.strip()) <= 200:
        raise ValueError("Invalid document ID or title")
    with path.open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    if not 0 < len(raw) <= LIMIT:
        raise ValueError("Expected 1 to 2,000,000 bytes")

    from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
    from docling.document_converter import DocumentConverter, NativePdfFormatOption, PdfFormatOption

    fmt = InputFormat(FORMATS[suffix])
    options = {}
    if fmt == InputFormat.PDF:
        if ocr:
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            pipeline = PdfPipelineOptions(do_ocr=True, do_table_structure=True, enable_remote_services=False)
            options[fmt] = PdfFormatOption(pipeline_options=pipeline)
        else:
            options[fmt] = NativePdfFormatOption()
    converter = DocumentConverter(allowed_formats=[fmt], format_options=options)
    result = converter.convert(DocumentStream(name="input" + suffix, stream=BytesIO(raw)),
                               max_file_size=LIMIT, max_num_pages=150, max_zip_member_count=512,
                               max_zip_expanded_size=32_000_000, max_zip_member_size=16_000_000)
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError("Partial or failed conversion")
    text = result.document.export_to_markdown().strip()
    if not text or len(text) > 200_000:
        raise ValueError("No extractable text or document exceeds the text limit")
    digest = sha256(raw).hexdigest()
    return {"document_id": document_id, "title": title.strip(), "text": text,
            "source": "urn:sha256:" + digest,
            "metadata": {"converter": "docling", "input_format": fmt.value, "ocr_requested": ocr,
                         "source_sha256": digest, "offset_basis": "converted_markdown"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    try:
        body = convert(args.file, args.document_id, args.title, ocr=args.ocr)
    except Exception as exc:
        parser.error(f"Conversion rejected ({type(exc).__name__}). Check local dependencies and input limits.")
    print(json.dumps(body, ensure_ascii=False))
