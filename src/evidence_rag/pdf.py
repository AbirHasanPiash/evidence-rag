"""Parse PDFs with Docling, keeping the page number and section heading of every passage.

uv run python -m evidence_rag.pdf             # all FinanceBench PDFs; skips finished ones
uv run python -m evidence_rag.pdf --limit 2   # try it on two files first
"""

import argparse
import json
import re
import time
from pathlib import Path

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument, SectionHeaderItem, TableItem, TextItem

from evidence_rag.corpora import FINANCEBENCH, PARSED

SEPARATOR = "\n\n"


def make_converter() -> DocumentConverter:
    options = PdfPipelineOptions(
        do_ocr=False,  # SEC filings have a real text layer, so OCR only costs time
        do_table_structure=True,  # the numbers FinanceBench asks about live in tables
    )
    options.table_structure_options.mode = TableFormerMode.ACCURATE  # FAST can garble year headers
    options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.MPS, num_threads=6)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def compact_table(markdown: str) -> str:
    """Docling pads tables for human eyes. That padding only costs embedding tokens."""
    return re.sub(r"-{3,}", "---", re.sub(r" {2,}", " ", markdown))


def flatten(document: DoclingDocument) -> dict:
    """One long text, plus where each page and each heading begins inside it."""
    parts: list[str] = []
    pages: list[list[int]] = []
    sections: list[list] = []
    offset = 0
    last_page = 0
    for item, _level in document.iterate_items():
        if isinstance(item, TableItem):
            text = compact_table(item.export_to_markdown(document))
        elif isinstance(item, TextItem):
            text = item.text
        else:
            continue
        text = text.strip()
        if not text or not item.prov:
            continue
        page = item.prov[0].page_no
        if page != last_page:
            pages.append([offset, page])
            last_page = page
        if isinstance(item, SectionHeaderItem):
            sections.append([offset, text])
        parts.append(text)
        offset += len(text) + len(SEPARATOR)
    return {"text": SEPARATOR.join(parts), "pages": pages, "sections": sections}


def parse_all(limit: int | None) -> None:
    PARSED.mkdir(parents=True, exist_ok=True)
    pdfs = sorted((FINANCEBENCH / "pdfs").glob("*.pdf"))
    todo = [path for path in pdfs if not (PARSED / f"{path.stem}.json").exists()]
    print(f"{len(pdfs)} PDFs, {len(todo)} still to parse")
    converter = make_converter()
    for path in todo[:limit]:
        started = time.perf_counter()
        result = converter.convert(path, raises_on_error=False)
        if result.document is None or result.status.name == "FAILURE":
            print(f"FAILED {path.name}: {[e.error_message[:100] for e in result.errors]}")
            continue
        flat = flatten(result.document)
        target: Path = PARSED / f"{path.stem}.json"
        target.write_text(json.dumps(flat, ensure_ascii=False), encoding="utf-8")
        seconds = time.perf_counter() - started
        pages = result.document.num_pages()
        print(f"{path.stem:34} {pages:4d} pages  {seconds:6.1f}s  {seconds / pages:.2f} s/page")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None)
    parse_all(parser.parse_args().limit)
