"""Download the two benchmarks, and load them as documents and questions. Files stay in data/."""

import argparse
import json
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx

DATA = Path("data")
MULTIHOP = DATA / "multihop"
FINANCEBENCH = DATA / "financebench"
PARSED = FINANCEBENCH / "parsed"
MULTIHOP_URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/"
FINANCEBENCH_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/"


@dataclass(frozen=True)
class Evidence:
    """One thing a correct answer needs: a sentence (MultiHop) or a PDF page (FinanceBench)."""

    evidence_id: str
    doc_id: str
    fact: str | None = None
    page: int | None = None


@dataclass(frozen=True)
class Question:
    qid: str
    corpus: str
    kind: str
    text: str
    answer: str
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class Document:
    doc_id: str
    corpus: str
    title: str
    text: str
    source: str | None = None
    url: str | None = None
    published_at: str | None = None
    pages: tuple[tuple[int, int], ...] = ()  # (char offset where a page begins, page number)
    sections: tuple[tuple[int, str], ...] = ()  # (char offset of a heading, heading text)

    def page_at(self, offset: int) -> int | None:
        if not self.pages:
            return None
        index = bisect_right([start for start, _ in self.pages], offset) - 1
        return self.pages[max(index, 0)][1]

    def section_at(self, offset: int) -> str | None:
        index = bisect_right([start for start, _ in self.sections], offset) - 1
        return self.sections[index][1] if index >= 0 else None


def fetch(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, timeout=300, follow_redirects=True) as response:
        response.raise_for_status()
        with path.open("wb") as file:
            for block in response.iter_bytes():
                file.write(block)


def download_all() -> None:
    for name in ("corpus.json", "MultiHopRAG.json"):
        fetch(MULTIHOP_URL + name, MULTIHOP / name)
    fetch(
        FINANCEBENCH_URL + "data/financebench_open_source.jsonl",
        FINANCEBENCH / "questions.jsonl",
    )
    names = sorted({row["doc_name"] for row in read_jsonl(FINANCEBENCH / "questions.jsonl")})
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(
                lambda name: fetch(
                    f"{FINANCEBENCH_URL}pdfs/{name}.pdf",
                    FINANCEBENCH / "pdfs" / f"{name}.pdf",
                ),
                names,
            )
        )
    print(f"MultiHop-RAG and {len(names)} FinanceBench PDFs are in {DATA}/")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_multihop() -> tuple[list[Document], list[Question]]:
    articles = json.loads((MULTIHOP / "corpus.json").read_text(encoding="utf-8"))
    doc_ids = {article["url"]: f"mh-{i:04d}" for i, article in enumerate(articles)}
    documents = [
        Document(
            doc_id=doc_ids[article["url"]],
            corpus="multihop",
            title=article["title"],
            text=article["body"],
            source=article["source"],
            url=article["url"],
            published_at=article["published_at"][:10],
        )
        for article in articles
    ]
    rows = json.loads((MULTIHOP / "MultiHopRAG.json").read_text(encoding="utf-8"))
    questions = []
    for i, row in enumerate(rows):
        qid = f"mh-q{i:04d}"
        evidence = tuple(
            Evidence(f"{qid}-e{j}", doc_ids[item["url"]], fact=item["fact"])
            for j, item in enumerate(row["evidence_list"])
        )
        questions.append(
            Question(qid, "multihop", row["question_type"], row["query"], row["answer"], evidence)
        )
    return documents, questions


def load_financebench_questions() -> list[Question]:
    questions = []
    for row in read_jsonl(FINANCEBENCH / "questions.jsonl"):
        # evidence_page_num counts from 0. Docling and readers count from 1.
        pages = sorted({item["evidence_page_num"] + 1 for item in row["evidence"]})
        evidence = tuple(
            Evidence(f"{row['doc_name']}#p{page}", row["doc_name"], page=page) for page in pages
        )
        questions.append(
            Question(
                row["financebench_id"],
                "financebench",
                row["question_type"],
                row["question"],
                row["answer"],
                evidence,
            )
        )
    return questions


def load_financebench_documents() -> list[Document]:
    documents = []
    for path in sorted(PARSED.glob("*.json")):
        parsed = json.loads(path.read_text(encoding="utf-8"))
        documents.append(
            Document(
                doc_id=path.stem,
                corpus="financebench",
                title=path.stem.replace("_", " "),
                text=parsed["text"],
                pages=tuple((start, page) for start, page in parsed["pages"]),
                sections=tuple((start, heading) for start, heading in parsed["sections"]),
            )
        )
    return documents


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    download_all()
