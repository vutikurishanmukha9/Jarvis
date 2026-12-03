import json
import sys
from io import BytesIO
from time import perf_counter
from types import SimpleNamespace

from click.testing import CliRunner
from docx import Document
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from cli import cli
from src.tools.doc_rag import (
    NO_DOCUMENT_ANSWER,
    KeywordEmbeddings,
    answer_document_question,
    process_documents_and_build_vector_store,
)
from src.tools.document_library import CollectionFile


def make_pdf(path, pages):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {
                        NameObject("/F1"): DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Font"),
                                NameObject("/Subtype"): NameObject("/Type1"),
                                NameObject("/BaseFont"): NameObject("/Helvetica"),
                            }
                        ),
                    }
                ),
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


def test_two_pdf_sources_reach_the_cli_answer_and_word_brief(tmp_path, monkeypatch):
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    make_pdf(first, ["Quarterly introduction", "Quarterly revenue was 10 million dollars."])
    make_pdf(second, ["Quarterly revenue was 20 million dollars.", "Quarterly appendix"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JARVIS_PROVIDER", "OpenRouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    monkeypatch.setattr("src.tools.doc_rag.is_mineru_available", lambda: False)
    monkeypatch.setattr("src.tools.doc_rag.convert_document_with_docling", lambda *_: None)
    monkeypatch.setattr("src.tools.doc_rag.convert_document_with_mineru", lambda *_: None)

    def no_sentence_model(**kwargs):
        raise ImportError("Sentence model not installed")

    def answer_from_passages(messages):
        payload = json.loads(messages[-1].content)
        if "profit" in payload["question"].lower():
            return SimpleNamespace(content="NO_ANSWER")
        claims = [
            {"claim": passage["excerpt"], "source": passage["id"], "quote": passage["excerpt"]}
            for passage in payload["excerpts"]
            if "million" in passage["excerpt"]
        ]
        assert len(claims) == 2
        return SimpleNamespace(content=json.dumps(claims))

    monkeypatch.setattr("src.tools.doc_rag.HuggingFaceEmbeddings", no_sentence_model)
    monkeypatch.setattr("langchain_openai.ChatOpenAI", lambda **_: SimpleNamespace(invoke=answer_from_passages))
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "doc",
            str(first),
            str(second),
            "-q",
            "What was quarterly revenue?",
            "--export",
            "revenue.docx",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert "first.pdf, page 2" in result.output
    assert "second.pdf, page 1" in result.output
    paragraphs = [paragraph.text for paragraph in Document(tmp_path / "workspace" / "revenue.docx").paragraphs]
    for value, source in [("10 million", "first.pdf, page 2"), ("20 million", "second.pdf, page 1")]:
        claim = next(paragraph for paragraph in paragraphs if value in paragraph)
        reference = next(paragraph for paragraph in paragraphs if source in paragraph)
        assert reference.split()[0] in claim

    unsupported = runner.invoke(
        cli,
        [
            "doc",
            str(first),
            str(second),
            "-q",
            "What was quarterly profit?",
            "--export",
            "profit.docx",
        ],
    )
    assert unsupported.exit_code == 0
    assert "enough evidence" in unsupported.output
    assert not (tmp_path / "workspace" / "profit.docx").exists()


def test_unavailable_citation_does_not_produce_an_answer():
    index = SimpleNamespace(
        similarity_search=lambda *_, **kw: [
            SimpleNamespace(page_content="Approved evidence", metadata={"source": "sample.pdf", "page": 2})
        ]
    )
    model = SimpleNamespace(
        invoke=lambda _: SimpleNamespace(
            content=json.dumps([{"claim": "Unsupported statement", "source": "S99", "quote": "Approved evidence"}])
        )
    )
    assert answer_document_question(index, "What does this say?", model) == NO_DOCUMENT_ANSWER


def test_document_evidence_benchmark(tmp_path, monkeypatch):
    """Measure deterministic grounding for scanned pages, tables, conflicts and no answer."""
    monkeypatch.setattr("src.tools.doc_rag.HuggingFaceEmbeddings", lambda **_: KeywordEmbeddings())
    monkeypatch.setattr("src.tools.doc_rag.convert_document_with_docling", lambda *_: None)
    monkeypatch.setattr("src.tools.doc_rag.convert_document_with_mineru", lambda *_: None)
    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        SimpleNamespace(image_to_string=lambda *_args, **_kwargs: "Scan identifier is ACME42."),
    )

    scan = BytesIO()
    Image.new("RGB", (80, 40), "white").save(scan, "PDF")  # PDF with an image and no text layer
    scan_doc = CollectionFile("scan.pdf", scan.getvalue())
    table = CollectionFile("table.csv", b"Category,Allocation\nResearch,130\nOperations,230\n")
    pdf1 = tmp_path / "budget-a.pdf"
    pdf2 = tmp_path / "budget-b.pdf"
    make_pdf(pdf1, ["Reported budget is 10 million."])
    make_pdf(pdf2, ["Reported budget is 20 million."])
    blank = PdfWriter()
    blank.add_blank_page(width=150, height=150)
    unreadable = BytesIO()
    blank.write(unreadable)
    sources = [scan_doc, table, CollectionFile("blank.pdf", unreadable.getvalue())]
    sources.extend(CollectionFile(path.name, path.read_bytes()) for path in (pdf1, pdf2))
    start = perf_counter()
    index, summaries, _ = process_documents_and_build_vector_store(sources)
    assert index is not None
    assert {item["filename"]: item["status"] for item in summaries} == {
        "scan.pdf": "indexed",
        "table.csv": "indexed",
        "blank.pdf": "OCR needed",
        "budget-a.pdf": "indexed",
        "budget-b.pdf": "indexed",
    }
    ingestion_seconds = perf_counter() - start

    def response(messages):
        payload = json.loads(messages[-1].content)
        question = payload["question"]
        claims = []
        for item in payload["excerpts"]:
            for line in item["excerpt"].splitlines():
                if (
                    ("scan" in question and "ACME42" in line)
                    or ("allocation" in question and "Research" in line and "130" in line)
                    or ("budget" in question and "Reported budget" in line)
                ):
                    claims.append({"claim": line, "source": item["id"], "quote": line})
        return SimpleNamespace(content=json.dumps(claims))

    model = SimpleNamespace(invoke=response)
    scenarios = {
        "What is the scan identifier?": ["scan.pdf, page 1", "ACME42"],
        "What is the Research allocation?": ["table.csv", "130"],
        "What was the reported budget?": ["budget-a.pdf, page 1", "budget-b.pdf, page 1", "10 million", "20 million"],
        "Who signed the report?": [NO_DOCUMENT_ANSWER],
    }
    successes = 0
    query_start = perf_counter()
    for question, expected in scenarios.items():
        answer = answer_document_question(index, question, model, top_k=6, enable_guardrails=False)
        assert all(text in answer for text in expected), answer
        successes += 1
    print(
        f"grounding_cases={successes}/{len(scenarios)} citations=4/4 refusals=1/1 "
        f"ingest_seconds={ingestion_seconds:.3f} query_seconds={perf_counter() - query_start:.3f}"
    )


def test_exact_quote_and_numeric_claim_must_match():
    index = SimpleNamespace(
        similarity_search=lambda *_, **__: [
            SimpleNamespace(
                page_content="Capital expenditure was 10 million.", metadata={"source": "budget.pdf", "page": 2}
            )
        ]
    )
    for claim, quote in (
        ("Capital expenditure was 90 million.", "Capital expenditure was 10 million."),
        ("Capital expenditure was 10 million.", "Capital expenditure was exactly 10 million."),
    ):
        model = SimpleNamespace(
            invoke=lambda _, claim=claim, quote=quote: SimpleNamespace(
                content=json.dumps([{"claim": claim, "source": "S1", "quote": quote}])
            )
        )
        assert answer_document_question(index, "What was capital expenditure?", model) == NO_DOCUMENT_ANSWER
