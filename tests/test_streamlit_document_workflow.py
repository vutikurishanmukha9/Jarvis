import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import streamlit
from docx import Document
from streamlit.testing.v1 import AppTest

from src.execution_context import execution_scope
from src.tools.doc_rag import KeywordEmbeddings
from src.tools.document_library import CollectionFile, DocumentLibrary


def test_document_collections_and_briefs_are_owner_scoped(tmp_path):
    database = tmp_path / "documents.db"
    with execution_scope(owner="telegram:123"):
        collection = DocumentLibrary(database).save("Budget", [CollectionFile("budget.txt", b"private")])
        DocumentLibrary(database).save_brief(collection, "What was the budget?", "A sourced answer")
        assert DocumentLibrary(database).files(collection)[0].read() == b"private"
        assert DocumentLibrary(database).briefs(collection)[0][1] == "What was the budget?"
    with execution_scope(owner="telegram:456"):
        assert not DocumentLibrary(database).files(collection)
        assert not DocumentLibrary(database).briefs(collection)
    with execution_scope(owner="telegram:123"):
        DocumentLibrary(database).delete(collection)
        assert not DocumentLibrary(database).files(collection)
        assert not DocumentLibrary(database).briefs(collection)


def test_upload_question_and_word_download_in_streamlit(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JARVIS_PROVIDER", "OpenRouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    monkeypatch.setattr(
        "streamlit.file_uploader", lambda *_, **__: [CollectionFile("board.txt", b"Board meeting approved 12 seats.")]
    )
    monkeypatch.setattr("src.tools.doc_rag.HuggingFaceEmbeddings", lambda **_: KeywordEmbeddings())

    def respond(messages):
        item = json.loads(messages[-1].content)["excerpts"][0]
        claim = {
            "claim": "Board meeting approved 12 seats.",
            "source": item["id"],
            "quote": "Board meeting approved 12 seats.",
        }
        return SimpleNamespace(content=json.dumps([claim]))

    fake = SimpleNamespace(llm=SimpleNamespace(invoke=respond))
    monkeypatch.setattr("src.core.orchestrator.JarvisOrchestrator", lambda **_: fake)
    downloads = {}
    original_download = streamlit.download_button

    def capture(label, *args, **kwargs):
        if label == "Download Word brief":
            downloads[label] = kwargs["data"]
        return original_download(label, *args, **kwargs)

    monkeypatch.setattr("streamlit.download_button", capture)
    page = AppTest.from_file(str(path), default_timeout=30).run()
    assert not page.exception
    next(field for field in page.text_input if field.label.endswith("API Key")).set_value("fixture-key").run()
    assert not page.exception
    next(field for field in page.text_input if field.label == "Question about your uploaded documents").set_value(
        "How many seats were approved?"
    )
    next(button for button in page.button if button.label == "Find an answer").click().run()
    assert not page.exception
    assert any("board.txt" in item.value for item in page.markdown)
    [download] = page.get("download_button")
    assert download.proto.label == "Download Word brief"
    assert download.proto.url
    document = Document(BytesIO(downloads["Download Word brief"]))
    assert any("board.txt" in paragraph.text for paragraph in document.paragraphs)
