"""Streamlit document library, evidence and export views."""

import streamlit as st

from src.assistant.workspace_tools import render_word_document
from src.tools.doc_rag import NO_DOCUMENT_ANSWER, answer_document_question
from src.tools.document_library import DocumentLibrary


def choose_collection(library: DocumentLibrary, uploads: list) -> tuple[str, list]:
    with st.sidebar.expander("Document collections"):
        collections = library.collections()
        selected = st.selectbox(
            "Active collection",
            ["", *collections],
            format_func=lambda item: f"{collections[item]} · {item[:6]}" if item else "Current uploads",
        )
        if uploads and not selected:
            name = st.text_input("Collection name")
            if st.button("Save uploads as a collection"):
                try:
                    library.save(name, uploads)
                    st.success("Collection saved. Select it to open it.")
                except ValueError as exc:
                    st.error(str(exc))
        if selected and st.checkbox("Confirm deletion of this collection and its saved briefs"):
            if st.button("Delete collection"):
                library.delete(selected)
                st.rerun()
    return selected, library.files(selected) if selected else uploads


def _download_brief(question: str, answer: str, key: str) -> None:
    st.download_button(
        "Download Word brief",
        data=render_word_document(question, answer),
        file_name="document-brief.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        key=key,
    )


def render_document_panel(model, top_k: int, guardrails: bool, library: DocumentLibrary, collection: str) -> None:
    if st.session_state.vector_store is not None:
        with st.container():
            st.subheader("Ask uploaded documents")
            with st.form("grounded_document_question"):
                question = st.text_input("Question about your uploaded documents")
                submitted = st.form_submit_button("Find an answer")
            if submitted and question.strip():
                try:
                    with st.spinner("Finding supporting passages..."):
                        answer = answer_document_question(
                            st.session_state.vector_store,
                            question,
                            model,
                            top_k=top_k,
                            enable_guardrails=guardrails,
                        )
                    st.session_state.document_brief = (st.session_state.processed_file_hash, question, answer)
                except Exception as exc:
                    st.session_state.pop("document_brief", None)
                    st.error(f"Document question failed: {exc}")
            brief = st.session_state.get("document_brief")
            if brief and brief[0] == st.session_state.processed_file_hash:
                _, question, answer = brief
                main, separator, evidence = answer.partition("\n\n## Sources\n\n")
                st.markdown(main)
                if separator:
                    with st.expander("Inspect source excerpts"):
                        st.markdown(evidence)
                if answer != NO_DOCUMENT_ANSWER:
                    _download_brief(question, answer, "grounded_brief")
                    if collection and st.button("Save brief to collection"):
                        library.save_brief(collection, question, answer)
                        st.success("Brief saved.")
    if collection:
        briefs = library.briefs(collection)
        if briefs:
            with st.expander("Saved briefs"):
                choices = {brief_id: (question, answer) for brief_id, question, answer in briefs}
                selected = st.selectbox("Saved brief", list(choices), format_func=lambda item: choices[item][0])
                question, answer = choices[selected]
                st.markdown(answer)
                _download_brief(question, answer, "saved_brief")
