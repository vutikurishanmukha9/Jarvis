from src.tools.cleaner import sanitize_scraped_content


def test_sanitizer_removes_nested_hidden_elements_and_frames_visible_text():
    html = """
    <main>
        <article><p>Visible article text.</p></article>
        <aside hidden><div><span>Hidden menu.</span></div></aside>
        <section style="display: none"><p>Hidden note.</p></section>
        <template><ul><li>Template placeholder.</li></ul></template>
    </main>
    """

    assert sanitize_scraped_content(html).splitlines() == [
        "[EXTERNAL_WEB_CONTENT_START]",
        "Visible article text.",
        "[EXTERNAL_WEB_CONTENT_END]",
    ]
