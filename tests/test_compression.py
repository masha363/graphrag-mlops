from graphrag_mlops.compression import compress_text
from graphrag_mlops.metrics import count_tokens


def test_short_text_unchanged():
    text = "Google develops search engines."
    assert compress_text("Google", text, 96) == text


def test_budget():
    text = "Google develops search engines. " * 100
    result = compress_text("Google", text, 64)
    assert count_tokens(result) <= 64
    assert result


def test_relevant_sentence():
    text = (
        "Cats are popular pets. "
        "Google faces an antitrust lawsuit. "
        "Flowers grow in gardens. "
    ) * 20

    result = compress_text(
        "Google antitrust lawsuit", text, 20
    )

    assert "Google" in result
    assert "antitrust" in result


def test_empty_text():
    assert compress_text("Google", "", 64) == ""
