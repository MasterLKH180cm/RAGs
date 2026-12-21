"""Safety gates do not require optional inference or parsing dependencies."""
import pytest
from scripts.docling_import import convert
from scripts.score_ragas import ids

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("values", ["a", [True], ["x"*129], ["a"]*1001, [""]])
def test_invalid_ragas_document_ids(values):
    with pytest.raises(ValueError):
        ids(values)


def test_id_overlap_is_set_based():
    assert ids(["a", "b", "a"]) == ["a", "b"]


@pytest.mark.parametrize("suffix,content,ocr", [("md", b"", False), ("md", b"x", True),
                                                ("exe", b"x", False), ("pdf", b"x"*2_000_001, False)],
                         ids=["empty", "wrong-ocr-format", "unsupported", "over-limit"])
def test_docling_rejects_before_parser(tmp_path, suffix, content, ocr):
    path = tmp_path / ("fixture." + suffix)
    path.write_bytes(content)
    with pytest.raises(ValueError):
        convert(path, "test", "fixture", ocr=ocr)


def test_refusal_and_invalid_content_never_reach_judge():
    import asyncio
    from scripts.score_ragas import faithfulness

    assert asyncio.run(faithfulness("test", {"supported": False}, judge=None)) is None
    with pytest.raises(ValueError):
        asyncio.run(faithfulness("test", {"supported": True, "citations": [], "answer": "claim"}, judge=None))
