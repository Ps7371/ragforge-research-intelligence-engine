"""Offline tests for the collection helpers (no network access)."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from src import collect_papers as cp


def test_quotas_sum_to_50():
    assert cp.FULL_TARGET == 50
    assert {k: t.target for k, t in cp.TOPICS.items()} == {
        "llm": 10, "rag": 10, "ml": 8, "dl": 7, "nlp_ir": 8, "agents_eval": 7,
    }
    assert set(cp.PROCESS_ORDER) == set(cp.REPORT_ORDER) == set(cp.TOPICS)


def _collector_with(counts):
    c = cp.Collector({k: t.target for k, t in cp.TOPICS.items()}, delay=3.0)
    n = 0
    for topic, k in counts.items():
        for _ in range(k):
            n += 1
            c.records[f"x{n}"] = {"topic": topic}
    return c


def test_surplus_kept_and_total_cap_stops_collection():
    # 12 LLM papers (2 over quota) + exactly enough elsewhere to reach 50 in total
    c = _collector_with({"llm": 12, "rag": 10, "ml": 8, "dl": 7, "nlp_ir": 8, "agents_eval": 5})
    assert len(c.records) == 50 and c.total_reached()
    assert not c.needs_more("agents_eval")  # short, but the overall total is reached: stop


def test_needs_more_below_total():
    c = _collector_with({"llm": 10, "rag": 3})
    assert not c.needs_more("llm")
    assert c.needs_more("rag")


@pytest.mark.parametrize(
    "short_id, expected",
    [
        ("2107.05580v2", ("2107.05580", "v2")),
        ("2107.05580", ("2107.05580", "")),
        ("quant-ph/0201082v1", ("quant-ph/0201082", "v1")),
    ],
)
def test_split_arxiv_id(short_id, expected):
    assert cp.split_arxiv_id(short_id) == expected


def test_pdf_filename_is_filesystem_safe():
    assert cp.pdf_filename("quant-ph/0201082", "v1") == "quant-ph_0201082v1.pdf"


def test_topic_relevance_filter():
    rag = cp.TOPICS["rag"]
    assert rag.is_relevant("Accelerating Retrieval-Augmented Generation", "")
    assert not rag.is_relevant("Protein folding with diffusion", "We fold proteins.")


def test_validate_pdf_rejects_bad_files(tmp_path):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    html = tmp_path / "html.pdf"
    html.write_bytes(b"<html>" + b"x" * 10_000 + b"</html>")
    truncated = tmp_path / "trunc.pdf"
    truncated.write_bytes(b"%PDF-1.5\n" + b"x" * 10_000)
    for bad in (empty, html, truncated):
        with pytest.raises(cp.InvalidPDFError):
            cp.validate_pdf(bad)


def _result(**overrides):
    base = dict(
        title="A  Title\nwrapped", summary="An abstract.", published=datetime(2024, 1, 1, tzinfo=timezone.utc),
        updated=datetime(2024, 1, 2, tzinfo=timezone.utc), primary_category="cs.CL",
        pdf_url="http://arxiv.org/pdf/2401.00001v1", categories=["cs.CL"],
        authors=[SimpleNamespace(name="Ada Lovelace")], get_short_id=lambda: "2401.00001v1",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_extract_metadata_ok():
    meta = cp.extract_metadata(_result())
    assert meta["arxiv_id"] == "2401.00001" and meta["version"] == "v1"
    assert meta["title"] == "A Title wrapped"
    assert meta["authors"] == ["Ada Lovelace"]


@pytest.mark.parametrize("field", ["title", "summary", "authors", "pdf_url", "primary_category"])
def test_extract_metadata_rejects_missing_fields(field):
    empty = [] if field == "authors" else ""
    with pytest.raises(cp.MissingMetadataError):
        cp.extract_metadata(_result(**{field: empty}))
