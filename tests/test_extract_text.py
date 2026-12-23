"""Tests for src/extract_text.py. PDFs are generated on the fly; no network, no real corpus."""

import hashlib
import json
from pathlib import Path

import pytest

from src import extract_text as et

SENTENCE = "Retrieval-augmented generation grounds language model answers in retrieved passages."


def make_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Write a minimal valid PDF. Each page is a list of text lines ([] = blank page)."""
    objs: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font_obj = 3 + 2 * n
    for i, lines in enumerate(pages):
        content_id = 4 + 2 * i
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_obj} 0 R >> >> >>".encode()
        )
        ops = []
        for j, line in enumerate(lines):
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"BT /F1 10 Tf 40 {750 - 12 * j} Td ({esc}) Tj ET")
        stream = "\n".join(ops).encode("latin-1")
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


def text_page(tag: str, lines: int = 30) -> list[str]:
    return [f"{tag} line {i}: {SENTENCE}" for i in range(lines)]


def record(arxiv_id: str, version: str = "v1", **extra) -> dict:
    rec = {
        "arxiv_id": arxiv_id, "version": version, "title": f"Paper {arxiv_id}",
        "authors": ["A. Author"], "abstract": "An abstract.", "published": "2024-01-01T00:00:00+00:00",
        "updated": "2024-01-01T00:00:00+00:00", "primary_category": "cs.CL", "categories": ["cs.CL"],
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}{version}", "topic": "rag",
        "topic_label": "Retrieval-Augmented Generation",
    }
    rec.update(extra)
    return rec


@pytest.fixture
def workspace(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    return SimpleWorkspace(tmp_path, raw)


class SimpleWorkspace:
    def __init__(self, root: Path, raw: Path):
        self.root, self.raw = root, raw
        self.metadata = root / "papers_metadata.json"
        self.out = root / "extracted"
        self.report = root / "extraction_report.json"

    def write_metadata(self, records: list[dict]) -> None:
        self.metadata.write_text(json.dumps({"total_papers": len(records), "papers": records}), encoding="utf-8")

    def run(self) -> dict:
        return et.run_extraction(self.raw, self.metadata, self.out, self.report, project_root=self.root)


def doc_by_id(report: dict, arxiv_id: str) -> dict:
    return next(d for d in report["documents"] if d["arxiv_id"] == arxiv_id)


# --------------------------------------------------------------------------- #
def test_successful_extraction_preserves_pages_and_metadata(workspace):
    make_pdf(workspace.raw / "2401.00001v1.pdf", [text_page("alpha"), text_page("beta")])
    workspace.write_metadata([record("2401.00001")])
    report = workspace.run()

    d = doc_by_id(report, "2401.00001")
    assert d["status"] == et.OK
    assert d["page_count"] == 2 and d["empty_page_count"] == 0
    assert d["char_count"] > et.MIN_DOC_CHARS

    doc = json.loads((workspace.out / "2401.00001v1.json").read_text(encoding="utf-8"))
    assert [p["page"] for p in doc["pages"]] == [1, 2]  # page boundaries preserved
    assert "alpha line 0" in doc["pages"][0]["text"] and "beta line 0" not in doc["pages"][0]["text"]
    assert "beta line 0" in doc["pages"][1]["text"]
    assert doc["metadata"]["title"] == "Paper 2401.00001"  # document metadata carried over
    assert doc["extraction"]["page_count"] == 2


def test_empty_page_is_detected_but_boundaries_kept(workspace):
    make_pdf(workspace.raw / "2401.00002v1.pdf", [text_page("a"), [], text_page("c")])
    workspace.write_metadata([record("2401.00002")])
    d = doc_by_id(workspace.run(), "2401.00002")
    assert d["status"] == et.OK
    assert d["empty_page_count"] == 1 and d["empty_page_numbers"] == [2]
    doc = json.loads((workspace.out / "2401.00002v1.json").read_text(encoding="utf-8"))
    assert len(doc["pages"]) == 3 and doc["pages"][1]["empty"] is True


def test_pdf_without_text_is_insufficient(workspace):
    make_pdf(workspace.raw / "2401.00003v1.pdf", [[], [], []])
    workspace.write_metadata([record("2401.00003")])
    d = doc_by_id(workspace.run(), "2401.00003")
    assert d["status"] == et.INSUFFICIENT
    assert d["empty_page_count"] == 3 and d["char_count"] == 0
    assert any("insufficient" in w for w in d["warnings"])


def test_corrupt_pdf_fails_without_stopping_the_run(workspace):
    (workspace.raw / "2401.00004v1.pdf").write_bytes(b"")  # zero-byte file
    make_pdf(workspace.raw / "2401.00005v1.pdf", [text_page("good")])
    workspace.write_metadata([record("2401.00004"), record("2401.00005")])
    report = workspace.run()
    assert doc_by_id(report, "2401.00004")["status"] == et.FAILED
    assert doc_by_id(report, "2401.00005")["status"] == et.OK
    assert not (workspace.out / "2401.00004v1.json").exists()
    assert (workspace.out / "2401.00005v1.json").exists()
    assert report["summary"]["failed"] == 1 and report["summary"]["ok"] == 1


def test_missing_pdf_is_reported_not_fatal(workspace):
    make_pdf(workspace.raw / "2401.00006v1.pdf", [text_page("here")])
    workspace.write_metadata([record("2401.00006"), record("2401.99999")])
    report = workspace.run()
    missing = doc_by_id(report, "2401.99999")
    assert missing["status"] == et.MISSING_PDF and missing["output_path"] is None
    assert doc_by_id(report, "2401.00006")["status"] == et.OK
    assert report["summary"]["missing_pdf"] == 1


def test_metadata_matched_by_arxiv_id_and_unmatched_pdf_reported(workspace):
    make_pdf(workspace.raw / "2401.00007v2.pdf", [text_page("x")])
    make_pdf(workspace.raw / "2401.77777v1.pdf", [text_page("orphan")])  # no metadata record
    workspace.write_metadata([record("2401.00007", version="v2", title="Matched Title")])
    report = workspace.run()
    doc = json.loads((workspace.out / "2401.00007v2.json").read_text(encoding="utf-8"))
    assert doc["arxiv_id"] == "2401.00007" and doc["metadata"]["title"] == "Matched Title"
    assert report["unmatched_pdfs"] == ["raw/2401.77777v1.pdf"]
    assert not (workspace.out / "2401.77777v1.json").exists()  # never extracted without metadata


def test_old_style_arxiv_id_from_filename():
    assert et.parse_pdf_filename(Path("quant-ph_0201082v1.pdf")) == ("quant-ph/0201082", "v1")
    assert et.parse_pdf_filename(Path("2306.03314v1.pdf")) == ("2306.03314", "v1")


def test_version_mismatch_is_a_warning(workspace):
    make_pdf(workspace.raw / "2401.00008v1.pdf", [text_page("x")])
    workspace.write_metadata([record("2401.00008", version="v3")])
    d = doc_by_id(workspace.run(), "2401.00008")
    assert d["status"] == et.OK and any("version" in w for w in d["warnings"])


def test_outputs_created_inputs_untouched_and_rerun_is_identical(workspace):
    pdf = make_pdf(workspace.raw / "2401.00009v1.pdf", [text_page("p1"), text_page("p2")])
    workspace.write_metadata([record("2401.00009")])
    before = (hashlib.sha256(pdf.read_bytes()).hexdigest(), workspace.metadata.read_bytes())

    workspace.run()
    out_file = workspace.out / "2401.00009v1.json"
    assert out_file.is_file() and workspace.report.is_file()
    first = out_file.read_bytes()
    report = json.loads(workspace.report.read_text(encoding="utf-8"))
    assert {"generated_at", "summary", "documents", "thresholds"} <= report.keys()
    assert report["documents"][0]["output_path"] == "extracted/2401.00009v1.json"

    workspace.run()  # repeatable: same inputs -> byte-identical document output
    assert out_file.read_bytes() == first
    assert not list(workspace.out.glob("*.tmp"))

    assert (hashlib.sha256(pdf.read_bytes()).hexdigest(), workspace.metadata.read_bytes()) == before


def test_duplicate_metadata_ids_are_rejected(workspace):
    workspace.write_metadata([record("2401.00010"), record("2401.00010")])
    with pytest.raises(ValueError):
        workspace.run()


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("e\ufb03cient \ufb01ne-tuning", "efficient fine-tuning"),  # ligatures
        ("a  lot \t of   space  \n\n\n\nnext", "a lot of space\n\nnext"),
        ("retrie-\nval model", "retrieval model"),  # end-of-line hyphenation joined
        ("state-of-the-art", "state-of-the-art"),  # real hyphens untouched
        ("x\u00adyz zero\u200bwidth", "xyz zerowidth"),
        ("glyph (cid:123)(cid:45) lost", "glyph lost"),
        ("loss = \u2211 p(x) \u00b7 log q(x)", "loss = \u2211 p(x) \u00b7 log q(x)"),  # math kept
    ],
)
def test_clean_text_is_conservative(raw, expected):
    assert et.clean_text(raw)[0] == expected
