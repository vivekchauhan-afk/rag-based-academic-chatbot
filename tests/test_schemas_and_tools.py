"""Tests for Pydantic schemas, educational tools, ingestion, and retrieval components."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from ingestion.chunk_data import MAX_WORDS, chunk_documents, split_table_block
from ingestion.extract_data import process_html_files
from pipeline.context_builder import ContextBuilder
from retrieval.bm25_retriever import BM25Retriever, tokenize_text
from schemas.chat import ChatRequest
from schemas.documents import DocumentChunk
from tools.academic_tools import EducationalToolkit


def test_chat_request_pydantic_validation():
    req = ChatRequest(question="  What is the hostel fee?  ")
    assert req.question == "What is the hostel fee?"

    with pytest.raises(ValidationError):
        ChatRequest(question="   ")

    with pytest.raises(ValidationError):
        ChatRequest(question="a" * 2000)


def test_attendance_and_cgpa_tools():
    out_below = EducationalToolkit.check_attendance_eligibility(
        {"attended_classes": 30, "total_classes": 45, "required_percentage": 75.0}
    )
    assert '"meets_requirement":false' in out_below.replace(" ", "")
    assert '"classes_needed_to_reach_target":15' in out_below.replace(" ", "")

    out_above = EducationalToolkit.check_attendance_eligibility(
        {"attended_classes": 40, "total_classes": 45, "required_percentage": 75.0}
    )
    assert '"meets_requirement":true' in out_above.replace(" ", "")
    assert '"classes_can_miss_safely":8' in out_above.replace(" ", "")

    cgpa_out = EducationalToolkit.convert_cgpa_summary({"cgpa": 8.5, "conversion_factor": 9.5})
    assert "80.75" in cgpa_out


def test_download_and_navigation_tools():
    toolkit = EducationalToolkit(
        hybrid_retriever=None,
        reranker=None,
        context_builder=ContextBuilder(),
        metadata=[],
        document_urls=[
            {
                "filename": "Academic-Calendar-2025-26.pdf",
                "url": "https://nitkkr.ac.in/cal.pdf",
                "title": "Academic Calendar 2025-26",
            },
            {
                "filename": "Hostel-Fee-Structure.pdf",
                "url": "https://nitkkr.ac.in/hostel.pdf",
                "title": "Hostel Fee Structure",
            },
        ],
        navigation_pages=[
            {
                "parent_title": "Academics",
                "parent_url": "https://nitkkr.ac.in/academics/",
                "title": "Training and Placement Cell",
                "url": "https://nitkkr.ac.in/placement/",
            }
        ],
    )

    _, downloads = toolkit.find_official_downloads({"query": "download academic calendar", "max_results": 5})
    assert len(downloads) == 1
    assert downloads[0].filename == "Academic-Calendar-2025-26.pdf"

    # Ensure short alias "cal" does NOT false-match "Medical-facility-page.pdf"
    _, no_medical_fp = toolkit.find_official_downloads({"query": "academic calendar", "max_results": 5})
    assert all("Medical" not in d.filename for d in no_medical_fp)

    # Generic "download" without keywords must NOT dump every file unranked
    _, generic_downloads = toolkit.find_official_downloads({"query": "download", "max_results": 1})
    assert len(generic_downloads) == 1

    _, nav = toolkit.navigate_institute_website({"query": "placement cell", "max_results": 3})
    assert len(nav) == 1
    assert nav[0].url == "https://nitkkr.ac.in/placement/"


def _site(pages):
    return EducationalToolkit(hybrid_retriever=None, reranker=None, context_builder=ContextBuilder(), metadata=[],
                              document_urls=[], navigation_pages=pages)


def _page(title, url):
    return {"parent_title": "", "parent_url": "", "title": title, "url": url}


def test_navigation_prefers_the_section_page_over_notices():
    toolkit = _site([
        _page("Notice reg. hostel seat rent", "https://nitkkr.ac.in/notice-hostel-seat-rent/"),
        _page("Hostels", "https://nitkkr.ac.in/hostels-3/"),
        _page("Hostels", "https://nitkkr.ac.in/photo-gallery/?album=7365"),  # same anchor text, unrelated URL
        _page("Admission", "https://nitkkr.ac.in/ccn/"),
    ])
    _, nav = toolkit.navigate_institute_website({"query": "where is the hostel page on the website", "max_results": 3})
    assert nav[0].url == "https://nitkkr.ac.in/hostels-3/"  # plural folding: "hostel" matches "Hostels"
    assert [n.title for n in nav].count("Hostels") == 1  # one card per title
    assert all("ccn" not in n.url for n in nav)  # "is" must not match "Admission"


def test_navigation_understands_synonyms_site_spelling_and_hinglish():
    toolkit = _site([
        _page("Hostel Charges (Mess, Electricity etc.) for 2025 Batch", "https://nitkkr.ac.in/hostel-charges-2025/"),
        _page("Academic Calender for AY 2025-26", "https://nitkkr.ac.in/academic-calender/"),
        _page("Kayakalp Committee", "https://nitkkr.ac.in/kayakalp/"),
    ])
    _, fee = toolkit.navigate_institute_website({"query": "hostel fee kitna hai?", "max_results": 3})
    assert fee[0].url == "https://nitkkr.ac.in/hostel-charges-2025/"  # fee ~ charges; kitna/hai are filler
    _, cal = toolkit.navigate_institute_website({"query": "academic calendar", "max_results": 3})
    assert cal[0].url == "https://nitkkr.ac.in/academic-calender/"  # the site's own spelling
    assert all("kayakalp" not in n.url for n in fee + cal)


def test_downloads_need_a_distinctive_match_and_drop_weak_tails():
    toolkit = EducationalToolkit(
        hybrid_retriever=None, reranker=None, context_builder=ContextBuilder(), metadata=[], navigation_pages=[],
        document_urls=[
            {"filename": "LAF-for-Absenteeism.pdf", "url": "https://nitkkr.ac.in/laf.pdf", "title": "Leave Application Form"},
            {"filename": "Medical-reimbursement-form.pdf", "url": "https://nitkkr.ac.in/med.pdf", "title": "Medical Form"},
            {"filename": "Training-Placement-Brochure-2023-24.pdf", "url": "https://nitkkr.ac.in/tnp.pdf",
             "title": "T&P Brochure (2023-24)"},
            {"filename": "Placement-Policy_F.pdf", "url": "https://nitkkr.ac.in/pp.pdf", "title": "Placement Policy"},
        ],
    )
    _, none = toolkit.find_official_downloads({"query": "send me the anti ragging affidavit form", "max_results": 5})
    assert none == []  # "form" alone must not return unrelated forms
    _, brochure = toolkit.find_official_downloads({"query": "placement brochure download", "max_results": 5})
    assert [d.title for d in brochure] == ["T&P Brochure (2023-24)"]  # "Placement Policy" is a weak tail


def test_mixed_request_looks_up_only_the_document_clause():
    from retrieval.intent import route_intent

    routed = route_intent("When does the end semester exam start? also send the academic calendar")
    assert routed.lookup_query == "send the academic calendar"
    assert route_intent("download the academic calendar").lookup_query == "download the academic calendar"
    assert route_intent("what is the attendance rule").lookup_query == ""


def test_table_splitting_and_chunk_dedup():
    rows = "\n".join(f"Row {i} | Subject {i} | Credits 4 | Core Course" for i in range(120))
    table_block = f"TABLE DATA\n{rows}"
    split_chunks = split_table_block(table_block, max_words=100)
    assert len(split_chunks) > 1
    for c in split_chunks:
        assert len(c.split()) <= 105
        assert c.startswith("TABLE DATA")

    docs = [
        {"text": "NIT Kurukshetra attendance rule is 75 percent.", "source": "a.pdf", "page": 1, "url": ""},
        {"text": "NIT Kurukshetra attendance rule is 75 percent.", "source": "a.pdf", "page": 1, "url": "https://nitkkr.ac.in/a.pdf"},
    ]
    chunks = chunk_documents(docs, max_words=MAX_WORDS)
    assert len(chunks) == 1
    assert isinstance(chunks[0], DocumentChunk)
    assert chunks[0].url == "https://nitkkr.ac.in/a.pdf"


def test_html_extraction_strips_scripts(tmp_path: Path):
    html_file = tmp_path / "profile.html"
    html_file.write_text(
        "<html><head><style>.x{}</style><script>alert(1)</script></head>"
        "<body><h1>NIT Kurukshetra Institute Profile</h1><p>Established in 1963 as REC.</p></body></html>",
        encoding="utf-8",
    )
    pages = process_html_files(tmp_path, {"profile.html": "https://nitkkr.ac.in/profile/"})
    assert len(pages) == 1
    assert "alert(1)" not in pages[0].text
    assert "Established in 1963" in pages[0].text
    assert pages[0].url == "https://nitkkr.ac.in/profile/"


def test_bm25_punctuation_tokenization_and_context_builder():
    assert tokenize_text("Hello, NIT-Kurukshetra (2025-26)!") == ["hello", "nit", "kurukshetra", "2025", "26"]
    bm25 = BM25Retriever(
        [
            {"source": "rules.pdf", "text": "Minimum attendance requirement is 75% for B.Tech students."},
            {"source": "mess.pdf", "text": "Hostel mess menu and dining timings."},
        ]
    )
    assert bm25.search("attendance requirement?", top_k=2)[0] == 0

    cb = ContextBuilder(max_source_per_file=2, max_content_chunks=3, min_text_length=20)
    docs = [
        {"text": "Chunk one from file A with enough detail.", "source": "A.pdf", "page": 1, "score": 3.2, "url": "u1"},
        {"text": "Chunk two from file A with enough detail.", "source": "A.pdf", "page": 2, "score": 2.9, "url": "u1"},
        {"text": "Chunk three from file A should be skipped by cap.", "source": "A.pdf", "page": 3, "score": 2.5, "url": "u1"},
        {"text": "Chunk one from file B with enough detail.", "source": "B.pdf", "page": 1, "score": 2.1, "url": "u2"},
    ]
    ctx, sources, max_score = cb.build(docs)
    assert max_score == 3.2
    assert len(sources) == 3
    assert "Chunk three" not in ctx


def test_table_piece_is_expanded_to_the_whole_table_on_its_page():
    from pipeline.context_builder import ContextBuilder
    from tools.academic_tools import EducationalToolkit

    caption = "Fee Structure for Students having Annual Family Income Between 1 Lakh to 5 Lakhs"
    head = "| Particulars | 1st Sem | Total |\n|---|---|---|"
    pieces = [
        f"{caption}\n{head}\n| Tuition Fee (per sem) | 20833 | 166664 |\n| Alumni Fund | 2700 | 2700 |",
        f"{caption}\n{head}\n| Seat Rent | 5500 | 44000 |",
        f"{caption}\n{head}\n| Total Fee Hosteller (Triple Seater) | 72233 | 388464 |",
    ]
    meta = [{"id": i + 1, "text": t, "source": "fees.pdf", "page": 2, "is_table": True} for i, t in enumerate(pieces)]
    meta.append({"id": 4, "text": "Other page", "source": "fees.pdf", "page": 3, "is_table": True})
    kit = EducationalToolkit(hybrid_retriever=None, reranker=None, context_builder=ContextBuilder(), metadata=meta,
                             document_urls=[], navigation_pages=[])

    whole = kit.expand_table(dict(meta[1]))["text"]
    assert "20833" in whole and "5500" in whole and "72233" in whole and "Other page" not in whole
    assert whole.count(caption) == 1 and whole.count("| Particulars |") == 1
    # A tight budget keeps the matched piece and its nearest neighbours only.
    assert "5500" in kit.expand_table(dict(meta[1]), max_chars=len(pieces[1]) + 10)["text"]
    assert kit.expand_table({"id": 9, "text": "prose", "is_table": False})["text"] == "prose"
