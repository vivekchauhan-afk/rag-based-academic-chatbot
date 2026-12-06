"""Intent routing inside the pipeline: fast path for file/page requests, mixed requests, fallbacks."""

from typing import Any, Dict, List

import pytest

import pipeline.rag_pipeline as rag_module
from guardrails.service import GuardrailManager
from pipeline.rag_pipeline import RAGPipeline

DOCS = [
    {"filename": "Academic-Calendar-2025-26.pdf", "url": "https://nitkkr.ac.in/docs/Academic-Calendar-2025-26.pdf",
     "title": "Academic Calendar 2025-26", "year": 2025},
    {"filename": "Hostel-Fee-Structure.pdf", "url": "https://nitkkr.ac.in/docs/Hostel-Fee-Structure.pdf",
     "title": "Hostel Fee Structure", "year": 2025},
]
PAGES = [
    {"parent_title": "Admissions", "parent_url": "https://nitkkr.ac.in/admissions", "title": "Admissions Portal",
     "url": "https://nitkkr.ac.in/admissions/portal"},
]
CHUNKS = [{"text": "End semester examinations begin on 1 December 2025 as per the academic calendar.",
           "source": "Academic-Calendar-2025-26.pdf", "page": 1, "url": DOCS[0]["url"], "doc_type": "pdf",
           "title": "Academic Calendar 2025-26", "year": 2025, "category": "calendar"}]


class FakeHybrid:
    def retrieve(self, query, category=None, intent=None, top_k=None):
        return [0]

    def rerank_prior(self, chunk, intent, category=None):
        return 0.0


class FakeReranker:
    def rerank(self, query, indices, metadata, prior_fn=None):
        return [dict(metadata[i], relevance=0.9, score=0.9) for i in indices]


class CountingLLM:
    def __init__(self, answer: str):
        self.answer, self.calls = answer, 0
        self.messages: List[Dict[str, Any]] = []

    def stream_with_tools(self, messages, tools, tool_executor, max_rounds=3):
        self.calls += 1
        self.messages = messages
        yield {"type": "token", "text": self.answer}
        yield {"type": "done", "text": self.answer}


class FakeWeb:
    def __init__(self, results=None):
        self.results = results or []

    def search(self, query, max_results=5):
        return list(self.results)


@pytest.fixture
def make(monkeypatch, tmp_path):
    monkeypatch.setattr(rag_module, "METADATA_PATH", tmp_path / "none.pkl")
    monkeypatch.setattr(rag_module, "FILE_URLS_PATH", tmp_path / "none.json")
    monkeypatch.setattr(rag_module, "NAVIGATION_PATH", tmp_path / "none2.json")

    def _make(answer="Exams begin on 1 December 2025 [1].", web_results=None):
        guard = GuardrailManager(groq_client=None)
        guard._groq_client = None
        llm = CountingLLM(answer)
        pipe = RAGPipeline(llm=llm, guardrails=guard, load_models=False, web_search=FakeWeb(web_results))
        pipe.toolkit.document_urls = DOCS
        pipe.toolkit.navigation_pages = PAGES
        pipe.toolkit.metadata = CHUNKS
        pipe.toolkit.hybrid_retriever = FakeHybrid()
        pipe.toolkit.reranker = FakeReranker()
        return pipe, llm

    return _make


def test_pure_download_request_returns_links_without_llm(make):
    pipe, llm = make()
    events = list(pipe.ask_stream("download academic calendar pdf"))
    final = events[-1]["response"]
    assert llm.calls == 0
    assert final.intent == "download"
    assert final.downloads[0].url == DOCS[0]["url"]
    assert "[Download](https://nitkkr.ac.in/docs/Academic-Calendar-2025-26.pdf)" in final.answer
    assert any(e["type"] == "intent" and e["intent"] == "download" for e in events)


def test_pure_navigation_request_returns_page_links(make):
    pipe, llm = make()
    final = pipe.ask("take me to the admissions portal page")
    assert llm.calls == 0 and final.intent == "navigate"
    assert final.navigation[0].url == PAGES[0]["url"]


def test_mixed_request_answers_and_attaches_files(make):
    pipe, llm = make()
    final = pipe.ask("When do end semester exams start? Also send the academic calendar pdf")
    assert llm.calls == 1
    assert final.intent == "download"
    assert final.downloads and "1 December 2025" in final.answer
    assert "buttons" in llm.messages[-1]["content"] or any("buttons" in m["content"] for m in llm.messages)


def test_download_with_no_match_falls_back_to_full_answer(make):
    pipe, llm = make(web_results=[])
    final = pipe.ask("download the convocation photography consent pdf")
    assert final.downloads == []
    assert llm.calls == 1  # no file found -> normal grounded answer instead of an empty list


def test_download_without_file_points_to_the_official_page(make):
    pipe, llm = make(web_results=[])
    pipe.toolkit.document_urls = []  # the file itself was never crawled, but its page was
    pipe.toolkit.navigation_pages = PAGES + [{"parent_title": "", "parent_url": "", "title": "Academic Calendar",
                                              "url": "https://nitkkr.ac.in/academic-calender/"}]
    final = pipe.ask("download the academic calendar pdf")
    assert llm.calls == 0 and final.downloads == []
    assert final.navigation[0].url == "https://nitkkr.ac.in/academic-calender/"
    assert "could not find a direct download" in final.answer


def test_llm_is_told_not_to_substitute_another_document(make):
    pipe, llm = make(web_results=[])
    pipe.toolkit.document_urls = []
    pipe.ask("download the convocation photography consent pdf")
    assert llm.calls == 1
    assert any("Never present a different document" in m["content"] for m in llm.messages)


def test_invented_official_links_are_removed_but_evidence_links_kept(make):
    pipe, _ = make(answer=("Exams begin on 1 December 2025 [1]. Calendar: "
                           "https://nitkkr.ac.in/docs/Academic-Calendar-2025-26.pdf and the "
                           "[exam page](https://nitkkr.ac.in/exams-2025/)."))
    final = pipe.ask("When do end semester exams start at NIT Kurukshetra?")
    assert "https://nitkkr.ac.in/docs/Academic-Calendar-2025-26.pdf" in final.answer  # from the passage
    assert "exams-2025" not in final.answer and "exam page" in final.answer  # made up: link dropped


def test_unanswered_question_suggests_closest_official_pages(make):
    pipe, _ = make(answer="I could not find this information in the available official documents.")
    pipe.toolkit.navigation_pages = PAGES + [{"parent_title": "", "parent_url": "", "title": "Hostels",
                                              "url": "https://nitkkr.ac.in/hostels-3/"}]
    final = pipe.ask("hostel fee kitna hai?")
    assert final.sources == []
    assert [n.url for n in final.navigation] == ["https://nitkkr.ac.in/hostels-3/"]


def test_answers_resting_only_on_meeting_records_carry_a_caveat(make):
    pipe, _ = make(answer="Students below 50% attendance must repeat the course [1].")
    pipe.toolkit.metadata = [dict(CHUNKS[0], source="36-th-senate-agenda_compressed-part-2.pdf",
                                  text="Students having attendance less than 50% have to repeat the course.")]
    final = pipe.ask("What is the attendance rule at NIT Kurukshetra?")
    assert final.answer.rstrip().endswith("Dean (Academic) office.*")

    pipe2, _ = make()  # cited source is the academic calendar itself: no caveat
    assert "meeting records" not in pipe2.ask("When do end semester exams start at NIT Kurukshetra?").answer


def test_model_citation_formats_are_normalized(make):
    pipe, _ = make(answer="Exams begin on 1 December 2025 【1†L1-L4】.")
    final = pipe.ask("When do end semester exams start at NIT Kurukshetra?")
    assert "[1]" in final.answer and "【" not in final.answer
    assert final.sources and final.sources[0].citation == 1


def test_latest_download_includes_newly_uploaded_pdf_from_live_site(make):
    fresh = {"title": "Academic Calendar 2026-27 (revised)",
             "url": "https://nitkkr.ac.in/wp-content/uploads/2026/07/Academic-Calendar-2026-27.pdf",
             "text": "Revised calendar", "doc_date": "2026-07-01"}
    pipe, llm = make(web_results=[fresh])
    final = pipe.ask("download the latest academic calendar")
    assert final.downloads[0].url == fresh["url"]  # newest upload first, before the index is refreshed


def test_foreign_links_from_the_model_are_removed(make):
    pipe, _ = make(answer="Exams start on 1 December 2025 [1]. Details: https://evil.example.com/calendar")
    final = pipe.ask("When do end semester exams start at NIT Kurukshetra?")
    assert "evil.example.com" not in final.answer
