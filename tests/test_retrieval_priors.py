"""Metadata priors of the hybrid retriever: source authority and edition recency."""

from retrieval.hybrid_retriever import HybridRetriever
from retrieval.query_analysis import analyze_query

_HANDBOOK = {"title": "HANDBOOK 2025-26-Final", "category": "general", "year": 2025}
_REGULATIONS = {"title": "Program (BTech and MTech) Regulations", "category": "general", "year": 2009}
_AGENDA = {"title": "13th BoG Agenda", "category": "bog_agenda", "year": 2022}
_SENATE = {"title": "Senate 45th Agenda", "category": "senate", "year": 2021}
_SYLLABUS = {"title": "CSE syllabus", "category": "syllabus", "year": 2024}
_FEES_OLD = {"title": "B. Tech. Fees Structure (2024-28) Batch", "category": "fees", "year": 2024}
_FEES_NEW = {"title": "B.Teh. (4 year) fee structure AY 2026-27", "category": "fees", "year": 2026}


def _retriever():
    meta = [_HANDBOOK, _REGULATIONS, _AGENDA, _SENATE, _SYLLABUS, _FEES_OLD, _FEES_NEW,
            {"title": "old", "category": "bog_agenda", "year": 2006}]
    return HybridRetriever(faiss_retriever=None, bm25_retriever=None, metadata=meta)


def test_source_kind_separates_meeting_records_from_standing_documents():
    kind = HybridRetriever.source_kind
    assert kind(_AGENDA) == kind(_SENATE) == "meeting"
    assert kind(_HANDBOOK) == kind(_REGULATIONS) == kind(_FEES_NEW) == "standing"
    assert kind(_SYLLABUS) == "other"


def test_rule_questions_prefer_current_documents_over_meeting_records():
    r = _retriever()
    intent = analyze_query("What is the grading system and grade points?")
    assert not intent.about_meetings
    assert r.rerank_prior(_HANDBOOK, intent) > r.rerank_prior(_SYLLABUS, intent) > r.rerank_prior(_AGENDA, intent)
    assert r.prior(_HANDBOOK, intent) > r.prior(_SYLLABUS, intent) > r.prior(_AGENDA, intent)


def test_questions_about_meetings_get_no_authority_prior():
    r = _retriever()
    for q in ("What did the 42nd BoG approve?", "senate minutes on attendance", "Which agenda item revised fees?"):
        intent = analyze_query(q)
        assert intent.about_meetings, q
        assert r.authority(_AGENDA, intent, 1.0, -1.0) == 0.0
        assert r.authority(_HANDBOOK, intent, 1.0, -1.0) == 0.0


def test_newer_fee_structure_wins_unless_a_year_is_asked_for():
    r = _retriever()
    undated = analyze_query("What is the hostel seat rent in the B.Tech fee structure?")
    assert r.rerank_prior(_FEES_NEW, undated) > r.rerank_prior(_FEES_OLD, undated)
    dated = analyze_query("B.Tech fee structure for the 2024 batch")
    assert r.rerank_prior(_FEES_OLD, dated) > r.rerank_prior(_FEES_NEW, dated)


class _FakeSearch:
    def __init__(self, order):
        self.order = order

    def search(self, query, top_k):
        return self.order[:top_k]


def test_standing_documents_get_reserved_candidate_slots_when_crowded_out():
    # 100 meeting-record chunks outrank the one Handbook chunk in both retrievers.
    meta = [dict(_AGENDA, id=i) for i in range(100)] + [dict(_HANDBOOK, id=100)]
    order = list(range(101))
    r = HybridRetriever(_FakeSearch(order), _FakeSearch(order), meta)
    rule = analyze_query("What are the grade points?")
    candidates = r.retrieve("What are the grade points?", top_k=30, intent=rule)
    assert len(candidates) == 30 and 100 in candidates

    meeting = analyze_query("What did the BoG decide on grade points?")
    assert 100 not in r.retrieve("What did the BoG decide on grade points?", top_k=30, intent=meeting)


def test_institute_name_is_stripped_from_search_queries():
    from retrieval.query_analysis import strip_institute_name as strip

    assert strip("What is the grading system and grade points at NIT Kurukshetra?") == "What is the grading system and grade points"
    assert strip("NIT KKR fee kitni hai") == "fee kitni hai"
    assert strip("nitkkr hostel rules") == "hostel rules"
    # Nothing left to search for: keep the question as asked.
    assert strip("About National Institute of Technology, Kurukshetra") == "About National Institute of Technology, Kurukshetra"
    assert strip("Kurukshetra University vs NIT") == "Kurukshetra University vs NIT"


def test_positive_priors_only_reorder_relevant_passages():
    from retrieval.reranker import PRIOR_RELEVANCE_FLOOR, scaled_prior

    assert scaled_prior(0.06, 0.9) == 0.06
    assert scaled_prior(0.06, 0.02) < 0.01          # an unrelated standing document is not lifted
    assert scaled_prior(-0.04, 0.02) == -0.04        # penalties are never softened
    assert scaled_prior(0.06, PRIOR_RELEVANCE_FLOOR) == 0.06


class _FakeCrossEncoder:
    def predict(self, pairs, **_):
        import numpy as np

        # Only the Handbook passage is relevant.
        return np.array([0.9 if "HANDBOOK" in text else 0.1 for _, text in pairs])


def test_reserved_standing_documents_reach_the_reranker_for_calendar_questions():
    from retrieval.reranker import DocumentReranker

    meta = [dict(_AGENDA, id=i, header="agenda", text="x") for i in range(100)]
    meta.append(dict(_HANDBOOK, id=100, header="HANDBOOK 2025-26", text="x"))
    order = list(range(101))
    r = HybridRetriever(_FakeSearch(order), _FakeSearch(order), meta)
    question = "When do holidays start in the academic calendar?"
    candidates = r.retrieve(question)  # the default budget, as in production
    assert len(candidates) == r.get_top_k(question) == 40 and candidates[-1] == 100

    reranker = DocumentReranker.__new__(DocumentReranker)  # no model download
    reranker.model = _FakeCrossEncoder()
    ranked = reranker.rerank(question, candidates, meta)
    assert len(ranked) == 40 and ranked[0]["id"] == 100


def test_small_candidate_budgets_are_respected():
    meta = [dict(_AGENDA, id=i) for i in range(50)] + [dict(_HANDBOOK, id=50 + i) for i in range(20)]
    order = list(range(70))
    r = HybridRetriever(_FakeSearch(order), _FakeSearch(order), meta)
    assert len(r.retrieve("What are the grade points?", top_k=5)) == 5
