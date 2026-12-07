"""Intent router: file vs page vs answer vs calculation, including mixed and Hinglish requests."""

import pytest

from retrieval.intent import route_intent

# (question, primary, wants_download, wants_navigation, wants_answer)
CASES = [
    # Pure download requests -> fast path with files, no essay.
    ("Download academic calendar 2025", "download", True, False, False),
    ("academic calendar pdf", "download", True, False, False),
    ("give me the hostel fee structure pdf", "download", True, False, False),
    ("placement brochure download", "download", True, False, False),
    ("send me the scholarship application form pdf", "download", True, False, False),
    ("pdf link of the latest date sheet", "download", True, False, False),
    ("calendar ki pdf bhejo", "download", True, False, False),
    ("send me the academic calendar", "download", True, False, False),
    ("give me the anti ragging affidavit form", "download", True, False, False),
    # Pure navigation requests.
    ("take me to the admissions page", "navigate", False, True, False),
    ("library website link", "navigate", False, True, False),
    ("ERP login portal", "navigate", False, True, False),
    ("open the computer engineering department page", "navigate", False, True, False),
    ("placement statistics page", "navigate", False, True, False),
    ("hostel page", "navigate", False, True, False),
    # Information questions.
    ("What is the minimum attendance required for B.Tech?", "information", False, False, True),
    ("When does the even semester start?", "information", False, False, True),
    ("hostel fee kitni hai", "information", False, False, True),
    ("Tell me about the placement record of CSE", "information", False, False, True),
    ("Who is the director of NIT Kurukshetra", "information", False, False, True),
    ("eligibility for M.Tech admission", "information", False, False, True),
    # Mixed: answer plus file / page.
    ("When do end semester exams start? Also send the date sheet pdf", "download", True, False, True),
    ("What is the hostel fee and where can I find it on the website?", "navigate", False, True, True),
    ("Explain the refund rules and download the fee refund form", "download", True, False, True),
    ("When does the end semester exam start? also send the academic calendar", "download", True, False, True),
    ("what is on the hostel page", "information", False, False, True),
    # Calculator.
    ("I attended 30 classes out of 45, can I sit in the exam?", "calculator", False, False, True),
    ("convert cgpa 8.2 to percentage", "calculator", False, False, True),
]


@pytest.mark.parametrize("question,primary,download,navigate,answer", CASES)
def test_route_intent(question, primary, download, navigate, answer):
    routed = route_intent(question)
    got = (routed.primary, routed.wants_download, routed.wants_navigation, routed.wants_answer)
    assert got == (primary, download, navigate, answer), f"{question!r} -> {routed}"


def test_lookup_only_flag_and_status_text():
    assert route_intent("academic calendar pdf").is_lookup_only
    assert not route_intent("What is in the academic calendar?").is_lookup_only
    assert "document" in route_intent("download syllabus").status_text().lower()


def test_freshness_is_carried_through():
    assert route_intent("download the latest academic calendar").wants_latest
    assert not route_intent("download the 2019 academic calendar").wants_latest


def test_give_verb_alone_is_not_a_download():
    routed = route_intent("give me information about hostels")
    assert routed.primary == "information" and not routed.wants_download


def test_degree_abbreviations_do_not_split_the_file_request():
    from retrieval.intent import route_intent

    assert route_intent("Download the B.Tech fee structure").lookup_query in ("", "Download the B.Tech fee structure")
    mixed = route_intent("When do exams start? also send the B.Tech calendar pdf")
    assert "tech calendar" in mixed.lookup_query.lower()
    assert route_intent("M.Sc. Physics syllabus pdf bhejo").lookup_query.startswith("M")
