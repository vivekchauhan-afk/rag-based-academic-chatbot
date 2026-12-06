"""Tests for extraction helpers, metadata inference, privacy scrubbing, quality filters and chunking."""

from ingestion.chunk_data import chunk_documents, split_sentences, split_table_block
from ingestion.doc_metadata import classify, find_date, infer_metadata
from ingestion.extract_data import remove_repeating_margins, table_rows_to_markdown
from ingestion.privacy import PRIVACY_NOTE, scrub_student_records
from ingestion.text_quality import build_vocabulary, is_garbled_line, real_word_ratio


def test_dates_from_filenames_and_text():
    assert find_date("10th-BOG-Minutes-held-on-28.04.2006.1509685172.pdf").isoformat() == "2006-04-28"
    assert find_date("Agenda-38th-Senate-Meeting-11082020.pdf").isoformat() == "2020-08-11"
    assert find_date("held on Friday, the 1st March, 2019 at 12.30").isoformat() == "2019-03-01"
    title, category, doc_date, year = infer_metadata("Academic-Session-2024-25_F.pdf", "", "Placement Statistics 2024-25")
    assert (category, doc_date, year) == ("placement", "", 2024)


def test_categories():
    assert classify("42nd-BoG-minutes.pdf") == "bog_minutes"
    assert classify("AGENDA-PAPERS-61st-BoG-10.08.2023.pdf") == "bog_agenda"
    assert classify("44th-Senate-Meeting-Agenda.pdf") == "senate"
    assert classify("Academic-Calendar-2025-26.pdf") == "calendar"
    assert classify("Hostel-Fee-Structure.pdf") == "fees"


def test_long_html_titles_are_shortened():
    title, *_ = infer_metadata("index.txt", "National Institute of Technology, Kurukshetra – India, the land of seekers, " * 3)
    assert title == "National Institute of Technology, Kurukshetra"


def test_table_alignment_repairs_merged_cell_drift():
    rows = [
        ["Sr. No.", None, "Programme", None, "No. of Eligible Students", "% Placed"],
        [None, "1", None, "Civil Engineering", "83", "81.93"],
        ["2", None, "Computer Engineering", None, "177", "88.14"],
        ["7", None, "Production & Industrial", None, "54", "83.33"],
        [None, None, "Engineering", None, None, None],
    ]
    md = table_rows_to_markdown(rows).splitlines()
    assert md[0] == "| Sr. No. | Programme | No. of Eligible Students | % Placed |"
    assert "| 1 | Civil Engineering | 83 | 81.93 |" in md
    assert "| 7 | Production & Industrial Engineering | 54 | 83.33 |" in md


def test_repeating_headers_and_page_numbers_removed():
    pages = [
        f"NIT Kurukshetra 42nd BoG Agenda\nItem {i} heading\nItem {i} body text here\nmore text\n"
        f"even more text\nconclusion {i}\nConfidential\n- {i} -"
        for i in range(1, 7)
    ]
    cleaned = remove_repeating_margins(pages)
    assert all("BoG Agenda" not in p and "Confidential" not in p for p in cleaned)
    assert all(f"- {i} -" not in p for i, p in enumerate(cleaned, start=1))
    assert "Item 3 heading" in cleaned[2] and "Item 3 body text here" in cleaned[2]
    # Short pages keep their content; only a bare page-number line is dropped.
    assert remove_repeating_margins(["Item 1 text\n- 1 -"] * 5)[0] == "Item 1 text"


def test_student_records_are_scrubbed_but_pay_tables_kept():
    student_table = (
        "| Sr. No. | Roll No. | Student's Name | Father's Name | CGPA |\n|---|---|---|---|---|\n"
        "| 1 | 109169 | Parveen Mittal | Charan Das Mittal | 7.9624 |\n"
        "| 2 | 109628 | Ramesh Kumar | Balbir Singh | 5.8783 |"
    )
    cleaned, stats = scrub_student_records(f"Degree list:\n\n{student_table}")
    assert "Parveen" not in cleaned and "109169" not in cleaned
    assert PRIVACY_NOTE in cleaned and stats["tables_removed"] == 1

    ocr_text = "Sr. No. Roll no. Student's Name Father's Name CGPA\n81 1140877 Akshay Kumar Ram Kumar 8.12\nThe Senate approved the list."
    cleaned, _ = scrub_student_records(ocr_text)
    assert "1140877" not in cleaned and "The Senate approved the list." in cleaned

    pay = "| Post | Pay Level | Basic |\n|---|---|---|\n| Professor | 14 | 144200 |\n| Associate Professor | 13A | 131400 |"
    cleaned, stats = scrub_student_records(pay)
    assert "144200" in cleaned and stats["tables_removed"] == 0


def test_garbled_text_detection():
    pages = ["The Board approved the proposal for hostel fees and academic calendar."] * 5
    vocab = build_vocabulary(pages, min_doc_freq=3)
    assert real_word_ratio("The Board approved the hostel fees proposal and academic calendar", vocab) > 0.9
    assert is_garbled_line("^^<'J^ ^6, fs^^^^^ ^^^^^J^^. ^^p^'^ ^ ^ t<^^4;", vocab)
    assert not is_garbled_line("The Board approved the proposal.", vocab)
    assert not is_garbled_line("| 1 | Civil | 83 |", vocab)


def test_sentence_splitting_protects_abbreviations_and_numbers():
    sents = split_sentences(
        "Dr. A. K. Singh, Prof. & Head, Deptt. of Civil Engg. was present. The fee is Rs. 62,500 per sem. "
        "Item S34.01 was approved on 08.03.2013. B.Tech. students must attend 75%."
    )
    assert sents == [
        "Dr. A. K. Singh, Prof. & Head, Deptt. of Civil Engg. was present.",
        "The fee is Rs. 62,500 per sem.",
        "Item S34.01 was approved on 08.03.2013.",
        "B.Tech. students must attend 75%.",
    ]


def test_markdown_table_split_repeats_header():
    rows = "\n".join(f"| {i} | Subject {i} | 4 |" for i in range(200))
    table = f"| No | Subject | Credits |\n|---|---|---|\n{rows}"
    pieces = split_table_block(table, max_tokens=120)
    assert len(pieces) > 3
    assert all(p.startswith("| No | Subject | Credits |\n|---|---|---|") for p in pieces)


def test_chunks_carry_provenance_header_and_metadata():
    doc = {
        "text": "BoG 49.9 To note the action taken.\n\nThe Board noted the action taken by the Institute for "
                "the appointment of Assistant Professors. " * 3,
        "source": "49th-BoG-Minutes.pdf", "page": 4, "url": "https://nitkkr.ac.in/49.pdf", "doc_type": "pdf",
        "title": "49th BoG Minutes", "category": "bog_minutes", "doc_date": "2019-03-01", "year": 2019,
    }
    chunks = chunk_documents([doc])
    assert chunks and chunks[0].header.startswith("49th BoG Minutes | 2019-03-01 | page 4")
    assert chunks[0].year == 2019 and chunks[0].category == "bog_minutes"
    assert chunks[0].indexed_text.startswith(chunks[0].header)


def test_crawler_visits_priority_pages_first_and_outside_the_page_budget(monkeypatch):
    from ingestion.website_crawler import CrawlerConfig, WebCrawler

    monkeypatch.setattr(WebCrawler, "_load_robots", lambda self: None)
    visited = []
    monkeypatch.setattr(WebCrawler, "crawl_page", lambda self, url: visited.append(url))
    config = CrawlerConfig(max_pages=1)
    crawler = WebCrawler(config)
    crawler.crawl()

    base = config.BASE_URL.rstrip("/")
    assert visited[: len(config.PRIORITY_PATHS)] == [base + p.rstrip("/") for p in config.PRIORITY_PATHS]
    assert base + "/program-b-tech-m-tech-regulations" in visited
    assert visited[-1] == config.BASE_URL  # the breadth-first budget (1 page) is still spent on the home page


def test_crawler_outage_keeps_previous_navigation_and_pages(tmp_path, monkeypatch):
    import json

    import ingestion.website_crawler as wc
    from ingestion.website_crawler import CrawlerConfig, WebCrawler

    old_nav = [
        {"parent_title": "Home", "parent_url": "https://nitkkr.ac.in", "title": "Fee Structure",
         "url": "https://nitkkr.ac.in/fee-structure", "type": "page"},
        {"parent_title": "Academics", "parent_url": "https://nitkkr.ac.in/academics", "title": "Calendar",
         "url": "https://nitkkr.ac.in/academic-calender", "type": "page"},
    ]
    old_pages = [{"url": "https://nitkkr.ac.in/academics", "title": "Academics", "file": "academics.txt"}]
    (tmp_path / "navigation.json").write_text(json.dumps(old_nav), encoding="utf-8")
    (tmp_path / "html_pages.json").write_text(json.dumps(old_pages), encoding="utf-8")
    monkeypatch.setattr(wc, "CRAWL_CHANGES_PATH", tmp_path / "crawl_changes.json")
    monkeypatch.setattr(WebCrawler, "_load_robots", lambda self: None)
    monkeypatch.setattr(WebCrawler, "crawl_page", lambda self, url: None)  # every request fails

    config = CrawlerConfig(max_pages=5)
    config.PROCESSED_DIR = tmp_path
    crawler = WebCrawler(config)
    crawler.crawl()
    crawler.save_metadata()

    nav = json.loads((tmp_path / "navigation.json").read_text(encoding="utf-8"))
    pages = json.loads((tmp_path / "html_pages.json").read_text(encoding="utf-8"))
    assert {n["title"] for n in nav} == {"Fee Structure", "Calendar"}
    assert [p["url"] for p in pages] == ["https://nitkkr.ac.in/academics"]
