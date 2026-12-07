"""Tests for official-site web search providers, the streaming tool loop, and the streaming API."""

import json
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from backend import main as backend_main
from generation.llm import GroqLLM
from schemas.chat import ChatResponse
from tools.web_search import OfficialWebSearch

RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>Academic Calendar &#8211; 2026</title><link>https://nitkkr.ac.in/academic-calender/</link>
<pubDate>Mon, 01 Jun 2026 10:00:00 +0000</pubDate><description>Odd semester begins 21 July 2026.</description></item>
<item><title>Spam</title><link>https://evil.example.com/x</link><description>bad</description></item>
</channel></rss>"""


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_tavily_results_are_domain_restricted():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"results": [
            {"title": "Fee notice", "url": "https://nitkkr.ac.in/fee-notice/", "content": "Fee is Rs. 62,500.",
             "score": 0.8, "published_date": "2026-06-01"},
            {"title": "Other", "url": "https://coaching.example.com/nitkkr-fees", "content": "Wrong fee.", "score": 0.9},
        ]})

    ws = OfficialWebSearch(api_key="tvly-test", domains=["nitkkr.ac.in"], http_client=_client(handler))
    results = ws.search("hostel fee")
    assert seen["body"]["include_domains"] == ["nitkkr.ac.in"] and seen["auth"] == "Bearer tvly-test"
    assert [r["url"] for r in results] == ["https://nitkkr.ac.in/fee-notice/"]
    assert results[0]["doc_date"] == "2026-06-01" and results[0]["origin"] == "web"


def test_site_feed_fallback_without_key_parses_and_filters():
    def handler(request: httpx.Request) -> httpx.Response:
        if "/feed/rss2/" in request.url.path:
            return httpx.Response(200, content=RSS)
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text="<html><body><main>" + "Odd semester classes begin 21 July 2026. " * 10 + "</main></body></html>")

    ws = OfficialWebSearch(api_key="", domains=["nitkkr.ac.in"], http_client=_client(handler))
    results = ws.search("academic calendar")
    assert len(results) == 1
    assert results[0]["title"] == "Academic Calendar – 2026"
    assert results[0]["doc_date"] == "2026-06-01"
    assert "Odd semester classes begin" in results[0]["text"]


def test_web_search_failure_degrades_to_empty():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    ws = OfficialWebSearch(api_key="tvly-x", domains=["nitkkr.ac.in"], http_client=_client(handler))
    assert ws.search("anything") == []


def _chunk(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=tool_calls))])


def _tc(index, id=None, name=None, arguments=None):
    return SimpleNamespace(index=index, id=id, function=SimpleNamespace(name=name, arguments=arguments))


def test_stream_with_tools_executes_streamed_tool_calls_then_streams_answer():
    llm = GroqLLM.__new__(GroqLLM)
    llm.model, llm.fallback_model, llm.temperature, llm.max_tokens, llm.reasoning_budget = "openai/gpt-oss-120b", "", 0.1, 500, 256
    rounds = [
        [_chunk(tool_calls=[_tc(0, id="c1", name="check_attendance_eligibility", arguments='{"attended_classes": 30,')]),
         _chunk(tool_calls=[_tc(0, arguments=' "total_classes": 40}')])],
        [_chunk(content="You have "), _chunk(content="75%.")],
    ]
    calls = []

    def create(stream, **kwargs):
        calls.append(kwargs)
        return iter(rounds[len(calls) - 1])

    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    executed = []

    def executor(name, args):
        executed.append((name, args))
        return '{"current_percentage": 75.0}', 1, "ok"

    events = list(llm.stream_with_tools([{"role": "user", "content": "q"}], [{"type": "function"}], executor))
    assert executed == [("check_attendance_eligibility", {"attended_classes": 30, "total_classes": 40})]
    assert [e["text"] for e in events if e["type"] == "token"] == ["You have ", "75%."]
    assert events[-1] == {"type": "done", "text": "You have 75%."}
    assert calls[0]["max_completion_tokens"] == 756 and calls[0]["reasoning_effort"] == "low"
    assert calls[1]["messages"][-1]["role"] == "tool"


class _StreamingFakePipeline:
    knowledge_base_ready = True
    metadata, document_urls, navigation_pages = [], [], []

    def ask_stream(self, question, history=None, session_id=None):
        yield {"type": "status", "text": "Searching official documents..."}
        yield {"type": "token", "text": "75% [1]"}
        yield {"type": "final", "response": ChatResponse(answer="75% [1]", confidence=0.9)}


def test_chat_stream_endpoint_emits_ndjson_events():
    backend_main.container.pipeline = _StreamingFakePipeline()
    from identity_helpers import identity_headers
    client = TestClient(backend_main.app, headers=identity_headers())
    resp = client.post("/api/chat/stream", json={"question": "attendance rule?"})
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    assert [e["type"] for e in events] == ["status", "token", "final"]
    assert events[-1]["response"]["answer"] == "75% [1]"


def test_request_options_follow_the_model_family():
    llm = GroqLLM.__new__(GroqLLM)
    llm.temperature, llm.max_tokens, llm.reasoning_budget, llm.reasoning_effort = 0.1, 500, 256, "low"
    msgs = [{"role": "user", "content": "q"}]
    qwen = llm._kwargs("qwen/qwen3.8-27b", msgs, None)
    assert qwen["reasoning_format"] == "hidden" and "reasoning_effort" not in qwen
    assert qwen["max_completion_tokens"] == 756  # thinking tokens are budgeted too
    oss = llm._kwargs("openai/gpt-oss-120b", msgs, None)
    assert oss["reasoning_effort"] == "low" and "reasoning_format" not in oss
    plain = llm._kwargs("some/other-model", msgs, None)
    assert plain["max_completion_tokens"] == 500 and "reasoning_effort" not in plain
