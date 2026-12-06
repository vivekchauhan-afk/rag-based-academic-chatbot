"""Tool loop robustness: the final round never offers tools, and API tool-call rejections degrade gracefully."""

from types import SimpleNamespace as NS

import groq
import httpx
import pytest

from generation.llm import GroqLLM, _flatten_tool_turns


def _text(t):
    return NS(choices=[NS(delta=NS(content=t, tool_calls=None))])


def _call(name, args="{}"):
    tc = NS(index=0, id="call_1", function=NS(name=name, arguments=args))
    return NS(choices=[NS(delta=NS(content=None, tool_calls=[tc]))])


def _api_error(msg):
    return groq.APIError(msg, httpx.Request("POST", "https://example.invalid"), body=None)


class FakeCompletions:
    def __init__(self, script):
        self.script, self.requests = list(script), []

    def create(self, stream=False, **kwargs):
        self.requests.append(kwargs)
        step = self.script.pop(0)

        def gen():
            for item in step:
                if isinstance(item, Exception):
                    raise item
                yield item
        return gen()


def _llm(script):
    llm = GroqLLM.__new__(GroqLLM)
    llm.model, llm.fallback_model = "openai/gpt-oss-120b", ""
    llm.temperature, llm.max_tokens, llm.reasoning_budget = 0.1, 500, 500
    completions = FakeCompletions(script)
    llm.client = NS(chat=NS(completions=completions))
    return llm, completions


def _run(llm, rounds=2):
    executed = []
    events = list(llm.stream_with_tools(
        [{"role": "user", "content": "hostel fee kitna hai?"}], tools=[{"type": "function"}],
        tool_executor=lambda n, a: (executed.append(n) or "Hostel fee is Rs 62,500 [1]", 1, "ok"), max_rounds=rounds))
    return events, executed


def test_answer_without_tools_returns_immediately():
    llm, api = _llm([[_text("Rs 62,500 [1].")]])
    events, _ = _run(llm)
    assert events[-1] == {"type": "done", "text": "Rs 62,500 [1]."} and len(api.requests) == 1


def test_final_round_has_no_tools_and_no_tool_turns():
    # Model keeps calling tools in every tool round; the final round must still produce an answer.
    llm, api = _llm([[_call("search_academic_docs")], [_call("search_academic_docs")], [_text("Rs 62,500 [1].")]])
    events, executed = _run(llm, rounds=2)
    assert executed == ["search_academic_docs", "search_academic_docs"]
    final_request = api.requests[-1]
    assert "tools" not in final_request and "tool_choice" not in final_request
    assert all(m["role"] in ("system", "user", "assistant") and "tool_calls" not in m for m in final_request["messages"])
    assert "Reference data from an official lookup" in final_request["messages"][1]["content"]
    assert events[-1] == {"type": "done", "text": "Rs 62,500 [1]."}


def test_tool_call_rejected_mid_stream_falls_back_to_plain_answer():
    llm, api = _llm([[_text("Let me "), _api_error("Tool choice is none, but model called a tool")],
                     [_text("Rs 62,500 [1].")]])
    events, _ = _run(llm)
    kinds = [e["type"] for e in events]
    assert "tool_reset" in kinds  # the client discards the abandoned partial text
    assert events[-1]["text"] == "Rs 62,500 [1]."
    assert "tools" not in api.requests[-1]


def test_other_api_errors_still_surface():
    llm, _ = _llm([[_api_error("Invalid API key")]])
    with pytest.raises(groq.APIError):
        _run(llm)


def test_rate_limited_primary_falls_back_immediately():
    request = httpx.Request("POST", "https://example.invalid")
    limited = groq.RateLimitError("rate limited", response=httpx.Response(429, request=request), body=None)

    class Primary:
        def create(self, stream=False, **kwargs):
            raise limited

    llm, fallback_api = _llm([[_text("Rs 62,500 [1].")]])
    llm.fallback_model = "openai/gpt-oss-20b"
    llm._patient_client = llm.client  # the fake from _llm answers on the fallback path
    llm.client = NS(chat=NS(completions=Primary()))
    events, _ = _run(llm)
    assert events[-1]["text"] == "Rs 62,500 [1]."
    assert fallback_api.requests[0]["model"] == "openai/gpt-oss-20b"


def test_flatten_keeps_order_and_appends_final_instruction():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "result"}]
    flat = _flatten_tool_turns(msgs)
    assert [m["role"] for m in flat] == ["system", "user", "user", "user"]
    assert flat[2]["content"].endswith("result") and "Answer the original question" in flat[-1]["content"]
