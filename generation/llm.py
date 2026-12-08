"""Groq chat-completions client with streaming, tool calling, and transient-error fallback."""

import json
import logging
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, cast

import groq
from groq import Groq, Stream
from groq.types.chat import ChatCompletion, ChatCompletionChunk

from config import settings
from schemas.chat import ToolExecutionTrace

logger = logging.getLogger(__name__)

# Only these errors justify retrying on the fallback model; bad requests should surface.
_TRANSIENT_ERRORS = (
    groq.RateLimitError,
    groq.APIConnectionError,
    groq.APITimeoutError,
    groq.InternalServerError,
)

ToolExecutor = Callable[[str, Dict[str, Any]], Tuple[str, int, str]]

_FINAL_ANSWER_INSTRUCTION = (
    "Answer the original question now, using only the information above. No more lookups are available."
)


def _flatten_tool_turns(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rewrite tool-call turns as plain reference text and ask for the final answer."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "tool":
            out.append({"role": "user", "content": f"Reference data from an official lookup:\n{str(m.get('content', ''))[:8000]}"})
        elif m.get("role") == "assistant" and m.get("tool_calls"):
            if (m.get("content") or "").strip():
                out.append({"role": "assistant", "content": m["content"]})
        else:
            out.append(m)
    out.append({"role": "user", "content": _FINAL_ANSWER_INSTRUCTION})
    return out


class GroqLLM:
    """Wrapper around Groq's Chat Completions API with a streaming multi-round tool loop."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = settings.groq_model,
        fallback_model: str = settings.groq_fast_model,
        temperature: float = settings.llm_temperature,
        max_tokens: int = settings.llm_max_tokens,
        reasoning_budget: int = settings.llm_reasoning_budget,
        timeout: int = settings.llm_timeout_seconds,
        reasoning_effort: str = settings.llm_reasoning_effort,
    ):
        resolved_key = (api_key or settings.groq_api_key.get_secret_value()).strip()
        if not resolved_key:
            raise ValueError("GROQ_API_KEY is not configured. Set it in `.env` or environment variables.")
        self.model = model
        self.fallback_model = fallback_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_budget = reasoning_budget
        self.reasoning_effort = reasoning_effort
        # The primary model is tried once: on a rate limit the SDK would otherwise sleep (up to ~25 s) before
        # retrying, while the fallback model has its own quota and can answer straight away.
        self.client = Groq(api_key=resolved_key, timeout=float(timeout), max_retries=0)
        self._patient_client = self.client.with_options(max_retries=2)

    # ------------------------------------------------------------------ internals

    def _kwargs(self, model: str, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
        name = model.lower()
        is_qwen3 = "qwen3" in name
        is_reasoning = "gpt-oss" in name or is_qwen3
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            # Reasoning models spend completion tokens on hidden reasoning; reserve a budget for it
            # so LLM_MAX_TOKENS bounds the visible answer rather than truncating it.
            "max_completion_tokens": self.max_tokens + (self.reasoning_budget if is_reasoning else 0),
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if is_qwen3:
            # Qwen3 thinks inside <think> tags; "hidden" keeps that out of the streamed answer.
            kwargs["reasoning_format"] = "hidden"
        elif is_reasoning:
            kwargs["reasoning_effort"] = getattr(self, "reasoning_effort", "low")
        return kwargs

    def _create(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None, stream: bool = False):
        patient = getattr(self, "_patient_client", None) or self.client
        try:
            self.last_model = self.model
            return self.client.chat.completions.create(stream=stream, **self._kwargs(self.model, messages, tools))
        except _TRANSIENT_ERRORS as err:
            if not self.fallback_model or self.fallback_model == self.model:
                # No fallback configured: wait and retry the primary model instead of failing.
                return patient.chat.completions.create(stream=stream, **self._kwargs(self.model, messages, tools))
            logger.warning("Primary model unavailable (%s); using fallback model.", type(err).__name__)
            self.last_model = self.fallback_model  # read by evaluations to attribute answers to a model
            return patient.chat.completions.create(stream=stream, **self._kwargs(self.fallback_model, messages, tools))

    # -------------------------------------------------------------------- public

    def generate(self, prompt: str) -> str:
        return self.generate_messages([{"role": "user", "content": prompt}])

    def generate_messages(self, messages: List[Dict[str, Any]]) -> str:
        response = cast(ChatCompletion, self._create(messages))
        return (response.choices[0].message.content or "").strip()

    def stream_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_executor: ToolExecutor,
        max_rounds: int = 3,
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream a tool-calling conversation.

        Yields events: `{"type": "token", "text": str}`, `{"type": "tool", "trace": ToolExecutionTrace}`,
        and finally `{"type": "done", "text": full_answer}`.
        """
        working = list(messages)
        for round_idx in range(max_rounds):
            text_parts: List[str] = []
            calls: Dict[int, Dict[str, str]] = {}
            try:
                for chunk in cast(Stream[ChatCompletionChunk], self._create(working, tools=tools, stream=True)):
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        text_parts.append(delta.content)
                        yield {"type": "token", "text": delta.content}
                    for tc in getattr(delta, "tool_calls", None) or []:
                        slot = calls.setdefault(tc.index or 0, {"id": "", "name": "", "arguments": ""})
                        if tc.id:
                            slot["id"] = tc.id
                        if tc.function is not None:
                            if tc.function.name:
                                slot["name"] = tc.function.name
                            if tc.function.arguments:
                                slot["arguments"] += tc.function.arguments
            except groq.APIError as err:
                # Malformed or unknown tool calls are rejected by the API mid-stream: answer without tools.
                if "tool" not in str(err).lower():
                    raise
                logger.warning("Tool call rejected by the API (%s); answering without tools.", type(err).__name__)
                if text_parts:
                    yield {"type": "tool_reset"}
                break

            if not calls:
                yield {"type": "done", "text": "".join(text_parts).strip()}
                return

            ordered = [calls[i] for i in sorted(calls)]
            working.append(
                {
                    "role": "assistant",
                    "content": "".join(text_parts),
                    "tool_calls": [
                        {
                            "id": c["id"] or f"call_{round_idx}_{n}",
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                        }
                        for n, c in enumerate(ordered)
                    ],
                }
            )
            for n, call in enumerate(ordered):
                try:
                    args = json.loads(call["arguments"] or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}
                result, count, status = tool_executor(call["name"], args)
                trace = ToolExecutionTrace(tool_name=call["name"] or "unknown", arguments=args, result_count=count, status=status)  # type: ignore[arg-type]
                yield {"type": "tool", "trace": trace}
                working.append({"role": "tool", "tool_call_id": call["id"] or f"call_{round_idx}_{n}", "content": result})

        # Final round: no tools. Reasoning models still try to call a tool when the transcript contains
        # tool turns and the API then rejects the stream, so the tool turns are flattened to plain text.
        text_parts = []
        for chunk in cast(Stream[ChatCompletionChunk], self._create(_flatten_tool_turns(working), tools=None, stream=True)):
            content = chunk.choices[0].delta.content if chunk.choices else None
            if content:
                text_parts.append(content)
                yield {"type": "token", "text": content}
        yield {"type": "done", "text": "".join(text_parts).strip()}

    def generate_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_executor: ToolExecutor,
        max_rounds: int = 3,
    ) -> Tuple[str, List[ToolExecutionTrace]]:
        """Non-streaming convenience wrapper around `stream_with_tools`."""
        traces: List[ToolExecutionTrace] = []
        final = ""
        for event in self.stream_with_tools(messages, tools, tool_executor, max_rounds=max_rounds):
            if event["type"] == "tool":
                traces.append(event["trace"])
            elif event["type"] == "done":
                final = event["text"]
        return final, traces
