"""Claude adapter for the LLM port.

Request conventions (docs/ARCHITECTURE.md, "Claude API usage"):

* ``client.beta.messages.create`` with the server-side refusal fallback beta and
  ``fallbacks="default"`` - if a safety classifier declines, the API re-runs the
  request on its default fallback model inside the same call;
* adaptive thinking + ``output_config.effort`` (no ``budget_tokens``, no sampling
  parameters, no assistant prefill);
* ``tool_choice={"type": "auto"}`` with ``strict: true`` tools - never forced;
* prompt caching: breakpoints on the static system prompt and the last tool
  definition, plus top-level automatic caching so the growing conversation prefix
  is reused turn to turn inside one run;
* non-streaming calls (the agent loop needs whole turns to validate and trace), so
  ``eager_input_streaming`` is not used; tool inputs are still validated against
  their JSON schema before execution (``daa.agent.tools``).

The response content blocks (thinking blocks included) are returned untouched in
``LLMResponse.assistant_content`` so the orchestrator can send them back verbatim.
"""

from __future__ import annotations

from typing import Any

from daa.domain import Usage
from daa.ports import LLMError, LLMResponse, ToolCall

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def read_usage(message: Any) -> Usage:
    u = getattr(message, "usage", None)
    if u is None:
        return Usage()
    return Usage(
        input_tokens=int(getattr(u, "input_tokens", 0) or 0),
        output_tokens=int(getattr(u, "output_tokens", 0) or 0),
        cache_read_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
        cache_write_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
    )


def _with_cache_breakpoint(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not tools:
        return tools
    out = [dict(t) for t in tools]
    out[-1]["cache_control"] = {"type": "ephemeral"}
    return out


class ClaudeLLM:
    def __init__(self, model: str, effort: str = "medium", max_tokens: int = 16000, client: Any = None) -> None:
        if client is None:
            # Imported lazily so offline mode never needs the SDK configured.
            from anthropic import Anthropic

            client = Anthropic()  # zero-arg: ANTHROPIC_API_KEY or an `ant auth login` profile
        self._client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def complete(self, *, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> LLMResponse:
        import anthropic

        try:
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=[FALLBACK_BETA],
                fallbacks="default",
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                tools=_with_cache_breakpoint(tools),
                tool_choice={"type": "auto"},
                cache_control={"type": "ephemeral"},
                messages=messages,
            )
        except anthropic.RateLimitError as e:
            raise LLMError(f"rate limited: {e}", retryable=True) from e
        except (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise LLMError(f"request rejected: {e}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"API error {e.status_code}: {e}", retryable=e.status_code >= 500) from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"connection error: {e}", retryable=True) from e
        return to_llm_response(response, self.model)


def to_llm_response(response: Any, requested_model: str) -> LLMResponse:
    """Normalise an SDK message. Callers must check ``stop_reason`` before acting on it."""
    stop_reason = str(response.stop_reason)
    refusal_category = None
    if stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        refusal_category = getattr(details, "category", None) if details is not None else None
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    for block in response.content:
        btype = getattr(block, "type", None)
        if btype == "text":
            text_parts.append(block.text)
        elif btype == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, input=dict(block.input or {})))
    return LLMResponse(
        stop_reason=stop_reason,
        text="".join(text_parts),
        tool_calls=calls,
        assistant_content=list(response.content),
        usage=read_usage(response),
        model=str(getattr(response, "model", None) or requested_model),
        refusal_category=refusal_category,
    )
