# """Groq LLM wrapper.

# The API key is read from the environment and never returned by any endpoint or
# rendered in the UI. Every call returns the exact `messages` array that was sent
# so the UI can prove what context the model actually received.
# """

# from __future__ import annotations

# import os
# import re
# import time
# from typing import Any

# from dotenv import load_dotenv
# from groq import Groq

# load_dotenv()

# DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# _THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


# class GroqError(RuntimeError):
#     """Readable, already-classified Groq failure."""


# def api_key_present() -> bool:
#     return bool(os.getenv("GROQ_API_KEY", "").strip())


# def _client() -> Groq:
#     key = os.getenv("GROQ_API_KEY", "").strip()
#     if not key:
#         raise GroqError(
#             "GROQ_API_KEY is not set. Add it to the .env file next to main.py "
#             "and restart the backend."
#         )
#     return Groq(api_key=key)


# def _classify(exc: Exception) -> GroqError:
#     text = str(exc)
#     low = text.lower()
#     if "401" in text or "invalid_api_key" in low or "authentication" in low:
#         return GroqError("Groq rejected the API key (401). Check GROQ_API_KEY in .env.")
#     if "429" in text or "rate limit" in low:
#         return GroqError(f"Groq rate limit hit (429). Wait and retry. Detail: {text[:200]}")
#     if "404" in text or "model_not_found" in low or "does not exist" in low:
#         return GroqError(f"Groq does not expose that model for this account. Detail: {text[:200]}")
#     if "connect" in low or "timeout" in low or "network" in low:
#         return GroqError(f"Could not reach the Groq API. Detail: {text[:200]}")
#     return GroqError(f"Groq API error: {text[:300]}")


# def _strip_reasoning(text: str) -> str:
#     return _THINK_RE.sub("", text or "").strip()


# def chat(
#     system_prompt: str,
#     user_content: str,
#     model: str,
#     temperature: float = 0.2,
#     max_tokens: int = 1024,
# ) -> dict[str, Any]:
#     """One generation call. Returns the answer plus the exact payload sent."""
#     messages = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": user_content},
#     ]
#     kwargs: dict[str, Any] = {
#         "model": model,
#         "messages": messages,
#         "temperature": temperature,
#         "max_tokens": max_tokens,
#     }

#     client = _client()
#     started = time.perf_counter()
#     try:
#         # gpt-oss and qwen emit reasoning traces. "parsed" keeps the final answer
#         # in `content` and puts the thinking in a separate `reasoning` field, so
#         # the answer panel stays clean while the trace remains inspectable.
#         try:
#             resp = client.chat.completions.create(reasoning_format="parsed", **kwargs)
#         except Exception as exc:  # noqa: BLE001
#             if "reasoning_format" not in str(exc):
#                 raise
#             resp = client.chat.completions.create(**kwargs)
#     except Exception as exc:  # noqa: BLE001
#         raise _classify(exc) from exc
#     latency_ms = (time.perf_counter() - started) * 1000

#     choice = resp.choices[0]
#     raw = choice.message.content or ""
#     reasoning = getattr(choice.message, "reasoning", None) or ""
#     usage = getattr(resp, "usage", None)
#     finish_reason = getattr(choice, "finish_reason", None)

#     return {
#         "answer": _strip_reasoning(raw) or raw,
#         "raw_answer": raw,
#         "reasoning": reasoning,
#         "model": resp.model,
#         "finish_reason": finish_reason,
#         # Reasoning models spend part of max_tokens thinking, so a low limit can
#         # cut the visible answer short or empty it. The UI says so rather than
#         # showing a mysteriously blank panel.
#         "truncated": finish_reason == "length",
#         "generation_ms": round(latency_ms, 1),
#         "usage": {
#             "prompt_tokens": getattr(usage, "prompt_tokens", None),
#             "completion_tokens": getattr(usage, "completion_tokens", None),
#             "total_tokens": getattr(usage, "total_tokens", None),
#         },
#         "messages_sent": messages,
#     }




"""Groq LLM wrapper."""

from __future__ import annotations

import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

_THINK_RE = re.compile(
    r"<think>.*?</think>\s*",
    re.DOTALL | re.IGNORECASE
)


class GroqError(RuntimeError):
    """Readable Groq API error."""


def api_key_present() -> bool:
    return bool(
        os.getenv("GROQ_API_KEY", "").strip()
    )


def _client() -> Groq:
    key = os.getenv("GROQ_API_KEY", "").strip()

    if not key:
        raise GroqError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file."
        )

    return Groq(api_key=key)


def _classify(exc: Exception) -> GroqError:
    text = str(exc)
    low = text.lower()

    if (
        "401" in text
        or "invalid_api_key" in low
        or "authentication" in low
    ):
        return GroqError(
            "Groq rejected the API key (401). "
            "Check GROQ_API_KEY."
        )

    if "429" in text or "rate limit" in low:
        return GroqError(
            f"Groq rate limit hit (429). Detail: {text[:200]}"
        )

    if (
        "404" in text
        or "model_not_found" in low
        or "does not exist" in low
    ):
        return GroqError(
            f"Groq model is unavailable for this account. "
            f"Detail: {text[:200]}"
        )

    if (
        "connect" in low
        or "timeout" in low
        or "network" in low
    ):
        return GroqError(
            f"Could not reach Groq. Detail: {text[:200]}"
        )

    return GroqError(
        f"Groq API error: {text[:300]}"
    )


def _strip_reasoning(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def chat(
    system_prompt: str,
    user_content: str,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1536,
) -> dict[str, Any]:

    selected_model = model or DEFAULT_MODEL

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_content
        },
    ]

    kwargs: dict[str, Any] = {
        "model": selected_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    client = _client()

    started = time.perf_counter()

    try:
        try:
            response = client.chat.completions.create(
                reasoning_format="parsed",
                **kwargs,
            )
        except Exception as exc:
            # Some Groq models do not accept reasoning_format.
            if "reasoning_format" not in str(exc).lower():
                raise

            response = client.chat.completions.create(
                **kwargs
            )

    except Exception as exc:
        raise _classify(exc) from exc

    generation_ms = (
        time.perf_counter() - started
    ) * 1000

    choice = response.choices[0]

    raw_answer = (
        choice.message.content
        or ""
    )

    reasoning = (
        getattr(
            choice.message,
            "reasoning",
            None
        )
        or ""
    )

    usage = getattr(
        response,
        "usage",
        None
    )

    finish_reason = getattr(
        choice,
        "finish_reason",
        None
    )

    return {
        "answer": (
            _strip_reasoning(raw_answer)
            or raw_answer
        ),
        "reasoning": reasoning,
        "model": getattr(
            response,
            "model",
            selected_model
        ),
        "finish_reason": finish_reason,
        "truncated": (
            finish_reason == "length"
        ),
        "generation_ms": round(
            generation_ms,
            1
        ),
        "usage": {
            "prompt_tokens": getattr(
                usage,
                "prompt_tokens",
                0
            ),
            "completion_tokens": getattr(
                usage,
                "completion_tokens",
                0
            ),
            "total_tokens": getattr(
                usage,
                "total_tokens",
                0
            ),
        },
    }