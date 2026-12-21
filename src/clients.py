"""Model clients. Every client returns the same dict shape as collect.LiveClient, so the
chain and the reading/writing experiments work unchanged with either provider.

A model ID starting with "gemini" uses Google's Gemini API (key in GEMINI_API_KEY);
anything else uses Anthropic's API (key in ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import asyncio
import copy
import random


def _strip_additional_properties(schema):
    """Gemini's JSON-schema support may reject `additionalProperties`; drop it recursively."""
    s = copy.deepcopy(schema)
    if isinstance(s, dict):
        s.pop("additionalProperties", None)
        for k, v in list(s.items()):
            s[k] = _strip_additional_properties(v)
    elif isinstance(s, list):
        s = [_strip_additional_properties(v) for v in s]
    return s


class GeminiClient:
    """Async Gemini client with the same retry behaviour and return shape as collect.LiveClient."""

    BUSY_TRIES = 12
    RETRY_CODES = (429, 500, 502, 503, 504)

    def __init__(self, model_id: str, max_tokens: int, concurrency: int, log, thinking_level: str | None = None):
        from google import genai
        from google.genai import errors, types

        self.genai, self.types, self.errors = genai, types, errors
        self.client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY)
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.sem = asyncio.Semaphore(concurrency)
        self.log = log
        self.thinking_level = thinking_level
        self.api_retries = 0

    async def __call__(self, system: str, user: str, schema: dict, ctx: dict, max_tokens=None, history=None):
        from .collect import FinalApiError

        t = self.types
        cfg = dict(
            system_instruction=system,
            max_output_tokens=max_tokens or self.max_tokens,
            response_mime_type="application/json",
            response_json_schema=_strip_additional_properties(schema),
        )
        if self.thinking_level:
            cfg["thinking_config"] = t.ThinkingConfig(thinking_level=self.thinking_level.upper())
        config = t.GenerateContentConfig(**cfg)
        contents = []
        for u, a in history or []:  # earlier (user, model_reply) turns of the same conversation
            contents += [t.Content(role="user", parts=[t.Part(text=u)]),
                         t.Content(role="model", parts=[t.Part(text=a)])]
        contents.append(t.Content(role="user", parts=[t.Part(text=user)]))

        delay, tries, errors = 2.0, 0, []
        while True:
            try:
                async with self.sem:
                    r = await self.client.aio.models.generate_content(
                        model=self.model_id, contents=contents, config=config)
                break
            except self.errors.APIError as e:
                code = getattr(e, "code", None)
                if code in self.RETRY_CODES and tries < self.BUSY_TRIES:
                    tries += 1
                    self.api_retries += 1
                    errors.append(f"busy:{code}")
                    self.log(f"api-retry {ctx} status={code} try={tries} {str(e)[:160]}")
                    await asyncio.sleep(delay + random.random() * delay)
                    delay = min(delay * 1.7, 60.0)
                else:
                    raise FinalApiError(f"api_status_{code}", str(e)[:400])
            except Exception as e:  # network errors
                if tries >= 2:
                    raise FinalApiError("api_connection", str(e)[:300])
                tries += 1
                self.api_retries += 1
                errors.append("connection:" + str(e)[:120])
                await asyncio.sleep(30 + 30 * random.random())

        cand = (r.candidates or [None])[0]
        finish = getattr(getattr(cand, "finish_reason", None), "name", None)
        stop = {"STOP": "end_turn", "MAX_TOKENS": "max_tokens"}.get(finish, (finish or "none").lower())
        text, thinking = "", []
        for part in (getattr(getattr(cand, "content", None), "parts", None) or []):
            if getattr(part, "thought", False):
                thinking.append(part.text or "")
            elif part.text:
                text += part.text
        u = r.usage_metadata
        out_tokens = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
        return dict(
            raw=text,
            thinking="\n".join(thinking),
            n_thinking_blocks=len(thinking),
            stop_reason=stop,
            request_id=getattr(r, "response_id", None),
            served_model=getattr(r, "model_version", None) or self.model_id,
            api_errors=errors,
            # "out" includes thinking tokens, which Google bills as output.
            usage={"in": u.prompt_token_count or 0, "out": out_tokens,
                   "thinking": u.thoughts_token_count or 0},
        )


def make_client(model_id: str, max_tokens: int, concurrency: int, log, thinking_level: str | None = None):
    if model_id.startswith("gemini"):
        return GeminiClient(model_id, max_tokens, concurrency, log, thinking_level)
    from .collect import LiveClient
    return LiveClient(model_id, max_tokens, concurrency, log)
