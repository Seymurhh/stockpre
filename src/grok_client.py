"""
xAI (Grok) client wrapper.

Grok's differentiator for this app is **Live Search** — real-time access to the
web, news, and X — which lets us surface *upcoming* catalysts and breaking
sentiment that the historical yfinance feed cannot. The xAI API is
OpenAI-compatible, so we drive it through the `openai` SDK pointed at
https://api.x.ai/v1.

Nothing here constitutes financial advice; it is a research aid that summarizes
publicly available information and reasons about probable, uncertain outcomes.
"""
import os
import re
import sys
import json
import datetime as dt
from typing import Optional

from openai import OpenAI

XAI_BASE_URL = "https://api.x.ai/v1"
# grok-4.3 supports the server-side Agent Tools (web_search / x_search) used for
# real-time research via the Responses API.
DEFAULT_MODEL = "grok-4.3"
AVAILABLE_MODELS = ["grok-4.3", "grok-4", "grok-3", "grok-3-mini"]


def resolve_api_key(ui_key: Optional[str] = None) -> Optional[str]:
    """
    Resolves the xAI API key by priority: explicit UI input > Streamlit
    secrets > XAI_API_KEY env var. Returns None if none is set.
    """
    if ui_key:
        return ui_key.strip()
    try:
        import streamlit as st
        if "XAI_API_KEY" in st.secrets:
            return st.secrets["XAI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("XAI_API_KEY")


def looks_like_key(api_key: Optional[str]) -> bool:
    """Cheap sanity check: real xAI keys start with 'xai-'."""
    return bool(api_key) and api_key.strip().startswith("xai-")


def get_client(api_key: str) -> OpenAI:
    """Returns an OpenAI SDK client configured for the xAI endpoint."""
    return OpenAI(api_key=api_key, base_url=XAI_BASE_URL)


def test_api_key(api_key: str, model: str = DEFAULT_MODEL) -> tuple:
    """
    Makes one tiny call to validate the key/model/credits without running a full
    scan. Returns (ok: bool, message: str).
    """
    if not looks_like_key(api_key):
        return False, ("Key doesn't start with 'xai-'. Copy the full key from "
                       "console.x.ai (you may have pasted a URL or partial value).")
    try:
        client = get_client(api_key)
        resp = client.responses.create(
            model=model, input="Reply with the single word: ok"
        )
        txt = (_response_text(resp, "responses") or "").strip()
        return True, f"Success — {model} responded: {txt[:40] or 'ok'}"
    except Exception as e:
        msg = str(e)
        if "Incorrect API key" in msg or "invalid argument" in msg:
            hint = "Key is incorrect — re-copy the full xai- key from console.x.ai."
        elif "credit" in msg.lower() or "403" in msg or "permission" in msg.lower():
            hint = "Key is valid but the team has no credits — add credits at console.x.ai."
        elif "model" in msg.lower() and ("not" in msg.lower() or "404" in msg):
            hint = f"Model '{model}' not available on your account — try another in the dropdown."
        else:
            hint = "See message above."
        return False, f"{type(e).__name__}: {msg}  →  {hint}"


_SYSTEM_PROMPT = (
    "You are a meticulous equity research analyst. You use real-time web, news, "
    "and X/social search to identify near-term, market-moving CATALYSTS for a "
    "stock: scheduled events (earnings, product launches, investor days, "
    "FDA/regulatory decisions, index changes, lockup expirations) and breaking "
    "developments (analyst rating changes, guidance, M&A, macro/sector news). "
    "You assess the PROBABLE directional impact over the requested horizon. "
    "You are calibrated and explicitly state uncertainty. You never fabricate "
    "events or dates — if you cannot find a real catalyst, say so and lower "
    "confidence. Output STRICT JSON only, matching the requested schema."
)


def _build_user_prompt(ticker: str, horizon_days: int, today: str, recency_days: int = 10) -> str:
    return f"""Today is {today}. Analyze ticker {ticker} for the NEXT {horizon_days} days.

Search the web and X for news from the last ~{recency_days} days plus any
scheduled upcoming events, then return a JSON object with EXACTLY these fields:

{{
  "ticker": "{ticker}",
  "direction": "bullish" | "bearish" | "neutral",
  "confidence": <integer 0-100, your calibrated confidence in the direction>,
  "expected_move_pct": <number, signed estimated % price move over the horizon, e.g. 4.5 or -3.2>,
  "catalysts": [
    {{"event": "<short description>", "date": "<YYYY-MM-DD or 'expected ~date' or 'unscheduled'>", "expected_impact": "positive" | "negative" | "uncertain"}}
  ],
  "key_news": ["<concise recent headline or development>", "..."],
  "rationale": "<2-4 sentence explanation grounded in the catalysts/news>",
  "risks": "<the main thing that could invalidate this view>"
}}

Rules:
- Only include catalysts within or just before the {horizon_days}-day horizon.
- If there are no real near-term catalysts, set direction to "neutral",
  confidence low, expected_move_pct near 0, and say so in rationale.
- Do NOT invent dates. Output ONLY the JSON object, no prose, no markdown fences."""


def _tolerant_json(text: str) -> dict:
    """Parses JSON, tolerating markdown fences or surrounding prose."""
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # strip ```json ... ``` fences
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    # grab the first balanced-looking {...}
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        return json.loads(brace.group(0))
    raise json.JSONDecodeError("No JSON object found", text, 0)


def _call_grok(client: OpenAI, model: str, system_prompt: str, user_prompt: str):
    """
    Calls Grok via the Responses API with server-side Agent Tools for real-time
    research (web_search + x_search). Degrades gracefully: if the model/account
    rejects the tools, retries without them; if the Responses API itself is
    unavailable, falls back to chat.completions.
    Returns (response, mode_used, kind). Raises only if all attempts fail.
    """
    tools = [{"type": "web_search"}, {"type": "x_search"}]
    last_err = None

    # Preferred path: Responses API (+ tools, then without tools)
    for label, kwargs in (("agent_tools", {"tools": tools}), ("responses_plain", {})):
        try:
            resp = client.responses.create(
                model=model,
                instructions=system_prompt,
                input=user_prompt,
                **kwargs,
            )
            return resp, label, "responses"
        except Exception as e:
            last_err = e
            print(f"[grok_client] responses attempt '{label}' failed for "
                  f"model={model}: {type(e).__name__}: {e}", file=sys.stderr)

    # Last resort: plain chat completions (no real-time search)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": user_prompt}],
        )
        return resp, "chat_plain", "chat"
    except Exception as e:
        last_err = e
        print(f"[grok_client] chat fallback failed for model={model}: "
              f"{type(e).__name__}: {e}", file=sys.stderr)

    raise last_err


def _response_text(response, kind: str) -> str:
    """Extracts the assistant text from either a Responses or Chat object."""
    if kind == "chat":
        try:
            return response.choices[0].message.content or ""
        except Exception:
            return ""
    # Responses API: prefer the convenience aggregate, else walk output items.
    txt = getattr(response, "output_text", None)
    if txt:
        return txt
    parts = []
    for item in getattr(response, "output", None) or []:
        for c in getattr(item, "content", None) or []:
            t = getattr(c, "text", None)
            if t:
                parts.append(t)
    return "\n".join(parts)


def _extract_citations(response, kind: str) -> list:
    """Pulls source URLs from Responses-API tool annotations, defensively."""
    if kind != "responses":
        return []
    urls = []
    for item in getattr(response, "output", None) or []:
        for c in getattr(item, "content", None) or []:
            for ann in getattr(c, "annotations", None) or []:
                url = getattr(ann, "url", None)
                if not url and isinstance(ann, dict):
                    url = ann.get("url")
                if url:
                    urls.append(url)
    # also tolerate a top-level citations field, if present
    top = getattr(response, "citations", None)
    if top:
        urls.extend([u if isinstance(u, str) else getattr(u, "url", "") for u in top])
    seen, out = set(), []
    for u in urls:
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def analyze_ticker(
    ticker: str,
    horizon_days: int,
    api_key: str,
    model: str = DEFAULT_MODEL,
    recency_days: int = 10,
) -> dict:
    """
    Runs a single Grok catalyst analysis for one ticker using the Responses API
    with server-side Agent Tools (web_search / x_search) for real-time research.
    Returns a dict with the schema above plus 'citations', 'search_mode', and
    'error' keys. Never raises — failures are reported in the 'error' field.
    """
    today = dt.date.today()

    base = {
        "ticker": ticker,
        "direction": "neutral",
        "confidence": 0,
        "expected_move_pct": 0.0,
        "catalysts": [],
        "key_news": [],
        "rationale": "",
        "risks": "",
        "citations": [],
        "search_mode": None,
        "error": None,
    }

    try:
        client = get_client(api_key)
        user_prompt = _build_user_prompt(ticker, horizon_days, today.isoformat(), recency_days)
        response, mode_used, kind = _call_grok(
            client, model, _SYSTEM_PROMPT, user_prompt
        )

        base["search_mode"] = mode_used
        content = _response_text(response, kind) or "{}"
        parsed = _tolerant_json(content)
        base.update({k: parsed.get(k, base[k]) for k in
                     ["direction", "confidence", "expected_move_pct",
                      "catalysts", "key_news", "rationale", "risks"]})
        base["ticker"] = parsed.get("ticker", ticker)
        base["citations"] = _extract_citations(response, kind)

        # Light sanitization
        base["direction"] = str(base["direction"]).lower()
        if base["direction"] not in ("bullish", "bearish", "neutral"):
            base["direction"] = "neutral"
        try:
            base["confidence"] = max(0, min(100, int(round(float(base["confidence"])))))
        except (TypeError, ValueError):
            base["confidence"] = 0
        try:
            base["expected_move_pct"] = round(float(base["expected_move_pct"]), 2)
        except (TypeError, ValueError):
            base["expected_move_pct"] = 0.0

    except json.JSONDecodeError as e:
        base["error"] = f"Could not parse model output as JSON: {e}"
    except Exception as e:
        base["error"] = f"{type(e).__name__}: {e}"

    return base
