"""Checks which Gemini models this key can call and whether they return logprobs.
Usage: python scripts/check_gemini.py"""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

CANDIDATES = ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"]


def probe(client, name: str) -> str:
    from google.genai import types
    kw = dict(temperature=0.0, max_output_tokens=1, response_logprobs=True, logprobs=5)
    try:
        kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    except Exception:  # noqa: BLE001
        pass
    try:
        r = client.models.generate_content(model=name, contents=["Answer with one letter: A or B."],
                                           config=types.GenerateContentConfig(**kw))
    except Exception as e:  # noqa: BLE001
        msg = str(e).split("\n")[0][:150]
        return f"REFUSED       {msg}"
    cand = (getattr(r, "candidates", None) or [None])[0]
    res = getattr(cand, "logprobs_result", None) if cand else None
    tops = getattr(res, "top_candidates", None) if res else None
    if not tops:
        return "callable, NO LOGPROBS (unusable for this study)"
    entries = getattr(tops[0], "candidates", None) or []
    pairs = [(getattr(e, "token", None), getattr(e, "log_probability", None)) for e in entries]
    return f"USABLE        {len(pairs)} logprob entries, e.g. {pairs[:2]}"


def main() -> int:
    load_dotenv()
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        print("set GOOGLE_API_KEY in .env")
        return 1
    from google import genai
    client = genai.Client(api_key=key)
    for name in CANDIDATES:
        print(f"{name:<26} {probe(client, name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
