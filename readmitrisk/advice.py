"""Optional Gemini summary, grounded in the model's own reasons.

The LLM never sees anything the model did not use, and it is told not to
diagnose or change doses. If no key is set or the call fails, the app falls
back to the rule-based checklist from ``care_actions``.
"""

from __future__ import annotations

import os

from .model import Prediction, care_actions

DEFAULT_MODEL = "gemini-2.5-flash"


def build_prompt(pred: Prediction) -> str:
    up = "\n".join(f"- {r.label}: {r.value}" for r in pred.reasons_up) or "- none"
    down = "\n".join(f"- {r.label}: {r.value}" for r in pred.reasons_down) or "- none"
    actions = "\n".join(f"- {a}" for a in care_actions(pred))
    return f"""You are helping a hospital discharge nurse plan follow-up for a diabetic patient.
A validated model estimated a {pred.risk:.0%} chance of readmission within 30 days
(risk tier: {pred.tier}; about {pred.tier_readmit_rate:.0%} of past patients in this tier came back).

Factors that raised this patient's score:
{up}

Factors that lowered it:
{down}

Suggested care-coordination steps:
{actions}

Write a short handoff note for the care team: 2 sentences explaining the score in plain
English using only the factors above, then at most 4 bullet points of concrete
discharge-planning steps. Do not diagnose, do not suggest medication doses, and do not
mention factors that are not listed. No headings."""


def _keys(secrets=None) -> list[str]:
    keys = []
    for source in (secrets or {}, os.environ):
        try:
            if source.get("GEMINI_API_KEY"):
                keys.append(str(source.get("GEMINI_API_KEY")))
            more = source.get("GEMINI_API_KEYS")
            if more:
                keys += [more] if isinstance(more, str) else [str(k) for k in more]
        except Exception:
            continue
    return [k.strip() for k in dict.fromkeys(keys) if k and k.strip()]


def gemini_note(pred: Prediction, secrets=None) -> str | None:
    """Return Gemini's handoff note, or None if Gemini is not set up or fails."""
    keys = _keys(secrets)
    if not keys:
        return None
    try:
        from google import genai
    except ImportError:
        return None
    model = (secrets or {}).get("GEMINI_MODEL") if secrets else None
    model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    prompt = build_prompt(pred)
    for key in keys:
        try:
            response = genai.Client(api_key=key).models.generate_content(model=model, contents=prompt)
            if response.text:
                return response.text.strip()
        except Exception:
            continue
    return None
