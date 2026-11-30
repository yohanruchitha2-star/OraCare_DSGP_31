"""Agent 2. Ask Grok to explain a Model 2 response."""

import json
import os
import sys
import urllib.request

# Paste your Groq key between the quotes, or leave this empty and set GROQ_API_KEY.
API_KEY = ""

API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b" 
UNAVAILABLE = "The written review is unavailable."

SYSTEM = """
You are Agent 2 in OraCare. Explain one Model 2 JSON result in everyday language.
Use only the fields in the JSON. Do not add a diagnosis, a cause, or a treatment.
Do not call the result a TNM stage.
If abstained is true, or confidence_score is below 0.50, say the model cannot estimate a stage and that the person should see a clinician. Do not name Localized, Regional, or Distant. Do not mention SHAP.
If abstained is false, name stage_estimate, give confidence_score as a percentage, mention the other scores, and explain the shap values that are present. Say which inputs raised or lowered the score. If tumor_size_provided is false, say lesion size was not entered.
End with the note field. If note is missing, say this is not a diagnosis and not a TNM stage.
""".strip()


def explain_model2(payload):
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dict")
    prepared = _prepare(payload)
    key = os.environ.get("GROQ_API_KEY", "").strip() or API_KEY.strip()
    if not key:
        return UNAVAILABLE
    body = {
        "model": MODEL,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(prepared)},
        ],
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "OraCare-Agent2/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        return text.replace("\u202f", " ").replace("\u00a0", " ")
    except Exception as error:
        detail = ""
        if hasattr(error, "read"):
            detail = error.read().decode("utf-8", errors="replace")
        return f"{UNAVAILABLE}\n{error}\n{detail}"


def _prepare(payload):
    prepared = dict(payload)
    confidence = _as_float(prepared.get("confidence_score"))
    if bool(prepared.get("abstained")) or confidence < 0.50:
        prepared["abstained"] = True
        prepared["stage_estimate"] = ""
        prepared.pop("shap", None)
    return prepared


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


if __name__ == "__main__":
    localized = {
        "stage_estimate": "Localized",
        "abstained": False,
        "confidence_score": 0.82,
        "scores": {"Localized": 0.82, "Regional": 0.13, "Distant": 0.05},
        "tumor_size_provided": True,
        "model_version": "histgradientboosting-v1",
        "note": "This is not a diagnosis and not a TNM stage. Please see a clinician.",
        "shap": {"age": 0.12, "gender": -0.03, "subsite": 0.21, "lesion_size_mm": 0.08},
    }
    abstained = {
        "stage_estimate": "",
        "abstained": True,
        "confidence_score": 0.41,
        "scores": {"Localized": 0.41, "Regional": 0.35, "Distant": 0.24},
        "tumor_size_provided": False,
        "model_version": "histgradientboosting-v1",
        "note": "This is not a diagnosis and not a TNM stage. Please see a clinician.",
    }
    for label, payload in (("ESTIMATE", localized), ("ABSTAIN", abstained)):
        line = f"{label}\n{explain_model2(payload)}\n"
        sys.stdout.buffer.write(line.encode("utf-8", errors="replace"))
