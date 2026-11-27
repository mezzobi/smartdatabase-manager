"""Small REST client for Gemini text generation."""
from __future__ import annotations

import json
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


def generate_content(
    system_instruction: str,
    user_content: str,
    api_key: str,
    model: str,
    *,
    history: list[dict[str, str]] | None = None,
    max_output_tokens: int = 700,
    response_mime_type: str | None = None,
) -> str:
    contents = []
    for message in (history or [])[-8:]:
        role = "user" if message.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": message["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_content}]})
    generation_config = {"maxOutputTokens": max_output_tokens, "temperature": 0}
    if response_mime_type:
        generation_config["responseMimeType"] = response_mime_type
    payload = json.dumps({
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": generation_config,
    }).encode("utf-8")
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{quote(model, safe='')}:generateContent"
    request = Request(
        endpoint,
        data=payload,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            error = json.loads(body).get("error", {})
            message = error.get("message", body) if isinstance(error, dict) else body
        except (json.JSONDecodeError, AttributeError):
            message = body or str(exc.reason)
        raise RuntimeError(f"Gemini API returned HTTP {exc.code}: {str(message)[:500]}") from exc

    candidates = result.get("candidates") or []
    if not candidates:
        reason = result.get("promptFeedback", {}).get("blockReason", "no response candidate")
        raise RuntimeError(f"Gemini returned no response: {reason}")
    parts = candidates[0].get("content", {}).get("parts", [])
    answer = "".join(part["text"] for part in parts if isinstance(part.get("text"), str)).strip()
    if not answer:
        raise RuntimeError("Gemini returned an empty response")
    return answer
