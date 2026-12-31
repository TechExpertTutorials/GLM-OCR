"""HTTP clients for Ollama (/api/generate) and OpenAI-compatible (/v1/chat/completions) APIs."""

# Defer evaluation of type annotations so stringified hints work cleanly across Python versions.
from __future__ import annotations

import base64
import json
import mimetypes
import urllib.error
import urllib.request
from pathlib import Path

# Task-specific prefixes expected by GLM-OCR prompt conventions.
DEFAULT_PROMPTS: dict[str, str] = {
    "text": "Text Recognition:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "figure": "Figure Recognition:",
    "markdown": (
        "Extract the document as clean Markdown. Preserve headings, "
        "key-value pairs, and Markdown tables without inventing values."
    ),
}


def encode_image(image_path: Path) -> tuple[str, str]:
    """Return (base64_data, mime_type) for an image file."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    mime_type, _ = mimetypes.guess_type(str(image_path))
    # Fallback to PNG if the extension isn't recognized by the OS/Python MIME database.
    if not mime_type:
        mime_type = "image/png"
    # Encode as ASCII text so it can be safely embedded inside a JSON payload.
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return b64, mime_type


def _post_json(
    url: str,
    payload: dict,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> dict:
    # Start with JSON content type, then allow caller headers (like Authorization) to override/extend.
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        # Read error body with replacement so non-UTF-8 server responses don't mask the HTTP status.
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to connect to {url}: {exc.reason}") from exc


def run_ocr(
    image_path: Path,
    *,
    backend: str = "ollama",
    base_url: str = "http://localhost:11434",
    model: str = "glm-ocr",
    prompt: str = DEFAULT_PROMPTS["text"],
    api_key: str | None = None,
    temperature: float = 0.0,
    timeout: float = 120.0,
) -> str:
    """Send an image to GLM-OCR and return the extracted text."""
    b64, mime_type = encode_image(image_path)
    # Normalize trailing slashes so endpoint concatenation doesn't produce double slashes.
    base = base_url.rstrip("/")

    if backend == "ollama":
        url = f"{base}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            # Ollama expects raw base64 strings (no data: URI prefix) in `images`.
            "images": [b64],
            # Disable streaming so `_post_json` can parse a single JSON object.
            "stream": False,
            "options": {"temperature": temperature},
        }
        result = _post_json(url, payload, timeout=timeout)
        return str(result.get("response", "")).strip()

    if backend == "openai":
        # Support base URLs that already include `/v1` (e.g., LiteLLM, vLLM, or proxies).
        if base.endswith("/v1"):
            url = f"{base}/chat/completions"
        else:
            url = f"{base}/v1/chat/completions"
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            # OpenAI-compatible multimodal endpoints expect a data URI here.
                            "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        result = _post_json(url, payload, headers=headers, timeout=timeout)
        choices = result.get("choices") or []
        if not choices:
            raise RuntimeError(f"Unexpected response without choices: {result}")
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        # Some OpenAI-compatible servers return structured content blocks instead of a plain string.
        if isinstance(content, list):
            parts = [str(item.get("text", "")) for item in content if isinstance(item, dict)]
            return "".join(parts).strip()
        return str(content).strip()

    raise ValueError(f"Unsupported backend: {backend!r}. Expected 'ollama' or 'openai'.")