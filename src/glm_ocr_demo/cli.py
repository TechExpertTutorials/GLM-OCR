"""Command-line interface for GLM-OCR_demo."""

# Defer evaluation of type annotations so stringified hints work cleanly across Python versions.
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Relative import assumes this file lives inside the package (e.g., glm_ocr_demo/cli.py).
from .client import DEFAULT_PROMPTS, run_ocr


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from .env without overriding existing environment variables."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        # Skip blank lines, comments, and malformed entries without an assignment.
        if not line or line.startswith("#") or "=" not in line:
            continue
        # Split on the first '=' only so values containing '=' (like base64 or URLs) stay intact.
        key, value = line.split("=", 1)
        key = key.strip()
        # Strip only outer matching quotes (simple parser; does not handle escapes or multiline values).
        value = value.strip().strip('"').strip("'")
        # Shell/process env vars win over .env defaults.
        if key and key not in os.environ:
            os.environ[key] = value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glm-ocr-demo",
        description="Run GLM-OCR on an image using local Ollama or an OpenAI-compatible API.",
    )
    parser.add_argument("image", type=Path, help="Path to the image file to OCR.")
    parser.add_argument(
        # Example: --task table
        "--task",
        choices=sorted(DEFAULT_PROMPTS.keys()),
        default="text",
        help="Preset OCR task prompt (default: text).",
    )
    parser.add_argument(
        # Example: --prompt "extract the invoice date from this image"
        "--prompt",
        default=None,
        help="Custom prompt override (takes precedence over --task).",
    )
    # Note: os.environ reads happen at parser-build time, so env changes after import won't affect defaults.
    parser.add_argument(
        "--backend",
        choices=["ollama", "openai"],
        default=os.environ.get("GLM_OCR_BACKEND", "ollama"),
        help="API backend to use (default: ollama).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("GLM_OCR_BASE_URL", "http://localhost:11434"),
        help="Base URL of the OCR server (default: http://localhost:11434).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GLM_OCR_MODEL", "glm-ocr"),
        help="Model name (default: glm-ocr).",
    )
    parser.add_argument(
        "--api-key",
        # Empty string falls back to None so unset/blank env vars don't send an empty Bearer token.
        default=os.environ.get("GLM_OCR_API_KEY") or None,
        help="Optional Bearer token for OpenAI-compatible APIs.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for deterministic OCR).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        # Will raise ValueError during import/parser setup if GLM_OCR_TIMEOUT is non-numeric.
        default=float(os.environ.get("GLM_OCR_TIMEOUT", "120")),
        help="Request timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the OCR output to.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    # Loads .env from the current working directory (not necessarily the package/repo root).
    _load_dotenv(Path(".env"))
    parser = build_parser()
    # Passing None tells argparse to read from sys.argv[1:].
    args = parser.parse_args(argv)

    # Explicit --prompt wins; otherwise fall back to the preset prompt for --task.
    prompt = args.prompt if args.prompt is not None else DEFAULT_PROMPTS[args.task]

    try:
        output_text = run_ocr(
            args.image,
            backend=args.backend,
            base_url=args.base_url,
            model=args.model,
            prompt=prompt,
            api_key=args.api_key,
            temperature=args.temperature,
            timeout=args.timeout,
        )
    except Exception as exc:
        # Print failures to stderr and return a non-zero exit code for CLI/script callers.
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.output:
        # Create missing parent directories automatically before writing.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text + "\n", encoding="utf-8")
        print(f"Saved OCR output to {args.output}")
    else:
        print(output_text)

    return 0


if __name__ == "__main__":
    # Forward the integer exit code to the OS process.
    raise SystemExit(main())