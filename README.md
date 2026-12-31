# GLM-OCR_demo

A lightweight, zero-dependency Python CLI for running **GLM-OCR** against a local **Ollama** server or any **OpenAI-compatible** vision API (vLLM, LM Studio, llama.cpp server, etc.).

## Prerequisites

- Python 3.10+ (or [`uv`](https://docs.astral.sh/uv/))
- [Ollama](https://ollama.com/) with the `glm-ocr` model pulled:

```bash
ollama pull glm-ocr
```

## Configuration

Copy `.env.example` to `.env` if you want to customize defaults:

```powershell
Copy-Item .env.example .env
```

Environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `GLM_OCR_BACKEND` | `ollama` | `ollama` (`/api/generate`) or `openai` (`/v1/chat/completions`) |
| `GLM_OCR_BASE_URL` | `http://localhost:11434` | Server base URL |
| `GLM_OCR_MODEL` | `glm-ocr` | Model identifier |
| `GLM_OCR_API_KEY` | *(empty)* | Bearer token for OpenAI-compatible APIs |
| `GLM_OCR_TIMEOUT` | `120` | Request timeout in seconds |

## Usage

Run directly with `uv`:

```powershell
# General text recognition (default)
uv run glm-ocr-demo path\to\image.png
uv run glm-ocr-demo 1-Invoice.png

# Table extraction
uv run glm-ocr-demo path\to\table.png --task table

# Formula or figure recognition
uv run glm-ocr-demo path\to\equation.png --task formula
uv run glm-ocr-demo path\to\diagram.png --task figure

# Custom prompt and save output to a file
uv run glm-ocr-demo path\to\invoice.png --prompt "Text Recognition:" -o invoice.md

# Use an OpenAI-compatible endpoint
uv run glm-ocr-demo path\to\image.png --backend openai --base-url http://localhost:8000/v1 --model glm-ocr
```

Or run as a module without installing:

```powershell
$env:PYTHONPATH = "src"
uv run python -m glm_ocr_demo.cli path\to\image.png
```

## Project Structure

```text
GLM-OCR_demo/
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
└── src/
    └── glm_ocr_demo/
        ├── __init__.py
        ├── client.py   # Ollama native + OpenAI-compatible API client
        └── cli.py      # CLI entry point
```


https://github.com/TechExpertTutorials/GLM-OCR

