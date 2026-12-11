# Study Buddy

A NotebookLM-inspired Gradio workspace that combines Retrieval-Augmented Generation (RAG) Q&A over your study materials using **Ollama** with on-demand architectural diagram generation using **Stable Diffusion**.

## Features

- **Sources Panel** (adapted from `notebooks/exp.ipynb`)
  - Auto-indexes `lecture-notes.txt` at startup if present in the project root.
  - Upload `.txt`, `.md`, or `.pdf` files or paste study notes directly into the in-memory vector store.
  - Toggle individual active sources with checkboxes (`Select all` supported) so retrieval and Studio summaries are grounded only in selected materials.
- **Chat Panel**
  - Embeds queries with Ollama, retrieves top-k chunks via cosine similarity, injects the retrieved context into the prompt, and streams responses live.
  - Displays grounded **Source Citations (Top-K Retrieved)** with similarity scores in a scrollable drawer.
  - Includes quick starter prompt chips and a diagram mode selector:
    - `Auto (if needed)`: detects architectural/diagram intent via keywords and an LLM check.
    - `Always generate diagram`: generates an architectural diagram after every response.
    - `Text response only`: answers with text only.
- **Studio Panel** (adapted from `notebooks/Diffusion_Model_2.ipynb`)
  - **Architectural Diagram**: generates a schematic diagram from either the latest chat topic or a custom prompt using `StableDiffusionPipeline` (supports `cuda`, Apple Silicon `mps`, and `cpu`, with attention slicing).
  - **Study Guide**, **Key Concepts**, and **Briefing Doc**: generates structured study artifacts grounded in your active sources.
  - **Gallery** & **Settings** tabs: browse saved PNGs from `generated_diagrams/` and configure model IDs, Top-K citations, and diffusion inference steps.
- **Responsive Light-Theme Layout**
  - **Desktop (`>= 1025px`)**: single-viewport three-column workspace (`Sources` | `Chat` | `Studio`).
  - **Tablet (`641px – 1024px`)**: full-width `Chat` pinned on top with `Sources` and `Studio` side-by-side below.
  - **Mobile (`<= 640px`)**: `Chat` fills the primary screen area while `Sources` and `Studio` slide in from the left and right as side panels.

## Default Models

| Component | Default Model ID |
| --- | --- |
| Language Model (Ollama) | `hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF` |
| Embedding Model (Ollama) | `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf` |
| Diagram Diffusion Model | `runwayml/stable-diffusion-v1-5` |

All three model IDs can be changed from the **Studio → Settings** tab in the UI.

## Prerequisites

- **Python** `>= 3.13`
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **[Ollama](https://ollama.com/)** running locally (`ollama serve`) with the language and embedding models pulled:
  ```bash
  ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
  ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
  ```
- Network access / Hugging Face cache for downloading `runwayml/stable-diffusion-v1-5` on first diagram generation.

## Installation & Running

Using `uv`:
```bash
uv sync
uv run python main.py
```

Or using `pip`:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Once launched, open the local Gradio URL printed in the terminal (typically `http://127.0.0.1:7860`).

## Project Structure

```text
Study_buddy/
├── main.py                         # Gradio application (RAG, Diffusion, responsive UI)
├── notebooks/
│   ├── exp.ipynb                   # Prototype Ollama RAG notebook
│   └── Diffusion_Model_2.ipynb     # Prototype Stable Diffusion image generation notebook
├── generated_diagrams/             # Saved architectural diagram PNG outputs
├── pyproject.toml                  # Project metadata and uv dependencies
├── uv.lock                         # Locked dependency graph
├── requirements.txt                # Pip requirements (used by CI)
└── .github/workflows/ci.yml        # GitHub Actions flake8 lint workflow
```
