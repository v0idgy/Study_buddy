"""Study Buddy Gradio Application (NotebookLM-inspired UI).

Combines RAG-based Q&A using Ollama (from notebooks/exp.ipynb) with on-demand
architectural diagram generation using Stable Diffusion (from
notebooks/Diffusion_Model_2.ipynb) inside a three-panel NotebookLM-style
workspace (Sources, Chat, Studio).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import threading
from typing import Any, Generator, Sequence

import gradio as gr
import ollama
from PIL import Image
from pypdf import PdfReader
import torch
from diffusers import StableDiffusionPipeline

DEFAULT_LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"
DEFAULT_EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
DEFAULT_DIFFUSION_MODEL = "runwayml/stable-diffusion-v1-5"
DEFAULT_NOTES_PATH = Path("lecture-notes.txt")
GENERATED_DIR = Path("generated_diagrams")

INSTRUCTION_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided "
    "context. Use the retrieved chunks to formulate your answer. If the "
    "information is not sufficient, say you don't know."
)

DIAGRAM_KEYWORDS = (
    "architectur",
    "diagram",
    "flowchart",
    "system design",
    "block diagram",
    "blueprint",
    "schematic",
    "pipeline",
    "topology",
    "workflow",
    "sequence diagram",
    "component diagram",
    "data flow",
    "infrastructure",
    "visualize",
    "draw",
    "illustrate",
    "sketch",
)

STUDIO_PROMPTS = {
    "study_guide": (
        "Create a clear, structured Study Guide from the provided sources. "
        "Include: 1) Core Overview, 2) Key Topics & Explanations, 3) Review Questions."
    ),
    "key_concepts": (
        "Extract the most important key concepts, terms, and definitions from "
        "the provided sources as a concise bulleted glossary."
    ),
    "briefing": (
        "Write an executive Briefing Document summarizing the main arguments, "
        "facts, and takeaways from the provided sources."
    ),
}

NOTEBOOKLM_CSS = """
:root, html, body, gradio-app, .gradio-container {
    color-scheme: light !important;
    --nlm-bg: #f5f7fa;
    --nlm-surface: #ffffff;
    --nlm-surface-alt: #f8fafc;
    --nlm-border: #dce2ea;
    --nlm-text: #1f2937;
    --nlm-muted: #5f6368;
    --nlm-accent: #1a73e8;
    --nlm-accent-soft: #e8f0fe;
}
html, body, gradio-app {
    background: var(--nlm-bg) !important;
    color: var(--nlm-text) !important;
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: hidden !important;
}
.gradio-container {
    background: var(--nlm-bg) !important;
    color: var(--nlm-text) !important;
    width: 100% !important;
    max-width: 100% !important;
    min-height: 100dvh !important;
    height: 100dvh !important;
    overflow: hidden !important;
    margin: 0 !important;
    padding: 4px 0 !important;
    box-sizing: border-box !important;
    display: flex !important;
    flex-direction: column !important;
    font-family: "Inter", "Google Sans", -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.gradio-container > .main,
.gradio-container .main,
.gradio-container .wrap,
.gradio-container .contain,
.gradio-container .contain > .column {
    max-width: 100% !important;
    width: 100% !important;
    flex: 1 1 0 !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
}
#nlm-header {
    flex: 0 0 auto !important;
    background: var(--nlm-surface);
    border: 1px solid var(--nlm-border);
    border-radius: 12px;
    padding: 6px 14px;
    margin-bottom: 8px;
    align-items: center;
}
#nlm-brand h1 {
    margin: 0 !important;
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: var(--nlm-text) !important;
}
#nlm-brand p {
    margin: 0 !important;
    font-size: 0.75rem !important;
    color: var(--nlm-muted) !important;
}
#nlm-workspace {
    display: flex !important;
    flex-wrap: nowrap !important;
    flex: 1 1 0 !important;
    min-height: 0 !important;
    gap: 10px !important;
    align-items: stretch !important;
}
#nlm-sources-panel {
    order: 1;
    flex: 3 1 240px !important;
}
#nlm-chat-panel {
    order: 2;
    flex: 6 1 420px !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    overflow: hidden !important;
}
#nlm-studio-panel {
    order: 3;
    flex: 4 1 280px !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    overflow: hidden !important;
}
.nlm-panel {
    background: var(--nlm-surface) !important;
    border: 1px solid var(--nlm-border) !important;
    border-radius: 14px !important;
    padding: 10px !important;
    height: 100% !important;
    min-height: 0 !important;
    flex-wrap: nowrap !important;
    overflow-y: auto !important;
    box-sizing: border-box !important;
}
.nlm-panel > * {
    flex-shrink: 0 !important;
}
#nlm-chatbot {
    flex: 1 1 0 !important;
    flex-shrink: 1 !important;
    min-height: 200px !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
}
#nlm-chatbot > div {
    flex: 1 1 auto !important;
    min-height: 0 !important;
    overflow-y: auto !important;
}
#nlm-citations {
    flex: 0 0 auto !important;
}
#nlm-citations-md {
    max-height: 120px !important;
    overflow-y: auto !important;
    padding-right: 4px !important;
}
#nlm-sources-list {
    max-height: 170px !important;
    overflow-y: auto !important;
}
#nlm-studio-tabs {
    flex: 1 1 0 !important;
    flex-shrink: 1 !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
}
#nlm-studio-tabs > .tabitem,
#nlm-studio-notes-tab {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    overflow-y: auto !important;
}
#nlm-studio-notes {
    max-height: none !important;
    min-height: 100% !important;
    height: auto !important;
    overflow: visible !important;
    padding-right: 4px !important;
}
#nlm-diagram-status {
    max-height: 78px !important;
    overflow-y: auto !important;
}
.nlm-panel-title {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    margin-bottom: 6px !important;
    padding-bottom: 4px !important;
    border-bottom: 1px solid var(--nlm-border);
}
.nlm-chip-row {
    gap: 6px !important;
    margin-bottom: 4px !important;
}
.nlm-chip button {
    border-radius: 999px !important;
    font-size: 0.75rem !important;
    padding: 4px 10px !important;
    background: var(--nlm-surface-alt) !important;
    border: 1px solid var(--nlm-border) !important;
}
.nlm-studio-grid {
    gap: 6px !important;
    margin-bottom: 6px !important;
}
.nlm-studio-card button {
    border-radius: 10px !important;
    padding: 8px 10px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    border: 1px solid var(--nlm-border) !important;
    background: var(--nlm-surface-alt) !important;
    text-align: left !important;
}
.nlm-studio-card-accent button {
    border-radius: 10px !important;
    padding: 8px 10px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    background: var(--nlm-accent-soft) !important;
    border: 1px solid var(--nlm-accent) !important;
}
#nlm-composer {
    flex: 0 0 auto !important;
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 6px !important;
    background: var(--nlm-surface-alt);
    border: 1px solid var(--nlm-border);
    border-radius: 14px;
    padding: 4px 8px;
    margin-top: 4px;
    align-items: center;
}
#nlm-composer > * {
    min-width: 0 !important;
}
#nlm-query-input {
    flex: 1 1 auto !important;
}
#nlm-diagram-mode {
    flex: 0 0 155px !important;
}
#nlm-send-btn {
    flex: 0 0 72px !important;
}
#nlm-status-badge p {
    text-align: right;
    font-size: 0.8rem;
    color: var(--nlm-muted);
    margin: 0;
}
#nlm-mobile-nav,
#nlm-close-sources,
#nlm-close-studio {
    display: none !important;
}
#nlm-drawer-backdrop {
    display: none !important;
    pointer-events: none !important;
}

/* Tablet view: single-viewport Grid with Chat pinned on top, Sources & Studio below */
@media (max-width: 1024px) and (min-width: 641px) {
    .gradio-container {
        height: 100dvh !important;
        min-height: 100dvh !important;
        overflow: hidden !important;
    }
    #nlm-workspace {
        display: grid !important;
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important;
        grid-template-rows: minmax(270px, 1.35fr) minmax(190px, 1fr) !important;
        flex: 1 1 0 !important;
        min-height: 0 !important;
        height: 100% !important;
        gap: 8px !important;
    }
    #nlm-chat-panel {
        grid-column: 1 / -1 !important;
        grid-row: 1 !important;
        width: 100% !important;
        min-width: 0 !important;
        height: 100% !important;
        overflow: hidden !important;
    }
    #nlm-chatbot {
        min-height: 140px !important;
    }
    #nlm-sources-panel,
    #nlm-studio-panel {
        grid-row: 2 !important;
        width: 100% !important;
        min-width: 0 !important;
        height: 100% !important;
        min-height: 0 !important;
        overflow-y: auto !important;
    }
    #nlm-sources-panel {
        grid-column: 1 !important;
    }
    #nlm-studio-panel {
        grid-column: 2 !important;
    }
}

/* Mobile view: Chat takes most of the screen; Sources & Studio slide in as side panels */
@media (max-width: 640px) {
    .gradio-container {
        height: 100dvh !important;
        min-height: 100dvh !important;
        overflow: hidden !important;
        padding: 0 !important;
    }
    .gradio-container > .main,
    .gradio-container .main,
    .gradio-container .wrap,
    .gradio-container .contain,
    .gradio-container .contain > .column {
        padding: 0 !important;
        margin: 0 !important;
    }
    #nlm-header {
        flex-wrap: wrap !important;
        gap: 6px !important;
        padding: 6px 10px !important;
        margin-bottom: 4px !important;
        border-radius: 0 !important;
        border-left: none !important;
        border-right: none !important;
    }
    #nlm-brand p {
        display: none !important;
    }
    #nlm-brand h1 {
        font-size: 1rem !important;
    }
    #nlm-status-badge p {
        text-align: right !important;
        font-size: 0.72rem !important;
    }
    #nlm-mobile-nav {
        display: flex !important;
        flex: 1 1 100% !important;
        gap: 8px !important;
        flex-wrap: nowrap !important;
    }
    #nlm-mobile-nav > * {
        flex: 1 1 0 !important;
        min-width: 0 !important;
    }
    #nlm-mob-sources-btn button,
    #nlm-mob-studio-btn button {
        width: 100% !important;
        border-radius: 10px !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        padding: 5px 8px !important;
    }
    #nlm-close-sources,
    #nlm-close-studio {
        display: inline-flex !important;
        flex: 0 0 auto !important;
        min-width: 34px !important;
    }
    #nlm-workspace {
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 0 !important;
        min-height: 0 !important;
        height: 100% !important;
        gap: 0 !important;
    }
    #nlm-chat-panel {
        flex: 1 1 0 !important;
        position: relative !important;
        z-index: 1 !important;
        width: 100% !important;
        min-width: 0 !important;
        height: 100% !important;
        min-height: 0 !important;
        overflow: hidden !important;
        padding: 8px !important;
        border-radius: 0 !important;
        border-left: none !important;
        border-right: none !important;
    }
    #nlm-chatbot {
        min-height: 180px !important;
    }
    #nlm-citations-md {
        max-height: 100px !important;
    }
    .nlm-chip-row {
        flex: 0 0 auto !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        -webkit-overflow-scrolling: touch;
        padding-bottom: 2px !important;
    }
    .nlm-chip {
        flex: 0 0 auto !important;
        min-width: max-content !important;
    }
    #nlm-composer {
        flex-wrap: wrap !important;
        gap: 6px !important;
        padding: 4px 6px !important;
    }
    #nlm-query-input {
        flex: 1 1 100% !important;
    }
    #nlm-diagram-mode {
        flex: 1 1 140px !important;
    }
    #nlm-send-btn {
        flex: 0 0 68px !important;
    }
    #nlm-composer textarea,
    #nlm-composer input {
        font-size: 16px !important;
    }
    #nlm-drawer-backdrop {
        display: none !important;
        position: fixed !important;
        inset: 0 !important;
        background: rgba(15, 23, 42, 0.38) !important;
        z-index: 900 !important;
        pointer-events: none !important;
    }
    #nlm-workspace.nlm-drawer-sources #nlm-drawer-backdrop,
    #nlm-workspace.nlm-drawer-studio #nlm-drawer-backdrop {
        display: block !important;
        pointer-events: auto !important;
    }
    #nlm-sources-panel,
    #nlm-studio-panel {
        position: fixed !important;
        top: 0 !important;
        bottom: 0 !important;
        height: 100dvh !important;
        max-height: 100dvh !important;
        min-width: 0 !important;
        z-index: 1000 !important;
        overflow-y: auto !important;
        padding: 12px !important;
        visibility: hidden !important;
        pointer-events: none !important;
        transition: transform 0.22s ease, visibility 0.22s ease !important;
    }
    #nlm-sources-panel {
        left: 0 !important;
        width: min(86vw, 330px) !important;
        border-radius: 0 16px 16px 0 !important;
        box-shadow: 4px 0 24px rgba(15, 23, 42, 0.18) !important;
        transform: translateX(-108%) !important;
    }
    #nlm-studio-panel {
        right: 0 !important;
        width: min(90vw, 360px) !important;
        border-radius: 16px 0 0 16px !important;
        box-shadow: -4px 0 24px rgba(15, 23, 42, 0.18) !important;
        transform: translateX(108%) !important;
    }
    #nlm-workspace.nlm-drawer-sources #nlm-sources-panel,
    #nlm-workspace.nlm-drawer-studio #nlm-studio-panel {
        transform: translateX(0) !important;
        visibility: visible !important;
        pointer-events: auto !important;
    }
}

/* Ultra-short tablet/desktop window fallback: sticky chat panel stays pinned at top */
@media (min-width: 641px) and (max-height: 540px) {
    .gradio-container {
        height: auto !important;
        overflow-y: auto !important;
    }
    .gradio-container > .main,
    .gradio-container .main > .wrap,
    .gradio-container .contain,
    .gradio-container .contain > .column {
        flex: 0 0 auto !important;
    }
    #nlm-workspace {
        display: flex !important;
        flex-direction: column !important;
        flex: 0 0 auto !important;
        height: auto !important;
    }
    #nlm-chat-panel {
        position: sticky !important;
        top: 4px !important;
        z-index: 20 !important;
        order: 1 !important;
        height: clamp(280px, 75dvh, 420px) !important;
    }
    #nlm-sources-panel {
        order: 2 !important;
        height: auto !important;
    }
    #nlm-studio-panel {
        order: 3 !important;
        height: auto !important;
    }
}
"""

FORCE_LIGHT_THEME_JS = """() => {
  const stripDark = () => {
    for (const el of [
      document.documentElement,
      document.body,
      document.querySelector('gradio-app'),
    ]) {
      if (el && el.classList.contains('dark')) {
        el.classList.remove('dark');
      }
    }
  };
  stripDark();
  const obs = new MutationObserver(stripDark);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  obs.observe(document.body, { attributes: true, attributeFilter: ['class'] });

  const ensureBackdrop = () => {
    const ws = document.getElementById('nlm-workspace');
    if (ws && !document.getElementById('nlm-drawer-backdrop')) {
      const backdrop = document.createElement('div');
      backdrop.id = 'nlm-drawer-backdrop';
      ws.prepend(backdrop);
    }
  };
  ensureBackdrop();

  if (!window.__nlmDrawerBound) {
    window.__nlmDrawerBound = true;
    const closeDrawers = () => {
      const ws = document.getElementById('nlm-workspace');
      if (ws) ws.classList.remove('nlm-drawer-sources', 'nlm-drawer-studio');
    };
    document.addEventListener('click', (evt) => {
      const target = evt.target;
      if (!(target instanceof Element)) return;
      ensureBackdrop();
      const ws = document.getElementById('nlm-workspace');
      if (!ws) return;
      if (target.closest('#nlm-mob-sources-btn')) {
        evt.preventDefault();
        const open = ws.classList.contains('nlm-drawer-sources');
        closeDrawers();
        if (!open) ws.classList.add('nlm-drawer-sources');
      } else if (target.closest('#nlm-mob-studio-btn')) {
        evt.preventDefault();
        const open = ws.classList.contains('nlm-drawer-studio');
        closeDrawers();
        if (!open) ws.classList.add('nlm-drawer-studio');
      } else if (
        target.closest('#nlm-close-sources') ||
        target.closest('#nlm-close-studio') ||
        target.id === 'nlm-drawer-backdrop'
      ) {
        evt.preventDefault();
        closeDrawers();
      }
    });
    document.addEventListener('keydown', (evt) => {
      if (evt.key === 'Escape') closeDrawers();
    });
  }
}"""

VectorEntry = tuple[str, list[float]]

_VECTOR_DB_LOCK = threading.Lock()
VECTOR_DB: list[VectorEntry] = []
SOURCE_REGISTRY: dict[str, list[VectorEntry]] = {}

_PIPELINE_LOCK = threading.Lock()
_PIPELINE_CACHE: dict[tuple[str, str], StableDiffusionPipeline] = {}


def cosine_similarity(vec1: Sequence[float], vec2: Sequence[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def add_chunk_to_vector_db(
    chunk: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    source_name: str = "manual",
) -> None:
    """Embed a text chunk with Ollama and append it to the vector DB."""
    response = ollama.embed(embedding_model, input=chunk)
    embedding = response["embeddings"][0]
    entry = (chunk, embedding)
    with _VECTOR_DB_LOCK:
        VECTOR_DB.append(entry)
        SOURCE_REGISTRY.setdefault(source_name, []).append(entry)


def split_text_into_chunks(text: str, max_chars: int = 700) -> list[str]:
    """Split raw text into clean, bounded chunks for embedding."""
    chunks: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if len(line) <= max_chars:
            chunks.append(line)
            continue
        for start in range(0, len(line), max_chars):
            part = line[start:start + max_chars].strip()
            if part:
                chunks.append(part)
    return chunks


def extract_text_from_file(file_path: str | Path) -> str:
    """Extract plain text from .txt, .md, or .pdf files."""
    path = Path(file_path)
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return path.read_text(encoding="utf-8", errors="replace")


def _format_source_choice(name: str, count: int) -> str:
    """Format a source entry label for the Sources checkbox list."""
    return f"{name} ({count} chunks)"


def _parse_source_name(choice: str) -> str:
    """Extract the source key from a formatted source choice label."""
    if " (" in choice and choice.endswith(" chunks)"):
        return choice.rsplit(" (", 1)[0]
    return choice


def get_source_choices() -> list[str]:
    """Return formatted source labels currently stored in SOURCE_REGISTRY."""
    with _VECTOR_DB_LOCK:
        return [
            _format_source_choice(name, len(entries))
            for name, entries in SOURCE_REGISTRY.items()
            if entries
        ]


def get_notebook_badge_text(selected_sources: Sequence[str] | None = None) -> str:
    """Return a concise status string for the header badge."""
    with _VECTOR_DB_LOCK:
        total_sources = len(SOURCE_REGISTRY)
        total_chunks = len(VECTOR_DB)
    active = len(selected_sources) if selected_sources is not None else total_sources
    return f"**{active}/{total_sources}** sources active · **{total_chunks}** chunks indexed"


def _collect_source_chunks(
    files: list[str] | str | None,
    pasted_text: str,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Read uploaded files and pasted text into (source_name, chunk) pairs."""
    pairs: list[tuple[str, str]] = []
    errors: list[str] = []

    if files:
        file_list = [files] if isinstance(files, str) else list(files)
        for file_item in file_list:
            name = Path(file_item).name
            try:
                content = extract_text_from_file(file_item)
                for chunk in split_text_into_chunks(content):
                    pairs.append((name, chunk))
            except Exception as exc:
                errors.append(f"Failed to read '{name}': {exc}")

    if pasted_text and pasted_text.strip():
        label = f"Pasted Note {datetime.now().strftime('%H:%M:%S')}"
        for chunk in split_text_into_chunks(pasted_text):
            pairs.append((label, chunk))

    return pairs, errors


def index_notes(
    files: list[str] | str | None,
    pasted_text: str,
    embedding_model: str,
    clear_existing: bool,
    progress: gr.Progress | None = None,
) -> str:
    """Load, chunk, embed, and store notes in VECTOR_DB."""
    pairs, errors = _collect_source_chunks(files, pasted_text)
    if errors:
        return errors[0]

    if not pairs:
        with _VECTOR_DB_LOCK:
            total = len(VECTOR_DB)
        return f"No new text found to index. Current Vector DB size: {total} chunks."

    if clear_existing:
        with _VECTOR_DB_LOCK:
            VECTOR_DB.clear()
            SOURCE_REGISTRY.clear()

    added = 0
    total_new = len(pairs)
    for idx, (source_name, chunk) in enumerate(pairs, start=1):
        if progress is not None:
            progress((idx - 1) / total_new, desc=f"Embedding chunk {idx}/{total_new}")
        try:
            add_chunk_to_vector_db(
                chunk,
                embedding_model=embedding_model,
                source_name=source_name,
            )
            added += 1
        except Exception as exc:
            return (
                f"Indexed {added}/{total_new} chunks before Ollama error: {exc}. "
                f"Ensure Ollama is running and '{embedding_model}' is pulled."
            )

    with _VECTOR_DB_LOCK:
        total_db = len(VECTOR_DB)
    unique_sources = list(dict.fromkeys(name for name, _ in pairs))
    return (
        f"Indexed {added} chunks from {', '.join(unique_sources)}. "
        f"Total Vector DB size: {total_db} chunks."
    )


def handle_add_sources(
    files: list[str] | str | None,
    pasted_text: str,
    embedding_model: str,
    clear_existing: bool,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str, Any, str, Any, str]:
    """UI handler for adding sources and refreshing the NotebookLM Sources list."""
    status = index_notes(
        files=files,
        pasted_text=pasted_text,
        embedding_model=embedding_model,
        clear_existing=clear_existing,
        progress=progress,
    )
    choices = get_source_choices()
    badge = get_notebook_badge_text(choices)
    return (
        status,
        gr.update(choices=choices, value=choices),
        badge,
        None,
        "",
    )


def clear_vector_db() -> str:
    """Clear all chunks and sources from VECTOR_DB."""
    with _VECTOR_DB_LOCK:
        VECTOR_DB.clear()
        SOURCE_REGISTRY.clear()
    return "All sources cleared. 0 chunks loaded."


def handle_clear_sources() -> tuple[str, Any, str]:
    """UI handler for clearing all indexed sources."""
    status = clear_vector_db()
    return status, gr.update(choices=[], value=[]), get_notebook_badge_text([])


def _get_search_snapshot(
    selected_sources: Sequence[str] | None,
) -> list[tuple[str, VectorEntry]]:
    """Return a list of (source_name, VectorEntry) filtered by selected_sources."""
    with _VECTOR_DB_LOCK:
        if selected_sources is None:
            if SOURCE_REGISTRY:
                items: list[tuple[str, VectorEntry]] = []
                for name, entries in SOURCE_REGISTRY.items():
                    items.extend((name, entry) for entry in entries)
                if len(items) == len(VECTOR_DB):
                    return items
            return [("notes", entry) for entry in VECTOR_DB]

        if not selected_sources:
            return []

        wanted = {_parse_source_name(item) for item in selected_sources}
        filtered: list[tuple[str, VectorEntry]] = []
        for name, entries in SOURCE_REGISTRY.items():
            if name in wanted:
                filtered.extend((name, entry) for entry in entries)
        return filtered


def retriever(
    query: str,
    top_k: int = 3,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    selected_sources: Sequence[str] | None = None,
) -> list[tuple[str, float]]:
    """Retrieve the top-k most similar chunks from VECTOR_DB."""
    snapshot = _get_search_snapshot(selected_sources)
    if not snapshot:
        return []

    query_embedding = ollama.embed(embedding_model, input=query)["embeddings"][0]
    similarities = [
        (chunk, cosine_similarity(query_embedding, embedding))
        for _, (chunk, embedding) in snapshot
    ]
    similarities.sort(key=lambda item: item[1], reverse=True)
    return similarities[: max(1, int(top_k))]


def build_rag_messages(
    query: str,
    retrieved: list[tuple[str, float]],
) -> list[dict[str, str]]:
    """Construct chat messages combining system instructions and retrieved context."""
    if retrieved:
        context_block = "\n".join(
            f"[{idx}] {chunk.strip()}"
            for idx, (chunk, _) in enumerate(retrieved, start=1)
        )
        system_content = f"{INSTRUCTION_PROMPT}\n\nRetrieved Context:\n{context_block}"
    else:
        system_content = (
            f"{INSTRUCTION_PROMPT}\n\n"
            "Note: No lecture notes or sources are currently selected in the Vector DB."
        )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": query},
    ]


def format_retrieved_markdown(retrieved: list[tuple[str, float]]) -> str:
    """Format retrieved chunks and scores as NotebookLM-style source citations."""
    if not retrieved:
        return "_No source citations retrieved for this turn._"
    lines = ["**Grounded Source Citations:**"]
    for idx, (chunk, score) in enumerate(retrieved, start=1):
        lines.append(f"- **[{idx}]** `(similarity: {score:.4f})` {chunk.strip()}")
    return "\n\n".join(lines)


def needs_architectural_diagram(
    query: str,
    mode: str,
    language_model: str,
) -> bool:
    """Decide whether to generate an architectural diagram for the user's query."""
    if mode == "Text response only":
        return False
    if mode == "Always generate diagram":
        return True

    lowered = query.lower()
    if any(keyword in lowered for keyword in DIAGRAM_KEYWORDS):
        return True

    classifier_prompt = (
        "Does answering the following user query meaningfully benefit from an "
        "architectural diagram, system block diagram, or technical schematic? "
        "Reply with ONLY YES or NO.\n\n"
        f"Query: {query}"
    )
    try:
        res = ollama.chat(
            model=language_model,
            messages=[{"role": "user", "content": classifier_prompt}],
            stream=False,
        )
        verdict = res["message"]["content"].strip().lower()
        return verdict.startswith("yes")
    except Exception:
        return False


def build_diagram_prompt(
    query: str,
    answer_text: str,
    language_model: str | None = None,
    enhance_style: bool = True,
) -> str:
    """Create a concise Stable Diffusion prompt for an architectural diagram."""
    topic = query.strip()
    if language_model:
        system_msg = (
            "Rewrite the user's topic into a concise 20-35 word Stable Diffusion "
            "image prompt for a clean technical architectural diagram. Mention "
            "key components, blocks, arrows, and schematic blueprint layout. "
            "Output ONLY the prompt text."
        )
        user_msg = f"Query: {query}\nContext summary: {answer_text[:500]}"
        try:
            res = ollama.chat(
                model=language_model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                stream=False,
            )
            candidate = " ".join(res["message"]["content"].strip().split())
            if candidate:
                topic = candidate[:320]
        except Exception:
            pass

    if not enhance_style:
        return topic

    return (
        f"Technical software architectural diagram of {topic}, "
        "clean schematic block diagram, connected nodes and arrows, "
        "minimalist flat vector blueprint style, white background, crisp lines"
    )


def get_diffusion_device_and_dtype() -> tuple[str, torch.dtype]:
    """Select the best available PyTorch device and compatible dtype."""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def get_diffusion_pipeline(model_id: str) -> tuple[StableDiffusionPipeline, str]:
    """Load and cache the StableDiffusionPipeline for the target device."""
    device, dtype = get_diffusion_device_and_dtype()
    cache_key = (model_id, device)
    with _PIPELINE_LOCK:
        if cache_key not in _PIPELINE_CACHE:
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
            )
            pipe = pipe.to(device)
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
            _PIPELINE_CACHE[cache_key] = pipe
        return _PIPELINE_CACHE[cache_key], device


def generate_diagram_image(
    prompt: str,
    model_id: str = DEFAULT_DIFFUSION_MODEL,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = -1,
) -> tuple[Image.Image, Path]:
    """Generate and save an architectural diagram image using Stable Diffusion."""
    pipe, device = get_diffusion_pipeline(model_id)
    generator = None
    if seed >= 0:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_inference_steps": int(num_inference_steps),
        "guidance_scale": float(guidance_scale),
        "generator": generator,
    }

    if device == "cuda":
        with torch.autocast("cuda"):
            image = pipe(**kwargs).images[0]
    else:
        image = pipe(**kwargs).images[0]

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = GENERATED_DIR / f"diagram_{timestamp}.png"
    image.save(output_path)
    return image, output_path


def _append_chat_turn(
    history: list[dict[str, str]] | None,
    query: str,
) -> list[dict[str, str]]:
    """Copy chat history and append a new user/assistant turn."""
    updated = list(history or [])
    updated.append({"role": "user", "content": query})
    updated.append({"role": "assistant", "content": ""})
    return updated


def _retrieve_for_query(
    query: str,
    top_k: int,
    embedding_model: str,
    selected_sources: Sequence[str] | None,
) -> tuple[list[tuple[str, float]], str, str | None]:
    """Retrieve chunks and return (retrieved, formatted_md, error_message)."""
    snapshot = _get_search_snapshot(selected_sources)
    if not snapshot:
        return [], format_retrieved_markdown([]), None

    try:
        retrieved = retriever(
            query,
            top_k=top_k,
            embedding_model=embedding_model,
            selected_sources=selected_sources,
        )
        return retrieved, format_retrieved_markdown(retrieved), None
    except Exception as exc:
        err = (
            f"Retrieval failed ({exc}). Ensure Ollama is running and "
            f"'{embedding_model}' is available."
        )
        return [], format_retrieved_markdown([]), err


def _generate_query_diagram(
    query: str,
    answer_text: str,
    language_model: str,
    diffusion_model: str,
    diffusion_steps: int,
) -> tuple[str | None, str]:
    """Generate a diagram for a chat query and return (image_path, status_msg)."""
    sd_prompt = build_diagram_prompt(
        query,
        answer_text,
        language_model=language_model,
        enhance_style=True,
    )
    try:
        _, saved_path = generate_diagram_image(
            prompt=sd_prompt,
            model_id=diffusion_model,
            num_inference_steps=diffusion_steps,
        )
        return str(saved_path), f"Diagram generated (`{saved_path}`)\n\n**Prompt:** {sd_prompt}"
    except Exception as exc:
        return None, f"Diagram generation failed: {exc}"


def _stream_chat_tokens(
    language_model: str,
    messages: list[dict[str, str]],
    history: list[dict[str, str]],
    retrieved_md: str,
) -> Generator[tuple[list[dict[str, str]], str | None, str, str, str], None, tuple[str, bool]]:
    """Stream Ollama chat tokens into history and return (accumulated_text, had_error)."""
    accumulated = ""
    try:
        stream = ollama.chat(model=language_model, messages=messages, stream=True)
        for chunk in stream:
            delta = chunk.get("message", {}).get("content", "")
            if not delta:
                continue
            accumulated += delta
            history[-1]["content"] = accumulated
            yield history, None, "Streaming text response...", retrieved_md, ""
    except Exception as exc:
        history[-1]["content"] = (
            f"Ollama chat failed ({exc}). Ensure Ollama is running and "
            f"'{language_model}' is pulled."
        )
        yield history, None, "Chat generation error.", retrieved_md, ""
        return "", True
    return accumulated, False


def handle_query(
    query: str,
    history: list[dict[str, str]] | None,
    diagram_mode: str,
    top_k: int,
    language_model: str,
    embedding_model: str,
    diffusion_model: str,
    diffusion_steps: int,
    selected_sources: Sequence[str] | None = None,
) -> Generator[tuple[list[dict[str, str]], str | None, str, str, str], None, None]:
    """Handle a user query: retrieve context, stream LLM response, and generate diagram if needed."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        yield list(history or []), None, "Please enter a query.", format_retrieved_markdown([]), ""
        return

    updated_history = _append_chat_turn(history, cleaned_query)
    retrieved, retrieved_md, ret_err = _retrieve_for_query(
        cleaned_query,
        top_k=top_k,
        embedding_model=embedding_model,
        selected_sources=selected_sources,
    )
    if ret_err:
        updated_history[-1]["content"] = ret_err
        yield updated_history, None, "Retrieval error.", retrieved_md, ""
        return

    messages = build_rag_messages(cleaned_query, retrieved)
    accumulated, had_error = yield from _stream_chat_tokens(
        language_model,
        messages,
        updated_history,
        retrieved_md,
    )
    if had_error:
        return

    if not accumulated:
        updated_history[-1]["content"] = "_No response generated._"

    if not needs_architectural_diagram(cleaned_query, diagram_mode, language_model):
        yield updated_history, None, "No architectural diagram needed for this query.", retrieved_md, ""
        return

    yield updated_history, None, "Generating architectural diagram in Studio...", retrieved_md, ""
    img_path, status = _generate_query_diagram(
        cleaned_query,
        accumulated,
        language_model,
        diffusion_model,
        diffusion_steps,
    )
    yield updated_history, img_path, status, retrieved_md, ""


def handle_direct_diagram(
    prompt: str,
    enhance_style: bool,
    diffusion_model: str,
    steps: int,
    guidance_scale: float,
    seed: int,
) -> tuple[str | None, str]:
    """Generate a diagram directly from the Studio panel."""
    cleaned = (prompt or "").strip()
    if not cleaned:
        return None, "Please enter a diagram prompt."

    final_prompt = build_diagram_prompt(
        cleaned,
        "",
        language_model=None,
        enhance_style=enhance_style,
    )
    try:
        _, saved_path = generate_diagram_image(
            prompt=final_prompt,
            model_id=diffusion_model,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        return str(saved_path), f"Saved to `{saved_path}`\n\n**Prompt used:** {final_prompt}"
    except Exception as exc:
        return None, f"Diagram generation failed: {exc}"


def generate_studio_note(
    note_kind: str,
    selected_sources: Sequence[str] | None,
    language_model: str,
    embedding_model: str,
    top_k: int,
) -> str:
    """Generate a NotebookLM-style Studio artifact (Study Guide, Key Concepts, Briefing)."""
    task_prompt = STUDIO_PROMPTS.get(note_kind, STUDIO_PROMPTS["study_guide"])
    snapshot = _get_search_snapshot(selected_sources)
    if not snapshot:
        return (
            "_Add and select at least one source in the **Sources** panel first "
            "to generate Studio notes._"
        )

    retrieved, _, err = _retrieve_for_query(
        task_prompt,
        top_k=max(5, int(top_k)),
        embedding_model=embedding_model,
        selected_sources=selected_sources,
    )
    if err:
        return err

    messages = build_rag_messages(task_prompt, retrieved)
    try:
        res = ollama.chat(model=language_model, messages=messages, stream=False)
        return res["message"]["content"].strip() or "_No content generated._"
    except Exception as exc:
        return (
            f"Studio generation failed ({exc}). Ensure Ollama is running and "
            f"'{language_model}' is pulled."
        )


def handle_diagram_from_chat(
    history: list[dict[str, str]] | None,
    custom_prompt: str,
    enhance_style: bool,
    diffusion_model: str,
    steps: int,
    guidance_scale: float,
    seed: int,
    language_model: str,
) -> tuple[str | None, str]:
    """Generate a Studio diagram from either a custom prompt or the latest chat turn."""
    prompt = (custom_prompt or "").strip()
    if not prompt and history:
        last_user = next(
            (m["content"] for m in reversed(history) if m.get("role") == "user"),
            "",
        )
        last_assistant = next(
            (m["content"] for m in reversed(history) if m.get("role") == "assistant"),
            "",
        )
        if last_user:
            prompt = build_diagram_prompt(
                last_user,
                last_assistant,
                language_model=language_model,
                enhance_style=enhance_style,
            )
            enhance_style = False

    return handle_direct_diagram(
        prompt=prompt,
        enhance_style=enhance_style,
        diffusion_model=diffusion_model,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
    )


def preload_default_notes() -> str:
    """Auto-index lecture-notes.txt if it exists in the working directory."""
    if not DEFAULT_NOTES_PATH.exists():
        return (
            "No `lecture-notes.txt` found. Click **Add sources** to upload "
            "`.txt`, `.md`, or `.pdf` files or paste study notes."
        )
    return index_notes(
        files=str(DEFAULT_NOTES_PATH),
        pasted_text="",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        clear_existing=True,
    )


def _list_saved_diagrams() -> list[str]:
    """Return paths to previously saved diagram PNGs, newest first."""
    if not GENERATED_DIR.exists():
        return []
    files = sorted(GENERATED_DIR.glob("*.png"), reverse=True)
    return [str(p) for p in files[:12]]


def _build_sources_panel(initial_kb_status: str) -> dict[str, Any]:
    """Build the left-hand NotebookLM Sources panel."""
    initial_choices = get_source_choices()
    with gr.Column(
        scale=3,
        min_width=220,
        elem_id="nlm-sources-panel",
        elem_classes=["nlm-panel"],
    ):
        with gr.Row():
            gr.Markdown("### Sources", elem_classes=["nlm-panel-title"])
            gr.Button("✕", size="sm", scale=0, elem_id="nlm-close-sources")
        with gr.Accordion("+ Add sources", open=len(initial_choices) == 0):
            notes_files = gr.File(
                label="Upload .txt, .md, or .pdf",
                file_count="multiple",
                file_types=[".txt", ".md", ".pdf"],
                height=72,
            )
            pasted_notes = gr.Textbox(
                label="Paste copied text",
                lines=2,
                placeholder="Paste lecture notes or excerpts...",
            )
            with gr.Row():
                clear_before_index = gr.Checkbox(
                    label="Replace existing",
                    value=False,
                    scale=1,
                )
                index_btn = gr.Button("Add", variant="primary", size="sm", scale=1)

        selected_sources = gr.CheckboxGroup(
            label="Active sources",
            choices=initial_choices,
            value=initial_choices,
            show_select_all=True,
            elem_id="nlm-sources-list",
        )
        clear_db_btn = gr.Button("Clear all sources", size="sm")
        kb_status = gr.Markdown(value=initial_kb_status)

    return {
        "notes_files": notes_files,
        "pasted_notes": pasted_notes,
        "clear_before_index": clear_before_index,
        "index_btn": index_btn,
        "selected_sources": selected_sources,
        "clear_db_btn": clear_db_btn,
        "kb_status": kb_status,
    }


def _build_chat_panel() -> dict[str, Any]:
    """Build the center NotebookLM Chat panel."""
    with gr.Column(
        scale=6,
        min_width=260,
        elem_id="nlm-chat-panel",
        elem_classes=["nlm-panel"],
    ):
        with gr.Row():
            gr.Markdown("### Chat", elem_classes=["nlm-panel-title"])
            clear_chat_btn = gr.Button("Clear chat", size="sm", scale=0)

        with gr.Row(elem_classes=["nlm-chip-row"]):
            chip_summary = gr.Button(
                "Summarize key concepts",
                size="sm",
                elem_classes=["nlm-chip"],
            )
            chip_arch = gr.Button(
                "Explain architecture with diagram",
                size="sm",
                elem_classes=["nlm-chip"],
            )
            chip_flow = gr.Button(
                "Draw system pipeline",
                size="sm",
                elem_classes=["nlm-chip"],
            )

        chatbot = gr.Chatbot(
            label="Notebook Chat",
            height=None,
            min_height=200,
            elem_id="nlm-chatbot",
            placeholder=(
                "### Welcome to Study Buddy\n"
                "Add lecture notes in **Sources**, then ask questions "
                "or request an architectural diagram."
            ),
        )

        with gr.Accordion("Source Citations (Top-K Retrieved)", open=False, elem_id="nlm-citations"):
            retrieved_output = gr.Markdown(
                value="_No source citations retrieved yet._",
                elem_id="nlm-citations-md",
            )

        with gr.Row(elem_id="nlm-composer"):
            query_input = gr.Textbox(
                show_label=False,
                placeholder="Start typing... (e.g., 'Explain RAG architecture')",
                lines=1,
                max_lines=3,
                scale=5,
                container=False,
                elem_id="nlm-query-input",
            )
            diagram_mode = gr.Dropdown(
                show_label=False,
                choices=[
                    "Auto (if needed)",
                    "Always generate diagram",
                    "Text response only",
                ],
                value="Auto (if needed)",
                scale=2,
                container=False,
                elem_id="nlm-diagram-mode",
            )
            ask_btn = gr.Button(
                "Send",
                variant="primary",
                size="sm",
                scale=1,
                elem_id="nlm-send-btn",
            )

    return {
        "clear_chat_btn": clear_chat_btn,
        "chip_summary": chip_summary,
        "chip_arch": chip_arch,
        "chip_flow": chip_flow,
        "chatbot": chatbot,
        "retrieved_output": retrieved_output,
        "query_input": query_input,
        "diagram_mode": diagram_mode,
        "ask_btn": ask_btn,
    }


def _build_studio_panel() -> dict[str, Any]:
    """Build the right-hand NotebookLM Studio panel."""
    with gr.Column(
        scale=4,
        min_width=240,
        elem_id="nlm-studio-panel",
        elem_classes=["nlm-panel"],
    ):
        with gr.Row():
            gr.Markdown("### Studio", elem_classes=["nlm-panel-title"])
            gr.Button("✕", size="sm", scale=0, elem_id="nlm-close-studio")
        with gr.Row(elem_classes=["nlm-studio-grid"]):
            btn_diagram = gr.Button(
                "Architectural Diagram",
                size="sm",
                elem_classes=["nlm-studio-card-accent"],
            )
            btn_study_guide = gr.Button(
                "Study Guide",
                size="sm",
                elem_classes=["nlm-studio-card"],
            )
        with gr.Row(elem_classes=["nlm-studio-grid"]):
            btn_key_concepts = gr.Button(
                "Key Concepts",
                size="sm",
                elem_classes=["nlm-studio-card"],
            )
            btn_briefing = gr.Button(
                "Briefing Doc",
                size="sm",
                elem_classes=["nlm-studio-card"],
            )

        with gr.Tabs(elem_id="nlm-studio-tabs") as studio_tabs:
            with gr.Tab("Diagram", id="diagram"):
                diagram_output = gr.Image(
                    label="Generated Diagram",
                    type="filepath",
                    height=220,
                )
                diagram_status = gr.Markdown(
                    value="_Diagrams from Chat or Studio appear here._",
                    elem_id="nlm-diagram-status",
                )
                studio_prompt = gr.Textbox(
                    label="Custom Diagram Prompt (optional)",
                    lines=1,
                    placeholder="Optional custom diagram prompt...",
                )
                with gr.Accordion("Diffusion Controls", open=False):
                    studio_enhance = gr.Checkbox(
                        label="Enhance with schematic blueprint style",
                        value=True,
                    )
                    studio_guidance = gr.Slider(
                        label="Guidance Scale",
                        minimum=1.0,
                        maximum=15.0,
                        step=0.5,
                        value=7.5,
                    )
                    studio_seed = gr.Number(
                        label="Seed (-1 for random)",
                        value=-1,
                        precision=0,
                    )

            with gr.Tab("Notes", id="notes", elem_id="nlm-studio-notes-tab"):
                studio_notes_output = gr.Markdown(
                    value="_Click **Study Guide**, **Key Concepts**, or **Briefing Doc** above._",
                    elem_id="nlm-studio-notes",
                )

            with gr.Tab("Gallery", id="gallery"):
                diagram_gallery = gr.Gallery(
                    label="Saved Diagrams",
                    value=_list_saved_diagrams(),
                    columns=2,
                    height=310,
                )

            with gr.Tab("Settings", id="settings"):
                language_model_input = gr.Textbox(
                    label="Ollama Language Model",
                    value=DEFAULT_LANGUAGE_MODEL,
                )
                embedding_model_input = gr.Textbox(
                    label="Ollama Embedding Model",
                    value=DEFAULT_EMBEDDING_MODEL,
                )
                diffusion_model_input = gr.Textbox(
                    label="Diffusers Model",
                    value=DEFAULT_DIFFUSION_MODEL,
                )
                top_k_slider = gr.Slider(
                    label="Top-K Citations",
                    minimum=1,
                    maximum=10,
                    step=1,
                    value=3,
                )
                diffusion_steps_slider = gr.Slider(
                    label="Diffusion Steps",
                    minimum=10,
                    maximum=50,
                    step=5,
                    value=30,
                )

    return {
        "studio_tabs": studio_tabs,
        "btn_diagram": btn_diagram,
        "btn_study_guide": btn_study_guide,
        "btn_key_concepts": btn_key_concepts,
        "btn_briefing": btn_briefing,
        "diagram_output": diagram_output,
        "diagram_status": diagram_status,
        "studio_prompt": studio_prompt,
        "studio_enhance": studio_enhance,
        "studio_guidance": studio_guidance,
        "studio_seed": studio_seed,
        "diagram_gallery": diagram_gallery,
        "studio_notes_output": studio_notes_output,
        "language_model": language_model_input,
        "embedding_model": embedding_model_input,
        "diffusion_model": diffusion_model_input,
        "top_k": top_k_slider,
        "diffusion_steps": diffusion_steps_slider,
    }


def _wire_events(
    src: dict[str, Any],
    chat: dict[str, Any],
    studio: dict[str, Any],
    settings: dict[str, Any],
    header_badge: gr.Markdown,
) -> None:
    """Connect Gradio callbacks across Sources, Chat, and Studio panels."""
    src["index_btn"].click(
        fn=handle_add_sources,
        inputs=[
            src["notes_files"],
            src["pasted_notes"],
            settings["embedding_model"],
            src["clear_before_index"],
        ],
        outputs=[
            src["kb_status"],
            src["selected_sources"],
            header_badge,
            src["notes_files"],
            src["pasted_notes"],
        ],
    )
    src["clear_db_btn"].click(
        fn=handle_clear_sources,
        inputs=None,
        outputs=[src["kb_status"], src["selected_sources"], header_badge],
    )
    src["selected_sources"].change(
        fn=get_notebook_badge_text,
        inputs=[src["selected_sources"]],
        outputs=[header_badge],
    )

    query_inputs = [
        chat["query_input"],
        chat["chatbot"],
        chat["diagram_mode"],
        settings["top_k"],
        settings["language_model"],
        settings["embedding_model"],
        settings["diffusion_model"],
        settings["diffusion_steps"],
        src["selected_sources"],
    ]
    query_outputs = [
        chat["chatbot"],
        studio["diagram_output"],
        studio["diagram_status"],
        chat["retrieved_output"],
        chat["query_input"],
    ]
    chat["ask_btn"].click(fn=handle_query, inputs=query_inputs, outputs=query_outputs).then(
        fn=_list_saved_diagrams,
        inputs=None,
        outputs=[studio["diagram_gallery"]],
    )
    chat["query_input"].submit(
        fn=handle_query,
        inputs=query_inputs,
        outputs=query_outputs,
    ).then(
        fn=_list_saved_diagrams,
        inputs=None,
        outputs=[studio["diagram_gallery"]],
    )
    chat["clear_chat_btn"].click(
        fn=lambda: ([], None, "_Conversation cleared._", "_No source citations retrieved yet._"),
        inputs=None,
        outputs=[
            chat["chatbot"],
            studio["diagram_output"],
            studio["diagram_status"],
            chat["retrieved_output"],
        ],
    )

    chat["chip_summary"].click(
        fn=lambda: "Summarize the key concepts from my lecture notes.",
        outputs=[chat["query_input"]],
    )
    chat["chip_arch"].click(
        fn=lambda: "Explain the system architecture described in my notes with an architectural diagram.",
        outputs=[chat["query_input"]],
    )
    chat["chip_flow"].click(
        fn=lambda: "Draw an architectural pipeline diagram showing how the components connect.",
        outputs=[chat["query_input"]],
    )

    studio["btn_diagram"].click(
        fn=handle_diagram_from_chat,
        inputs=[
            chat["chatbot"],
            studio["studio_prompt"],
            studio["studio_enhance"],
            settings["diffusion_model"],
            settings["diffusion_steps"],
            studio["studio_guidance"],
            studio["studio_seed"],
            settings["language_model"],
        ],
        outputs=[studio["diagram_output"], studio["diagram_status"]],
    ).then(
        fn=lambda: (_list_saved_diagrams(), gr.update(selected="diagram")),
        inputs=None,
        outputs=[studio["diagram_gallery"], studio["studio_tabs"]],
    )

    for btn_key, kind in (
        ("btn_study_guide", "study_guide"),
        ("btn_key_concepts", "key_concepts"),
        ("btn_briefing", "briefing"),
    ):
        studio[btn_key].click(
            fn=lambda sel, lm, em, tk, k=kind: (
                generate_studio_note(k, sel, lm, em, tk),
                gr.update(selected="notes"),
            ),
            inputs=[
                src["selected_sources"],
                settings["language_model"],
                settings["embedding_model"],
                settings["top_k"],
            ],
            outputs=[studio["studio_notes_output"], studio["studio_tabs"]],
        )


def create_app(initial_kb_status: str = "") -> gr.Blocks:
    """Build and wire the single-page light-theme NotebookLM Study Buddy app."""
    initial_choices = get_source_choices()
    status_text = initial_kb_status or "Vector DB: 0 chunks loaded."

    with gr.Blocks(
        title="Study Buddy — NotebookLM Workspace",
        fill_width=True,
        fill_height=True,
    ) as demo:
        with gr.Row(elem_id="nlm-header"):
            gr.Markdown(
                "# Study Buddy\n"
                "RAG Q&A & Architectural Diagram Workspace",
                elem_id="nlm-brand",
            )
            header_badge = gr.Markdown(
                value=get_notebook_badge_text(initial_choices),
                elem_id="nlm-status-badge",
            )
            with gr.Row(elem_id="nlm-mobile-nav"):
                gr.Button("☰ Sources", size="sm", elem_id="nlm-mob-sources-btn")
                gr.Button("Studio ☰", size="sm", elem_id="nlm-mob-studio-btn")

        with gr.Row(elem_id="nlm-workspace"):
            src_panel = _build_sources_panel(status_text)
            chat_panel = _build_chat_panel()
            studio_panel = _build_studio_panel()

        settings = {
            "language_model": studio_panel["language_model"],
            "embedding_model": studio_panel["embedding_model"],
            "diffusion_model": studio_panel["diffusion_model"],
            "top_k": studio_panel["top_k"],
            "diffusion_steps": studio_panel["diffusion_steps"],
        }
        _wire_events(src_panel, chat_panel, studio_panel, settings, header_badge)

    return demo


def main() -> None:
    """Entry point for the Study Buddy Gradio application."""
    initial_status = preload_default_notes()
    app = create_app(initial_kb_status=initial_status)
    light_theme = gr.themes.Default(
        spacing_size="sm",
        text_size="sm",
        radius_size="md",
    )
    app.launch(
        theme=light_theme,
        css=NOTEBOOKLM_CSS,
        js=FORCE_LIGHT_THEME_JS,
    )


if __name__ == "__main__":
    main()
