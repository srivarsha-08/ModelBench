"""Model loading and inference for ModelBench.

This module deliberately contains no Gradio imports. It knows about models,
inputs and outputs only, so it can be unit-tested, scripted, or reused behind a
different UI. Every heavyweight import (torch / transformers) happens inside a
function so that ``import models`` stays cheap and app startup is instant.

Models are lazy-loaded on first use and cached in a process-wide dict guarded by
a lock, so two concurrent requests for the same model load it exactly once.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("modelbench.models")

# A progress callback lets the UI report loading state without this module
# knowing anything about Gradio. Signature: (fraction, message) -> None.
ProgressFn = Optional[Callable[[float, str], None]]


class ModelBenchError(Exception):
    """User-facing problem (bad input, model download failure).

    The UI layer turns this into a friendly message instead of a traceback.
    """


@dataclass(frozen=True)
class ModelSpec:
    key: str
    task: str
    model_id: str
    label: str
    description: str
    max_chars: int
    approx_size: str


MODELS: Dict[str, ModelSpec] = {
    "sentiment": ModelSpec(
        key="sentiment",
        task="text-classification",
        model_id="distilbert-base-uncased-finetuned-sst-2-english",
        label="Sentiment analysis",
        description="DistilBERT fine-tuned on SST-2. Binary POSITIVE / NEGATIVE with confidence.",
        max_chars=5_000,
        approx_size="~260 MB",
    ),
    "summarization": ModelSpec(
        key="summarization",
        task="summarization",
        model_id="sshleifer/distilbart-cnn-12-6",
        label="Summarization",
        description="DistilBART distilled from BART-large-CNN. Abstractive, news-style summaries.",
        max_chars=12_000,
        approx_size="~1.2 GB",
    ),
    "zero_shot": ModelSpec(
        key="zero_shot",
        task="zero-shot-classification",
        model_id="typeform/distilbert-base-uncased-mnli",
        label="Zero-shot classification",
        description="DistilBERT fine-tuned on MNLI. Sorts text into labels you invent at runtime.",
        max_chars=5_000,
        approx_size="~260 MB",
    ),
}

_CACHE: Dict[str, object] = {}
_LOCK = threading.Lock()


def _resolve_device() -> int:
    """Return the pipeline ``device`` argument: 0 for the first GPU, -1 for CPU."""
    import torch

    return 0 if torch.cuda.is_available() else -1


def is_loaded(key: str) -> bool:
    return key in _CACHE


def loaded_models() -> Tuple[str, ...]:
    return tuple(sorted(_CACHE))


def get_pipeline(key: str, progress: ProgressFn = None):
    """Return the cached pipeline for ``key``, loading it on first use.

    Double-checked locking: the fast path never takes the lock, and a slow
    first-time download blocks other callers for that one model only.
    """
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    try:
        spec = MODELS[key]
    except KeyError:
        raise ModelBenchError("Unknown task '{}'.".format(key)) from None

    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        if progress:
            progress(0.1, "Loading {} ({}) - the first run downloads it.".format(
                spec.model_id, spec.approx_size))
        logger.info("Loading %s for task %s", spec.model_id, spec.task)

        try:
            from transformers import pipeline as hf_pipeline

            pipe = hf_pipeline(spec.task, model=spec.model_id, device=_resolve_device())
        except Exception as exc:  # network down, disk full, bad model id...
            logger.exception("Failed to load %s", spec.model_id)
            raise ModelBenchError(
                "Could not load '{}'. Check your internet connection (the first run "
                "downloads {}) and your free disk space. Underlying error: {}: {}".format(
                    spec.model_id, spec.approx_size, type(exc).__name__, exc)
            ) from exc

        _CACHE[key] = pipe
        if progress:
            progress(0.6, "Model ready - running inference...")
        return pipe


def _clean_text(text: Optional[str], key: str, min_chars: int = 1) -> str:
    """Validate and normalise user text, raising ModelBenchError on bad input."""
    spec = MODELS[key]
    text = (text or "").strip()

    if not text:
        raise ModelBenchError("Please enter some text first - the input is empty.")
    if len(text) < min_chars:
        raise ModelBenchError(
            "That input is only {} characters. Give it at least {} so the model has "
            "something to work with.".format(len(text), min_chars)
        )
    if len(text) > spec.max_chars:
        raise ModelBenchError(
            "Input is {:,} characters, over the {:,} character limit for this tab. "
            "Trim it and try again.".format(len(text), spec.max_chars)
        )
    return text


def _scores_to_dict(rows) -> Dict[str, float]:
    """Turn a list of {'label', 'score'} dicts into the mapping gr.Label wants."""
    return {row["label"].capitalize(): float(row["score"]) for row in rows}


# ---------------------------------------------------------------------------
# Task 1 - sentiment analysis
# ---------------------------------------------------------------------------
def analyze_sentiment(text: str, progress: ProgressFn = None) -> Tuple[Dict[str, float], str]:
    """Classify ``text`` as POSITIVE / NEGATIVE with probabilities for both."""
    text = _clean_text(text, "sentiment")
    pipe = get_pipeline("sentiment", progress)

    try:
        # top_k=None returns every class, which is what the Label component plots.
        rows = pipe(text, top_k=None, truncation=True, max_length=512)
    except Exception as exc:
        logger.exception("Sentiment inference failed")
        raise ModelBenchError(
            "Inference failed: {}: {}".format(type(exc).__name__, exc)) from exc

    # Batched calls nest one level deeper than single ones.
    if rows and isinstance(rows[0], list):
        rows = rows[0]

    scores = _scores_to_dict(rows)
    top_label, top_score = max(scores.items(), key=lambda kv: kv[1])
    note = "**{}** at {:.1%} confidence &middot; {:,} words analysed".format(
        top_label, top_score, len(text.split()))
    if len(text) > 2_000:
        note += " &middot; input truncated to the model's 512-token window"
    return scores, note


# ---------------------------------------------------------------------------
# Task 2 - summarization
# ---------------------------------------------------------------------------
def summarize(
    text: str,
    max_length: int = 130,
    min_length: int = 30,
    temperature: float = 0.0,
    progress: ProgressFn = None,
) -> Tuple[str, str]:
    """Abstractively summarize ``text``.

    A ``temperature`` of 0 means deterministic beam search; anything above
    switches to nucleus sampling, so the same input gives a different summary
    on every run.
    """
    text = _clean_text(text, "summarization", min_chars=200)

    words = len(text.split())
    if words < 40:
        raise ModelBenchError(
            "Only {} words in the input. Summarization needs at least 40 words to "
            "produce something shorter than the original.".format(words)
        )

    max_length = int(max_length)
    min_length = int(min_length)
    if min_length >= max_length:
        # Repair rather than reject: the two sliders move independently.
        min_length = max(10, max_length - 20)

    pipe = get_pipeline("summarization", progress)

    kwargs = {"max_length": max_length, "min_length": min_length, "truncation": True}
    sampling = temperature is not None and float(temperature) > 0.05
    if sampling:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.95, num_beams=1)
    else:
        kwargs.update(do_sample=False, num_beams=4)

    try:
        result = pipe(text, **kwargs)
    except Exception as exc:
        logger.exception("Summarization inference failed")
        raise ModelBenchError(
            "Inference failed: {}: {}".format(type(exc).__name__, exc)) from exc

    summary = re.sub(r"\s+", " ", result[0]["summary_text"]).strip()
    out_words = len(summary.split())
    mode = "sampling (T={:.2f})".format(float(temperature)) if sampling else "beam search (4 beams)"
    note = "{:,} words in &rarr; {:,} words out ({:.0%} of the original) &middot; {}".format(
        words, out_words, out_words / words, mode)
    if words > 700:
        note += " &middot; input truncated to the model's 1024-token window"
    return summary, note


# ---------------------------------------------------------------------------
# Task 3 - zero-shot classification
# ---------------------------------------------------------------------------
def parse_labels(raw: Optional[str], limit: int = 12) -> List[str]:
    """Split a comma-separated label string into a clean, de-duplicated list."""
    if not (raw or "").strip():
        raise ModelBenchError(
            "Add at least two candidate labels, comma separated - for example: "
            "billing, technical support, feature request"
        )

    seen, labels = set(), []
    for part in raw.split(","):
        label = " ".join(part.split())
        if label and label.lower() not in seen:
            seen.add(label.lower())
            labels.append(label)

    if len(labels) < 2:
        raise ModelBenchError(
            "Zero-shot classification needs at least two distinct labels to choose between."
        )
    if len(labels) > limit:
        raise ModelBenchError(
            "{} labels given; keep it to {} or fewer - each label costs a separate "
            "forward pass.".format(len(labels), limit)
        )
    return labels


def zero_shot_classify(
    text: str,
    labels_raw: str,
    multi_label: bool = False,
    progress: ProgressFn = None,
) -> Tuple[Dict[str, float], str]:
    """Score ``text`` against labels supplied at runtime, with no training."""
    text = _clean_text(text, "zero_shot")
    labels = parse_labels(labels_raw)
    pipe = get_pipeline("zero_shot", progress)

    try:
        result = pipe(text, candidate_labels=labels, multi_label=bool(multi_label))
    except Exception as exc:
        logger.exception("Zero-shot inference failed")
        raise ModelBenchError(
            "Inference failed: {}: {}".format(type(exc).__name__, exc)) from exc

    scores = {label: float(score) for label, score in zip(result["labels"], result["scores"])}
    top_label, top_score = max(scores.items(), key=lambda kv: kv[1])
    mode = "multi-label (independent sigmoids)" if multi_label else "single-label (softmax across labels)"
    return scores, "Top match **{}** at {:.1%} &middot; {} labels &middot; {}".format(
        top_label, top_score, len(labels), mode)
