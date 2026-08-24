"""ModelBench - an interactive playground for small pretrained models.

This file is UI only. Everything that touches a model lives in models.py, so the
interface can be reshaped without going near inference code.

Run it with:  python app.py
"""

from __future__ import annotations

import logging
import os

import gradio as gr

import models
from models import ModelBenchError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger("modelbench.app")


# ---------------------------------------------------------------------------
# Handlers: adapt models.py to Gradio (progress reporting + error surfacing)
# ---------------------------------------------------------------------------
def _run(fn, progress, *args):
    """Call an inference function, turning failures into Gradio toasts.

    ModelBenchError carries a message written for a human, so it is passed
    through verbatim. Anything else is unexpected: log the traceback for the
    developer and show the user something short rather than crashing the tab.
    """
    progress(0.0, desc="Starting...")
    try:
        return fn(*args, progress=progress)
    except ModelBenchError as exc:
        raise gr.Error(str(exc)) from None
    except Exception as exc:
        logger.exception("Unhandled failure in %s", getattr(fn, "__name__", fn))
        raise gr.Error(
            "Something went wrong: {}: {}. The interface is still alive - adjust the "
            "input and try again.".format(type(exc).__name__, exc)
        ) from None


def on_sentiment(text, progress=gr.Progress()):
    return _run(models.analyze_sentiment, progress, text)


def on_summarize(text, max_length, min_length, temperature, progress=gr.Progress()):
    return _run(models.summarize, progress, text, max_length, min_length, temperature)


def on_zero_shot(text, labels, multi_label, progress=gr.Progress()):
    return _run(models.zero_shot_classify, progress, text, labels, multi_label)


# ---------------------------------------------------------------------------
# Example inputs - clickable, so a first-time visitor sees output immediately
# ---------------------------------------------------------------------------
SENTIMENT_EXAMPLES = [
    ["The battery lasts three full days and the screen is gorgeous. Easily the best "
     "phone I have owned."],
    ["Shipping took eleven days, the box arrived crushed, and support never replied "
     "to a single email."],
    ["It works. The setup was fiddly but once configured it has not crashed, which is "
     "more than I can say for the last one."],
]

ARTICLE = (
    "Researchers at the university's climate institute published a five-year study of "
    "coastal erosion this week, drawing on satellite imagery, tide gauge records and "
    "field surveys from more than four hundred sites. The team found that shorelines "
    "in the region are retreating an average of 1.4 metres each year, roughly double "
    "the rate recorded in the previous decade, with the steepest losses concentrated "
    "in areas where wetlands were drained for development in the 1980s. Intact marshes "
    "and dune systems, by contrast, held their position or advanced slightly, absorbing "
    "storm energy that would otherwise reach the shore. The authors argue that hard "
    "sea walls, while effective directly in front of the properties they protect, "
    "accelerate erosion on neighbouring beaches by reflecting wave energy sideways, a "
    "pattern they observed at thirty-one of the thirty-eight walled sites in the study. "
    "They recommend that councils prioritise wetland restoration over new concrete "
    "defences, noting that restored marsh delivered comparable protection at about a "
    "third of the lifetime cost. Local government officials responded cautiously, "
    "saying the findings would feed into a coastal management review due next spring."
)

TRANSCRIPT = (
    "Okay, so the deploy went out at 2am and by 6am we were seeing elevated error rates "
    "on the checkout service, mostly 502s. Priya rolled back the gateway config first, "
    "which cut the errors by about half, and then we found the real culprit: the new "
    "connection pool was capped at ten, way below what the traffic needs. We bumped it "
    "to eighty and errors went to zero within four minutes. Action items - Sam is "
    "writing a load test that would have caught this in staging, Priya is adding an "
    "alert on pool saturation, and we agreed no more config changes ship overnight "
    "without someone on call who actually knows the service. Total customer impact was "
    "roughly forty minutes of degraded checkout, and finance says about two hundred "
    "abandoned carts."
)

SUMMARY_EXAMPLES = [
    [ARTICLE, 90, 30, 0.0],
    [TRANSCRIPT, 60, 20, 0.0],
    [ARTICLE, 150, 60, 0.9],
]

ZERO_SHOT_EXAMPLES = [
    ["My card was charged twice for the same order and I need one of them refunded.",
     "billing, technical support, feature request, cancellation", False],
    ["The API returns a 500 whenever the payload includes a unicode emoji in the name field.",
     "bug report, documentation, billing, praise", False],
    ["Loved the conference, though the wifi was patchy and the coffee ran out by ten.",
     "venue, catering, content, networking, logistics", True],
]


CSS = """
.mb-note { font-size: 0.9rem; opacity: 0.85; }
footer { visibility: hidden; }
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="ModelBench", theme=gr.themes.Soft(), css=CSS) as demo:
        gr.Markdown(
            "# ModelBench\n"
            "An interactive playground for small pretrained transformers. Three tasks, "
            "real parameters, live confidence scores.\n\n"
            "Models load **on first use** and stay cached - the first click on a tab "
            "downloads weights and takes a moment, every click after that is fast."
        )

        # -------------------------------------------------------------- tab 1
        with gr.Tabs():
            with gr.Tab("Sentiment"):
                spec = models.MODELS["sentiment"]
                gr.Markdown(
                    "**{}** &middot; `{}` &middot; {}\n\n{}".format(
                        spec.label, spec.model_id, spec.approx_size, spec.description),
                    elem_classes="mb-note",
                )
                with gr.Row():
                    with gr.Column(scale=3):
                        s_text = gr.Textbox(
                            label="Text to analyse",
                            placeholder="Paste a review, a tweet, a support ticket...",
                            lines=8,
                            max_lines=20,
                        )
                        with gr.Row():
                            s_clear = gr.ClearButton(value="Clear")
                            s_run = gr.Button("Analyse sentiment", variant="primary")
                    with gr.Column(scale=2):
                        s_scores = gr.Label(
                            label="Class probabilities",
                            num_top_classes=2,
                        )
                        s_note = gr.Markdown(elem_classes="mb-note")

                gr.Examples(
                    examples=SENTIMENT_EXAMPLES,
                    inputs=[s_text],
                    label="Click an example",
                    # Not cached: caching would run every model at boot and defeat
                    # the lazy loading this app is built around.
                    cache_examples=False,
                )
                s_clear.add([s_text, s_scores, s_note])

            # ---------------------------------------------------------- tab 2
            with gr.Tab("Summarize"):
                spec = models.MODELS["summarization"]
                gr.Markdown(
                    "**{}** &middot; `{}` &middot; {}\n\n{}".format(
                        spec.label, spec.model_id, spec.approx_size, spec.description),
                    elem_classes="mb-note",
                )
                with gr.Row():
                    with gr.Column(scale=3):
                        z_text = gr.Textbox(
                            label="Text to summarize",
                            placeholder="Paste an article, a meeting transcript, a long email...",
                            lines=12,
                            max_lines=30,
                        )
                    with gr.Column(scale=2):
                        m_max = gr.Slider(
                            30, 300, value=110, step=10,
                            label="Max summary length (tokens)",
                            info="Hard ceiling on the generated summary.",
                        )
                        m_min = gr.Slider(
                            10, 150, value=30, step=5,
                            label="Min summary length (tokens)",
                            info="Forces the model to keep generating. Clamped below the max.",
                        )
                        m_temp = gr.Slider(
                            0.0, 1.5, value=0.0, step=0.05,
                            label="Temperature",
                            info="0 = deterministic beam search. Above 0 samples, so each "
                                 "run differs.",
                        )
                        with gr.Row():
                            m_clear = gr.ClearButton(value="Clear")
                            m_run = gr.Button("Summarize", variant="primary")

                m_out = gr.Textbox(label="Summary", lines=5, show_copy_button=True)
                m_note = gr.Markdown(elem_classes="mb-note")

                gr.Examples(
                    examples=SUMMARY_EXAMPLES,
                    inputs=[z_text, m_max, m_min, m_temp],
                    label="Click an example (the third one turns sampling on)",
                    cache_examples=False,
                )
                m_clear.add([z_text, m_out, m_note])

            # ---------------------------------------------------------- tab 3
            with gr.Tab("Zero-shot"):
                spec = models.MODELS["zero_shot"]
                gr.Markdown(
                    "**{}** &middot; `{}` &middot; {}\n\n{}".format(
                        spec.label, spec.model_id, spec.approx_size, spec.description),
                    elem_classes="mb-note",
                )
                with gr.Row():
                    with gr.Column(scale=3):
                        t_text = gr.Textbox(
                            label="Text to classify",
                            placeholder="Paste anything you want sorted into categories...",
                            lines=8,
                            max_lines=20,
                        )
                        t_labels = gr.Textbox(
                            label="Candidate labels (comma separated)",
                            placeholder="billing, technical support, feature request",
                            value="billing, technical support, feature request, cancellation",
                            info="Two to twelve labels. Invent whatever categories you like - "
                                 "the model was never trained on them.",
                        )
                        t_multi = gr.Checkbox(
                            label="Multi-label",
                            value=False,
                            info="On: each label scored independently and several can be high. "
                                 "Off: scores compete and sum to 1.",
                        )
                        with gr.Row():
                            t_clear = gr.ClearButton(value="Clear")
                            t_run = gr.Button("Classify", variant="primary")
                    with gr.Column(scale=2):
                        t_scores = gr.Label(label="Label scores", num_top_classes=12)
                        t_note = gr.Markdown(elem_classes="mb-note")

                gr.Examples(
                    examples=ZERO_SHOT_EXAMPLES,
                    inputs=[t_text, t_labels, t_multi],
                    label="Click an example",
                    cache_examples=False,
                )
                t_clear.add([t_text, t_scores, t_note])

        gr.Markdown(
            "Built with Gradio, Hugging Face transformers and PyTorch. Runs on CPU. "
            "Inputs are processed in memory and never stored.",
            elem_classes="mb-note",
        )

        # ------------------------------------------------------------- wiring
        # Both the button and pressing Enter in the main textbox trigger a run.
        s_run.click(on_sentiment, inputs=[s_text], outputs=[s_scores, s_note])
        s_text.submit(on_sentiment, inputs=[s_text], outputs=[s_scores, s_note])

        m_run.click(
            on_summarize,
            inputs=[z_text, m_max, m_min, m_temp],
            outputs=[m_out, m_note],
        )

        zs_inputs = [t_text, t_labels, t_multi]
        t_run.click(on_zero_shot, inputs=zs_inputs, outputs=[t_scores, t_note])
        t_labels.submit(on_zero_shot, inputs=zs_inputs, outputs=[t_scores, t_note])

    return demo


demo = build_demo()

if __name__ == "__main__":
    # queue() gives every call a progress bar and keeps concurrent visitors from
    # loading the same model twice on a small Space.
    demo.queue(max_size=24).launch(
        server_name=os.environ.get("MB_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("MB_PORT", "7860")),
        share=os.environ.get("MB_SHARE", "").lower() in {"1", "true", "yes"},
        show_error=True,
    )
