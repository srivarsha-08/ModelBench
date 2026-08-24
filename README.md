---
title: ModelBench
emoji: 🧪
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
---

# ModelBench

An interactive playground for small pretrained transformers. Three tasks, real
parameters wired to real generation settings, and confidence scores you can see.
Everything runs on CPU.

![ModelBench screenshot](docs/screenshot.png)

<!-- Replace the image above: run the app, screenshot the browser window, and
     save it as docs/screenshot.png. A shot of the Zero-shot tab with the score
     bars filled in makes the best thumbnail. -->

## Tasks

| Tab | Model | Size | Controls |
|---|---|---|---|
| **Sentiment** | `distilbert-base-uncased-finetuned-sst-2-english` | ~260 MB | — |
| **Summarize** | `sshleifer/distilbart-cnn-12-6` | ~1.2 GB | max length, min length, temperature |
| **Zero-shot** | `typeform/distilbert-base-uncased-mnli` | ~260 MB | candidate labels (comma separated), multi-label toggle |

- **Sentiment** returns probabilities for both classes in a Gradio `Label`, not
  just the winner.
- **Summarize** exposes the length bounds the model actually receives. Temperature
  at 0 runs deterministic 4-beam search; above 0 it switches to nucleus sampling,
  so repeated runs on the same article differ.
- **Zero-shot** classifies into categories you invent at request time — the model
  has never seen them. Multi-label swaps the softmax across labels for
  independent per-label sigmoids, so several labels can score high at once.

## Run it

```bash
pip install -r requirements.txt && python app.py
```

Then open <http://127.0.0.1:7860>.

Environment overrides: `MB_HOST`, `MB_PORT`, `MB_SHARE=1` (public gradio.live link).

**Python 3.10–3.12 is the safe range** — PyTorch wheels for very new Python
releases can lag by a few months. If `pip install torch` fails on your
interpreter, that is why; use a 3.11 or 3.12 virtualenv.

## How it behaves

- **Lazy loading.** No model is touched at startup, so the UI is up in about a
  second. The first click in a tab downloads and loads that tab's model (a
  progress bar reports it); every later click hits the in-process cache. Open
  only the tabs you care about and you only pay for those weights.
- **Thread-safe cache.** Loading is guarded by a lock with double-checked
  locking, so two simultaneous visitors can't load the same model twice.
- **Examples are not pre-cached.** `cache_examples=False` is deliberate — caching
  would run all three models at boot and undo the lazy loading.
- **Errors don't kill the tab.** Empty input, oversized input, too few or too
  many labels, and model download failures all surface as a Gradio error toast
  with a message explaining the fix. Unexpected exceptions are logged with a full
  traceback server-side and shown to the user as a one-liner.

Cached weights live in the standard Hugging Face cache
(`~/.cache/huggingface/hub`, or `%USERPROFILE%\.cache\huggingface\hub`), so the
download happens once per machine, not once per run.

## Layout

```
app.py            Gradio UI: tabs, controls, examples, error surfacing
models.py         Model registry, lazy cache, validation, inference (no Gradio import)
requirements.txt
README.md
```

The split is the point: `models.py` imports torch and transformers only inside
functions and knows nothing about Gradio, so it can be driven from a script or a
test as easily as from the UI.

```python
import models
scores, note = models.analyze_sentiment("The battery lasts three days.")
```

## Deploy free to Hugging Face Spaces

The app runs as-is on a free CPU Space (2 vCPU / 16 GB). The YAML block at the
top of this README is the Space config — Spaces reads it and ignores it when
rendering.

1. Create a Space at <https://huggingface.co/new-space> — SDK **Gradio**,
   hardware **CPU basic (free)**.
2. Push the four files:

   ```bash
   git init && git add app.py models.py requirements.txt README.md
   git commit -m "ModelBench"
   git remote add origin https://huggingface.co/spaces/<your-username>/modelbench
   git push origin main
   ```

3. The Space builds and starts on its own. First use of each tab downloads that
   model into the Space's cache; subsequent visitors hit the warm cache.

Free Spaces sleep after inactivity and reload on the next visit, so the first
request after a nap is slow — worth mentioning if you demo it live.

Once it's up, the Space URL is the link to put on your resume.
