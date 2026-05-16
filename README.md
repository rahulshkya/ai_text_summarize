# AI Text Summarizer

Small FastAPI project that serves a fine-tuned T5 model for dialogue summarization.

## Project structure

- `text_summarizer_app/` — FastAPI app, templates and a `saved_summary_model/` used by the app.
- `saved_summary_model/` — exported model used when running from repository root.
- `result/` — training checkpoints (not required to run the app).
- `*.csv` — datasets used for training (Samsum dataset files).

## Requirements

- Python 3.8+
- Packages: `fastapi`, `uvicorn`, `transformers`, `torch`, `sentencepiece`, `jinja2`

Install with pip:

```bash
pip install fastapi uvicorn transformers torch sentencepiece jinja2
```

Or create a `requirements.txt` with the packages above and run:

```bash
pip install -r requirements.txt
```

## Running the app

From the repository root run:

```bash
uvicorn text_summarizer_app.app:app --reload --host 127.0.0.1 --port 8000
```

The app will load the model from `text_summarizer_app/saved_summary_model` (relative path). If you want to use a different checkpoint, replace that folder or update the path in `text_summarizer_app/app.py`.

Visit the web UI at: http://127.0.0.1:8000/

## API

- GET `/` — Returns the HTML interface (index page).
- POST `/summarize/` — Accepts JSON with the shape `{ "dialogue": "...text..." }` and returns `{ "summary": "..." }`.

Example curl request:

```bash
curl -X POST "http://127.0.0.1:8000/summarize/" \
  -H "Content-Type: application/json" \
  -d '{"dialogue":"Hello — please summarize this conversation."}'
```

Example response:

```json
{ "summary": "A short summary of the conversation." }
```

## Notes

- The app auto-selects device (MPS/CUDA/CPU). Ensure `torch` is installed with the correct CUDA support for GPU usage.
- If the model is large, expect slower cold-start while loading weights.
- To run in production, consider using a process manager (systemd / Docker) and disabling `--reload`.

## Next steps (suggestions)

- Add a `requirements.txt` for reproducible installs.
- Add instructions or a script to export and replace the `saved_summary_model` from training checkpoints.
