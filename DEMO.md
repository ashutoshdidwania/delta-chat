# Demo walkthrough (2–4 minutes)

## Offline scorecard (no API key)

```bash
source .venv/bin/activate
make eval
```

You should see delta P/R/F1 and chat metrics, plus any candid failures.

## Live API: one delta + one grounded chat

```bash
pip install -e ".[dev,llm]"
cp .env.example .env   # set OPENAI_API_KEY
# optional: API_KEY=dev-secret
make run
```

Open [http://localhost:8000/docs](http://localhost:8000/docs).

1. **Upload** two related PDFs via `POST /upload` (or curl below).
2. **Compare** with `POST /compare` using the two PIDs.
3. **Report** with `GET /report/{report_id}?format=markdown` — raw Markdown in the browser (or `?format=json` for machine JSON; omit `format` for the API envelope).
4. **Chat** with `POST /chat`: ask `What changed?` — expect `[n]` citations.
5. Ask something unsupported (`What color is the pump?`) — expect exact refusal:
   `I could not find supporting evidence.`
6. Copy `X-Request-ID` from response headers → open `traces/<id>.json`.

### Curl sketch

```bash
A=$(curl -s -F file=@data/samples/README.md -F revision_label=A http://localhost:8000/upload)
# Prefer real PDFs — see data/samples/PROVENANCE.md
```

Use any two revision PDFs you have locally (e.g. compressor P&ID exports). Document provenance in `data/samples/PROVENANCE.md`.

## What to say in the recording

1. Show architecture seam (canonical doc, no LLM in delta).
2. Show one structured delta (typed, located, confidence).
3. Show one grounded answer + one refusal.
4. Flash the eval scorecard and a request trace file.
