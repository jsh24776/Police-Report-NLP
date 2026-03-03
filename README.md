# Police Report NLP Intelligence (Groq Primary)

## Quickstart (Streamlit)

1. Install dependencies:
   - `pip install -r requirements.txt`
2. Set your Groq key (required for hosted inference):
   - Windows PowerShell: `$env:GROQ_API_KEY = "YOUR_KEY"`
   - macOS/Linux: `export GROQ_API_KEY="YOUR_KEY"`
3. Run:
   - `streamlit run app.py`

In the sidebar, select **Groq (hosted)** or **Ollama (local)**.

## Provider & Model Switching

- Default provider: `groq` when `GROQ_API_KEY` is set; otherwise `ollama`.
- Default Groq model: `llama-3.1-8b-instant` (override with `GROQ_MODEL`).

Environment variables:

- `GROQ_API_KEY` (required for Groq)
- `GROQ_MODEL` (default: `llama-3.1-8b-instant`)
- `GROQ_BASE_URL` (default: `https://api.groq.com/openai/v1`)
- `OLLAMA_MODEL` (default: `mistral:7b-instruct-q4_0`)
- `OLLAMA_BASE_URL` (default: `http://localhost:11434`)

## CLI Pipeline

Run on a single report or directory of `.txt` files:

- `python pipeline.py --input police_report_test_case.txt --output out.jsonl --provider groq --model llama-3.1-8b-instant`

## Streamlit Secrets (Optional)

Instead of environment variables, you can also create `.streamlit/secrets.toml`:

- `GROQ_API_KEY="gsk_..."`

Optional local embeddings for chunk retrieval (Ollama only):

- `python pipeline.py --input police_report_test_case.txt --output out.jsonl --provider groq --embedding-model nomic-embed-text --embedding-base-url http://localhost:11434`
