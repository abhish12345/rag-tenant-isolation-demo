# RAG Tenant Isolation Demo

Ask questions about synthetic IT support tickets from two organizations using a local language model. The FastAPI service checks the caller’s tenant key before retrieving documents from a tenant-specific ChromaDB collection. Try requesting the other tenant’s data to see the access check in action.

[API examples](docs/api.md) · [Fine-tuning experiment](finetune/README_finetune.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE)

## Run locally

Use Python 3.11 or newer and a running [Ollama](https://ollama.com/) server. Run commands from the repository root. The first run downloads the embedding model and requires internet access. The default generation model is large. To use a smaller model, set OLLAMA_MODEL in your local .env and pull that model instead.

```bash
git clone https://github.com/abhish12345/rag-tenant-isolation-demo.git
cd rag-tenant-isolation-demo
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/init_env.py
ollama pull command-r:35b
python scripts/ingest.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead of the source command. Keep the default persistent store when using the standalone ingestion script. An in-memory store disappears when the script exits.

**Upgrading an existing checkout** — Previously published demo keys no longer work. Run `python scripts/init_env.py` to append fresh keys if your .env has no TENANT_API_KEYS entry. If it already contains an empty mapping, remove just that line first. Restart the service and update clients. Keep .env private.

## Try the isolation check

Open [interactive API docs](http://127.0.0.1:8000/docs). GET /health shows the configured model and service version. It does not check Ollama connectivity.

1. Open POST /ask and choose **Try it out**. Copy the value for tenant_alpha from TENANT_API_KEYS in .env into the X-API-Key header.
2. Submit this JSON.

```json
{
  "tenant_id": "tenant_alpha",
  "question": "How do I fix a VPN failure after a password reset?",
  "top_k": 3
}
```

3. Inspect the answer and sources. Change only tenant_id to tenant_beta and submit again. Expect HTTP 403 before retrieval. Missing or unknown keys return 401.
4. Use POST /ingest to add synthetic tickets, logs or knowledge-base articles. See [request and response examples](docs/api.md).

## How it works

- **Ingest** — The service checks that the key matches the request tenant, embeds the document text with all-MiniLM-L6-v2, and upserts records by document ID.
- **Retrieve** — The authenticated tenant determines the collection and metadata filter. ChromaDB ranks matches using cosine distance.
- **Answer** — Ollama receives the question and retrieved excerpts. The service checks citation IDs against retrieved records. With no citations it falls back to the top result at low confidence. An empty collection yields an abstention.

Confidence is a citation heuristic. It does not measure correctness. Prompt filtering and source tags can miss malicious instructions. Collections share a process and storage directory. Keys grant both read and write access to a tenant. Keep this demo on localhost with synthetic data. It lacks individual accounts, rate limiting and audit logs.

## Development

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

Tests use in-memory ChromaDB and mock generation. The first test run needs the embedding model. No Ollama process or GPU is required for the test suite.

The [optional Phi-2 QLoRA experiment](finetune/README_finetune.md) has a separate training path. Its outputs are not loaded by the API. No training scores are claimed.

## License and credits

Original code and synthetic examples are available under the [MIT License](LICENSE). Downloaded weights, model runtimes and third-party libraries have their own terms. Check each model card before use or redistribution. No weights are bundled.

AI coding tools including Kiro, Claude and Codex assisted with implementation, tests and documentation.
