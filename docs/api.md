# HTTP API

The curl examples use Bash. Set ALPHA_KEY to the private tenant_alpha key from your local configuration. Use synthetic documents only. See the [setup guide](../README.md).


### GET `/health`

Returns service status.

**Response `200`:**
```json
{
  "status": "ok",
  "version": "1.0.0",
  "model": "command-r:35b"
}
```

```bash
curl http://localhost:8000/health
```

---

### POST `/ingest`

Ingests one or more documents into a tenant's isolated ChromaDB collection.

**Headers:**

| Header | Value |
|--------|-------|
| `X-API-Key` | Tenant API key |
| `Content-Type` | `application/json` |

**Request body:**
```json
{
  "tenant_id": "tenant_alpha",
  "documents": [
    {
      "doc_id": "TEST-001",
      "doc_type": "ticket",
      "title": "Test document",
      "content": "Full text of the document.",
      "metadata": {}
    }
  ]
}
```

| Field | Type | Description |
|-------|------|-------------|
| `tenant_id` | string | Must match the tenant bound to the API key |
| `doc_id` | string | Unique document identifier |
| `doc_type` | string | `ticket`, `kb_article`, or `log` |
| `title` | string | Document title |
| `content` | string | Full document text to embed |
| `metadata` | object | Arbitrary key-value pairs stored alongside the embedding |

**Response `200`:**
```json
{
  "ingested": 1,
  "tenant_id": "tenant_alpha"
}
```

**Error codes:**

| Code | Reason |
|------|--------|
| `401` | Missing or invalid API key |
| `403` | API key does not belong to the requested `tenant_id` |
| `422` | Validation error in request body |

```bash
curl -X POST http://localhost:8000/ingest \
  -H "X-API-Key: $ALPHA_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "tenant_alpha",
    "documents": [{
      "doc_id": "TEST-001",
      "doc_type": "ticket",
      "title": "Test",
      "content": "Test content",
      "metadata": {}
    }]
  }'
```

---

### POST `/ask`

Submits a natural-language question and returns an LLM-generated answer grounded in the tenant's documents, with source citations.

**Headers:**

| Header | Value |
|--------|-------|
| `X-API-Key` | Tenant API key |
| `Content-Type` | `application/json` |

**Request body:**
```json
{
  "question": "How do I fix VPN error 691?",
  "tenant_id": "tenant_alpha",
  "top_k": 5
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `question` | string | — | Natural-language question (max 1000 characters) |
| `tenant_id` | string | — | Must match the API key's tenant |
| `top_k` | integer | `5` | Number of documents to retrieve |

**Response `200`:**
```json
{
  "answer": "VPN error 691 indicates an authentication failure [src:ALPHA-KB-001].",
  "sources": [
    {
      "doc_id": "ALPHA-KB-001",
      "excerpt": "Error 691 means the username or password was rejected...",
      "score": 0.87
    }
  ],
  "confidence": "medium",
  "conflict_note": null
}
```

| Field | Description |
|-------|-------------|
| `answer` | LLM-generated answer grounded in retrieved sources |
| `sources` | List of retrieved documents with `doc_id`, `excerpt`, and similarity `score` |
| `confidence` | `high`, `medium`, `low`, or `abstain` (abstain when no relevant evidence found) |
| `conflict_note` | Non-null when retrieved sources contain contradictory evidence |

**Error codes:**

| Code | Reason |
|------|--------|
| `400` | Prompt injection detected in question |
| `401` | Missing or invalid API key |
| `403` | API key does not belong to the requested `tenant_id` |
| `422` | Validation error (e.g. question exceeds 1000 characters) |

```bash
curl -X POST http://localhost:8000/ask \
  -H "X-API-Key: $ALPHA_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How do I fix VPN error 691?",
    "tenant_id": "tenant_alpha",
    "top_k": 5
  }'
```
