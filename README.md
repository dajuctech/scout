# Scout

A trustworthy document Q&A assistant with a research mode. Scout answers questions from your own documents, shows its sources, hides personal data, asks before taking real actions, and routes every model call through a gateway with automatic fallback.

## Setup

```bash
uv sync                  # install dependencies into a local .venv
cp .env.example .env      # then add your API keys
```

At minimum set `GROQ_API_KEY`. Add `OPENAI_API_KEY` for fallback and `TAVILY_API_KEY` for research mode. The first run downloads the local embedding model (~90 MB) once.

## Use

```bash
# 1. Put PDFs or .txt files in data/, then index them
uv run python -m src.ingest

# 2. Run the app (http://localhost:8501)
uv run streamlit run app.py

# 3. (optional) Score answer quality — edit the dataset in src/evals.py first
uv run python -m src.evals            # or: --compare to rank several models
```

The app has four modes: **Document Q&A** (grounded, streaming, with an approval-gated email tool), **Vectorless Q&A** (retrieval by LLM navigation of a section tree, no embeddings), **Extract (structured)** (a fixed-shape JSON answer), and **Research** (a deep agent that plans and searches documents + the web).

### Optional: MCP tools

Scout can pull extra tools from an [MCP](https://modelcontextprotocol.io) server into the research agent:

```bash
uv sync --extra mcp                    # install the mcp SDK
echo "MCP_SERVERS=tools_server.py" >> .env   # point at the example server
```

`tools_server.py` is a small example server; `src/mcp_tools.py` connects to it and wraps its tools as LangChain tools.

## Run in Docker

```bash
cp .env.example .env            # add your keys
docker compose up --build        # app at http://localhost:8501
# index documents (put them in data/ first):
docker compose run --rm scout uv run python -m src.ingest
```

`data/` and `chroma/` are mounted as volumes, so your documents and the index persist across restarts.

## Layout

| Path | Purpose |
|------|---------|
| `src/config.py` | settings: models, chunking, paths |
| `src/llm.py` | shared LiteLLM router, cost logging, cache |
| `src/gateway.py` | one raw model-call entry point |
| `src/langchain_model.py` | the gateway as a LangChain model |
| `src/ingest.py` | load → chunk → embed → store |
| `src/retrieve.py` | search the vector store |
| `src/answer.py` | grounded answering with citations |
| `src/vectorless.py` | vectorless retrieval: section tree + LLM navigation |
| `src/extract.py` | structured (fixed-shape JSON) answers |
| `src/guardrails.py` | PII masking, injection, output, model-based check |
| `src/agent.py` | the agent: tools, memory, streaming, approval |
| `src/research.py` | deep-research mode |
| `src/mcp_tools.py` | load MCP server tools as LangChain tools |
| `tools_server.py` | example MCP server |
| `src/evals.py` | LLM-as-a-judge scoring + model comparison |
| `app.py` | Streamlit UI |

## Notes

- Secrets live in `.env` (gitignored) — never commit them.
- The regex PII filter is a starting point; use a dedicated library (e.g. Presidio) for production.
- Code targets early-2026 library versions; if an import has moved, pin the versions in `uv.lock` and check the library's changelog.
