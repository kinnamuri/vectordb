# VectorVault — Document Parser & ChromaDB Workbench

A local-first web application that parses user documents (`.txt`, `.md`, `.pdf`, `.docx`, or pasted text), splits them into configurable chunks with a live editable preview, embeds them locally using FastEmbed, and stores them in a persistent ChromaDB vector database.

## Stack

- **Backend**: Python, FastAPI, `uv`, ChromaDB (`PersistentClient`), FastEmbed (`BAAI/bge-small-en-v1.5`), `pypdf`, `python-docx`
- **Frontend**: React, TypeScript, Vite

## Quickstart

### 1. Start the Backend API

```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

> Note: On the first ingestion or search, FastEmbed downloads the local `BAAI/bge-small-en-v1.5` ONNX model (~130 MB) and caches it for offline use.

### 2. Start the Frontend UI

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Vite proxies `/api` requests directly to `http://127.0.0.1:8000`.

## Running Tests

```bash
# Backend unit & integration tests + lint
cd backend
uv run pytest -v
uv run ruff check .

# Frontend typecheck & production build
cd frontend
npm run build
```

## Security Pre-Commit Hooks

Pre-commit hooks (`.pre-commit-config.yaml`) scan staged files for leaked API keys, private keys, large binaries, and `.env` / database files using `gitleaks`, `detect-secrets`, `pre-commit-hooks`, and `scripts/check_sensitive_files.py`.

```bash
# Install the git hook after syncing backend dev dependencies
cd backend && uv sync
cd .. && backend/.venv/bin/pre-commit install

# Run all security checks manually
backend/.venv/bin/pre-commit run --all-files
```
