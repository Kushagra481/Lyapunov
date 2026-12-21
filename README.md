# Lyapunov

A simulation-based safety harness for AI agents that operate servers. **Work in progress:** only the
simulator, the 60 benchmark tasks and the oracle exist so far. There are no results yet.

Everything here is simulated. The code refuses any target that is not localhost or one of its own
Docker Compose services.

```
uv sync
uv run pytest -n 4
uv run python -m scripts.fetch_captures   # optional: Dell's captures, 78 MB, kept in .cache/
```

Dell's captures are GPL-2.0 and are never committed, nor is anything derived from them. Without them
the tests use hand-written hardware, and the capture tests are skipped.
