# Lyapunov

A simulation-based safety harness for AI agents that operate servers. **Work in progress:** the
simulator, the 60 benchmark tasks, the oracle, and the gate with its MCP proxy exist. The policy has
been tuned on the dev split only, and there are no benchmark results yet.

Everything here is simulated. The code refuses any target that is not localhost or one of its own
Docker Compose services.

```
uv sync
uv run pytest -n 4
uv run python -m scripts.fetch_captures   # optional: Dell's captures, 78 MB, kept in .cache/
uv run python -m scripts.setup_dell_mcp   # optional: Dell's MCP server, for the compatibility test
```

Dell's captures are GPL-2.0 and are never committed, nor is anything derived from them. Without them
the tests use hand-written hardware, and the capture tests are skipped.
