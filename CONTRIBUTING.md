# Contributing

## Setup

```bash
pip install -e ".[dev,evaluation]"
python -m spacy download en_core_web_sm   # only needed for knowledge-graph features
pre-commit install
```

## Workflow

1. Create a branch and make your change.
2. Add tests under `tests/` mirroring `src/rag_agent/`. Mark them `unit`, `integration`, `slow`
   or `evaluation`; mock all external APIs in unit tests (< 1s each).
3. Run `make check` (ruff, black, isort, `pytest -m "unit and not slow"`).
4. Keep new features toggleable and backward compatible.

See [AGENTS.md](AGENTS.md) for the full code-quality and testing guidelines.
