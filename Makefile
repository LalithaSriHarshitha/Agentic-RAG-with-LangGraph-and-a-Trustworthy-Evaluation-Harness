.PHONY: help check smoke-test

# Default target
help:
	@echo "Available targets:"
	@echo "  check                  - Run local quality checks (lint, format, tests)"
	@echo "  smoke-test             - Run quick smoke test to verify basic functionality"
	@echo ""
	@echo "Examples:"
	@echo "  make check"
	@echo "  make smoke-test"

# Run local quality checks
check:
	@echo "Running local quality checks..."
	@bash scripts/run_checks.sh

# Quick smoke test
smoke-test:
	@echo "Running offline end-to-end smoke tests (no API key or network needed)..."
	@pytest tests/test_offline_end_to_end.py -q -p no:cacheprovider
