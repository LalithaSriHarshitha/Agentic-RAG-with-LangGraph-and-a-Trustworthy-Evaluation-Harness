#!/bin/bash
# Local quality checks script
# Runs linting, formatting checks, and unit tests locally before committing

set -e

echo "Running local quality checks..."
echo ""

# Check if we're in the project root
if [ ! -f "pyproject.toml" ]; then
    echo "Error: Must run from project root directory"
    exit 1
fi

# Run ruff linting
echo "1. Running ruff linting..."
ruff check src tests
if [ $? -eq 0 ]; then
    echo "   ✓ Ruff linting passed"
else
    echo "   ✗ Ruff linting failed"
    exit 1
fi


# Run isort import check
echo ""
echo "3. Checking import sorting with isort..."
isort --check-only src tests
if [ $? -eq 0 ]; then
    echo "   ✓ Import sorting check passed"
else
    echo "   ✗ Import sorting check failed (run 'isort src tests' to fix)"
    exit 1
fi

# Run unit tests (fast ones only)
echo ""
echo "4. Running unit tests (excluding slow tests)..."
pytest -m "unit and not slow" -v --tb=short --maxfail=5
if [ $? -eq 0 ]; then
    echo "   ✓ Unit tests passed"
else
    echo "   ✗ Unit tests failed"
    exit 1
fi

echo ""
echo "All checks passed! ✓"
exit 0
