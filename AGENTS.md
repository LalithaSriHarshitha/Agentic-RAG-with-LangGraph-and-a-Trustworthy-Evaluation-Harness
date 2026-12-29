# AGENTS.md - Project Guidelines for AI Agents

This document provides critical context, constraints, and guidelines for AI agents working on this project. It ensures consistency, quality, and proper consideration of important concerns.

## Project Overview

This is an **agentic RAG (Retrieval-Augmented Generation) system** built with LangGraph that implements an intelligent workflow for question-answering. The system features:

- **Intelligent retrieval decision**: Decides when to retrieve vs. respond directly
- **Document relevance grading**: Evaluates retrieved document relevance
- **Query rewriting**: Improves queries when retrieval yields irrelevant results
- **Answer generation**: Produces answers from relevant context

The project includes a comprehensive evaluation framework supporting the MIRAGE dataset, RAGAS metrics, and advanced retrieval features (HyDE, hybrid retrieval, reranking, knowledge graph). The system supports both in-memory and persistent (LanceDB) vector stores for production use and evaluations.

## Testing Strategy

### Test Categories and Markers

All tests MUST be properly marked using pytest markers:

- `@pytest.mark.unit` - Fast unit tests (< 1s each, no external dependencies)
- `@pytest.mark.integration` - Integration tests (may use external services)
- `@pytest.mark.slow` - Slow tests (> 5s, excluded from pre-commit)
- `@pytest.mark.evaluation` - Evaluation framework tests

### Pre-commit Test Requirements

**CRITICAL**: Pre-commit hooks run only `pytest -m "unit and not slow"` tests. This means:

1. **All new unit tests MUST be marked with `@pytest.mark.unit`**
2. **Slow tests MUST be marked with `@pytest.mark.slow`**
3. **Integration tests MUST be marked with `@pytest.mark.integration`**
4. **Unit tests must complete in < 1s each** - use mocks, avoid real API calls
5. **Pre-commit will fail if unit tests fail** - ensure tests are fast and reliable

### Test Coverage Requirements

- **Minimum 80% code coverage** for core modules
- **100% coverage for critical paths** (agent initialization, graph execution)
- **Mock external dependencies** (OpenAI API, vector stores) in unit tests
- **Use fixtures** from `tests/conftest.py` for common test setup

### Test File Naming

- Test files: `test_*.py`
- Test classes: `Test*`
- Test functions: `test_*`
- Location: `tests/` directory mirroring `src/rag_agent/` structure

### Example Test Structure

```python
import pytest
from unittest.mock import MagicMock, patch

@pytest.mark.unit
class TestRAGAgent:
    """Unit tests for RAGAgent class."""

    @patch("rag_agent.agent.build_rag_graph")
    @patch("rag_agent.agent.create_retriever_tool")
    def test_init_creates_graph(self, mock_create_tool, mock_build_graph):
        """Test that initialization creates the graph."""
        # Use mocks, no real API calls
        pass
```

## Pre-commit Hooks

### Current Configuration

The project uses pre-commit hooks configured in `.pre-commit-config.yaml`:

1. **Code Quality Checks**:
   - `trailing-whitespace` - Remove trailing whitespace
   - `end-of-file-fixer` - Ensure files end with newline
   - `check-yaml`, `check-json`, `check-toml` - Validate config files
   - `check-merge-conflict` - Detect merge conflict markers
   - `debug-statements` - Catch debug statements

2. **Code Formatting**:
   - `black` - Code formatter (line length: 100)
   - `isort` - Import sorter (profile: black)
   - `ruff` - Fast linter with auto-fix

3. **Fast Unit Tests**:
   - Runs `pytest -m "unit and not slow"` before commit
   - Maximum 5 failures before stopping
   - Must pass for commit to succeed

### When Adding New Code

- **Run `pre-commit run --all-files`** before committing
- **Ensure all unit tests pass** - they run automatically on commit
- **Format code with black/isort** - hooks will auto-fix but better to do manually
- **Fix linting issues** - ruff will auto-fix many issues

## Evaluation Framework Architecture

### Directory Structure

```
src/rag_agent/evaluation/
├── datasets/          # Dataset loaders (MIRAGE)
├── metrics/           # RAGAS and custom metrics
├── tracking/          # Experiment tracking and results storage
└── pipelines/         # Evaluation orchestrators
```

### Critical Design Principles

1. **Dataset Loaders**:
   - Must implement base interface from `base_loader.py`
   - Support caching and persistence
   - Handle large datasets efficiently (MIRAGE: 7,560 instances, 37,800 retrieval pool)

2. **Metrics**:
   - RAGAS metrics for standard RAG evaluation
   - Workflow-specific metrics for agentic behavior
   - Multi-hop metrics for complex reasoning
   - All metrics must be batchable for efficiency

3. **Experiment Tracking**:
   - Track all hyperparameters and configurations
   - Support experiment comparison
   - Persist results for reproducibility
   - Generate unique experiment IDs

4. **Advanced Features**:
   - Features must be toggleable (HyDE, hybrid retrieval, reranking, KG)
   - Use adapter pattern for components
   - Maintain backward compatibility with existing agent

5. **Vector Store Support**:
   - Default: In-memory vector store (zero dependencies, backward compatible)
   - Reconstruction logic: `reuse_existing=True` reuses existing stores without re-indexing
   - Evaluation patterns: Separate stores per experiment (isolation) or shared stores (efficiency)

## Code Quality Standards

### Code Style

- **Line length**: 100 characters (black/isort/ruff configured)
- **Type hints**: Use type hints for all function signatures
- **Docstrings**: Google-style docstrings for all public functions/classes
- **Imports**: Use `isort` with black profile

### Dependencies

- **Core dependencies**: In `pyproject.toml` `[project]` section
- **Dev dependencies**: In `[project.optional-dependencies]` `dev` section
- **Evaluation dependencies**: In `[project.optional-dependencies]` `evaluation` section
- **Pin versions** for reproducibility (use `>=` for minimum versions)

### Error Handling

- **Use specific exceptions** - don't catch bare `Exception`
- **Log errors appropriately** - use Python logging module
- **Provide helpful error messages** - include context
- **Handle API failures gracefully** - retry logic where appropriate
- **DO NOT wrap imports in try/except** - If a dependency is missing, let the ImportError propagate. This makes missing dependencies obvious and prevents masking other errors. Dependencies should be declared in `pyproject.toml` and installed properly.

## Advanced Retrieval Features

The system includes several advanced retrieval features:

1. **HyDE (Hypothetical Document Embeddings)**:
   - Query expansion before retrieval
   - Configurable temperature and max tokens
   - Caching support for performance

2. **Hybrid Retrieval**:
   - BM25 + Dense Vector + Knowledge Graph
   - Reciprocal Rank Fusion (RRF) for merging
   - Configurable weights for each retrieval method

3. **Cross-Encoder Reranking**:
   - Post-retrieval reranking for precision
   - Fallback to TF-IDF if cross-encoder fails
   - Configurable top-k for reranking

4. **Knowledge Graph**:
   - Entity extraction and relation extraction
   - Graph-based retrieval
   - NetworkX for graph representation

### Design Principles

- **Feature flags** - all advanced features are optional and toggleable
- **Backward compatible** - existing code must work without advanced features
- **Configuration-driven** - use parameters in `create_rag_agent()` to enable features

## Critical Concerns

### API Costs

- **OpenAI API calls are expensive** - minimize in tests (use mocks)
- **Evaluation runs can be costly** - batch operations, use cheaper models where possible
- **Cache results** - avoid redundant API calls

### Performance

- **Unit tests must be fast** - < 1s each, use mocks
- **Evaluation pipeline** - support parallel evaluation with rate limiting
- **Dataset loading** - cache datasets to avoid re-downloading
- **Vector store operations** - use in-memory for tests, persistent (LanceDB) for evaluation
  - In-memory: Default, zero dependencies, instant setup
  - LanceDB: Optional persistent store, supports `reuse_existing` for faster evaluations

### Data Privacy

- **No sensitive data in tests** - use synthetic or public datasets
- **Evaluation datasets** - MIRAGE is a public research dataset
- **API keys** - never commit API keys, use environment variables

### Reproducibility

- **Experiment tracking** - store all hyperparameters and configurations
- **Random seeds** - set seeds for reproducibility in tests and evaluation
- **Version pinning** - pin dependency versions for reproducibility
- **Result persistence** - save all evaluation results with metadata

## File Modification Guidelines

### When Modifying Existing Files

1. **Maintain backward compatibility** - existing code should continue to work
2. **Add type hints** - if modifying function signatures
3. **Update docstrings** - if changing behavior
4. **Add tests** - for new functionality
5. **Update `__init__.py`** - if adding new public exports

### When Creating New Files

1. **Follow directory structure** - mirror `src/rag_agent/` in `tests/`
2. **Add `__init__.py`** - for all new packages
3. **Export public API** - in package `__init__.py`
4. **Write tests first** - TDD approach preferred
5. **Add to `pyproject.toml`** - if adding new dependencies

## Common Patterns

### Mocking External Dependencies

```python
from unittest.mock import MagicMock, patch

@patch("rag_agent.agent.ChatOpenAI")
@patch("rag_agent.agent.create_retriever_from_urls")
def test_something(mock_retriever, mock_llm):
    # Setup mocks
    mock_retriever.return_value = MagicMock()
    mock_llm.return_value = MagicMock()
    # Test code
```

### Testing LangGraph Nodes

```python
@pytest.mark.unit
def test_node_function():
    # Create test state
    state = MessagesState(messages=[HumanMessage(content="test")])
    # Create node
    node = create_some_node(model)
    # Test node
    result = node(state)
    # Assertions
    assert result["messages"][-1].content == "expected"
```

### Testing with Datasets

```python
@pytest.mark.evaluation
def test_dataset_loader():
    loader = MIRAGELoader()
    dataset = loader.load_dataset()
    assert len(dataset.get_questions()) > 0
    # Test dataset structure
```

## Commit Guidelines

### Commit Message Format

- **First line**: Brief summary (< 50 chars)
- **Body**: Detailed explanation if needed
- **Reference issues**: Use `#issue_number` if applicable

### Before Committing

1. **Run pre-commit hooks**: `pre-commit run --all-files`
2. **Run all tests**: `pytest tests/` (not just unit tests)
3. **Check coverage**: `pytest --cov=rag_agent tests/`
4. **Format code**: `black . && isort .`
5. **Lint code**: `ruff check .`

## Documentation

### Code Documentation

- **Docstrings**: All public functions, classes, and methods
- **Type hints**: All function signatures
- **Comments**: For complex logic, not obvious code

### Project Documentation

- **README.md**: Project overview, installation, quick start
- **AGENTS.md**: This file - guidelines for AI agents
- **CONTRIBUTING.md**: Guidelines for human contributors
- **docs/ARCHITECTURE.md**: System architecture documentation
- **docs/EVALUATION_GUIDE.md**: Evaluation framework guide

## Questions or Issues

If you encounter issues or need clarification:

1. **Check existing tests** - see how similar functionality is tested
2. **Review the architecture docs** - understand how features are integrated
3. **Check pre-commit config** - understand what checks run
4. **Review evaluation framework** - understand the architecture

## Code Validation Requirements

**CRITICAL**: Never return code changes that have not been validated through actual execution.

### Mandatory Validation Steps

1. **Run the actual code path**: If fixing a bug, reproduce the exact error first, then verify the fix works
2. **Test with real execution**: Don't just check syntax - actually run the code that was changed
3. **Verify imports**: Ensure all imports are present and accessible in the execution context
4. **Check scope issues**: Verify variables/functions are accessible where they're used
5. **Test edge cases**: Especially for fixes, test the specific scenario that was failing

### What NOT to Do

- ❌ **NEVER** describe code changes as "complete" or "fixed" without running the actual code
- ❌ **NEVER** assume imports are correct without verifying they work at runtime
- ❌ **NEVER** skip testing because "the code looks right"
- ❌ **NEVER** return code that hasn't been executed successfully

### What TO Do

- ✅ **ALWAYS** run the exact command/operation that was failing
- ✅ **ALWAYS** verify the fix works with the actual failing scenario
- ✅ **ALWAYS** test imports by actually importing and using them
- ✅ **ALWAYS** check for scope issues (closures, nested functions, etc.)
- ✅ **ALWAYS** run unit tests for the changed code
- ✅ **ALWAYS** verify the fix doesn't break existing functionality

### Validation Checklist

Before describing any code change as complete:

- [ ] Reproduced the original error (if fixing a bug)
- [ ] Applied the fix
- [ ] Ran the exact failing command/scenario
- [ ] Verified the fix resolves the issue
- [ ] Ran relevant unit tests
- [ ] Checked for new errors or warnings
- [ ] Verified imports are correct and accessible
- [ ] Tested edge cases related to the change

## Summary Checklist

Before submitting code:

- [ ] All unit tests pass (`pytest -m "unit and not slow"`)
- [ ] Code formatted with black/isort
- [ ] No linting errors (ruff)
- [ ] Type hints added where appropriate
- [ ] Docstrings updated
- [ ] Tests added for new functionality
- [ ] Pre-commit hooks pass
- [ ] Backward compatibility maintained
- [ ] No API keys or sensitive data committed
- [ ] Dependencies added to `pyproject.toml` if needed
- [ ] **Code actually runs** - verified through execution, not just inspection
