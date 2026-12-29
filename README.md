# Agentic RAG Agent

An intelligent Retrieval-Augmented Generation (RAG) agent built with LangGraph that implements an adaptive workflow for question-answering.

## Features

All advanced features are **enabled by default** for optimal performance:

- **Intelligent Retrieval Decision**: Decides when to retrieve vs. respond directly
- **Evidence-Gap Critic**: Intelligent gap analysis and targeted retrieval (enabled by default)
- **Query Decomposition**: Map-reduce pattern for complex multi-hop queries (enabled by default)
- **HyDE Query Expansion**: Hypothetical document embeddings for better retrieval (enabled by default)
- **Hybrid Retrieval**: BM25 + Dense vector search for comprehensive coverage (enabled by default)
- **Cross-Encoder Reranking**: Precision reranking of retrieved documents (enabled by default)
- **Answer Generation & Synthesis**: Produces answers from relevant context with proper citations
- **Citation Tracking**: Full citation metadata and validation
- **Structure-Aware Chunking**: Intelligent chunking that preserves document structure
- **Evaluation Framework**: Comprehensive evaluation with RAGAS metrics, workflow metrics, and multi-hop metrics
- **Metadata Filtering**: Advanced retrieval filtering with MMR for diversity

## Installation

Requires **Python 3.11 or newer**. Python 3.10 reached end-of-life in October 2026, and the
latest releases of several dependencies (which carry security fixes) no longer support it; on 3.10
`pip` resolves older versions with known vulnerabilities, so it is not supported.

```bash
pip install -e .
```

For evaluation features, install with optional dependencies:
```bash
pip install -e ".[evaluation]"
```

## Quick Start

### Basic Usage

```python
from rag_agent import create_rag_agent

# Create agent from URLs
agent = create_rag_agent(
    urls=["https://example.com/doc1", "https://example.com/doc2"],
    model_name="gpt-4o"
)

# Query the agent
response = agent.query("What is the return policy?")
print(response)
```

### Minimal Configuration

All advanced features are enabled by default, so the basic usage above already includes:
- HyDE query expansion
- Hybrid retrieval (BM25 + Dense)
- Cross-encoder reranking
- Evidence-gap critic
- Query decomposition for complex queries

### Disabling Features (for simpler/faster mode)

```python
from rag_agent import create_rag_agent

# Create a simpler agent with features disabled for faster responses
agent = create_rag_agent(
    urls=["https://example.com/docs"],
    model_name="gpt-4o",
    enable_query_decomposition=False,     # Disable map-reduce
    enable_hyde=False,                    # Disable query expansion
    enable_hybrid_retrieval=False,        # Use dense retrieval only
    enable_reranking=False,               # Skip reranking
)

response = agent.query("What is the return policy?")
```

### Answering Only From Your Documents

By default the agent may fall back on the model's own knowledge when the documents don't
cover a question (such answers carry no `[Source N]` citation). To forbid that:

```python
agent = create_rag_agent(urls=[...], grounded_only=True)
```

```bash
rag-agent query "Your question" --store-path ./my_store --grounded-only
```

When the documents lack the answer, the agent replies
"I couldn't find this in the provided documents." The Streamlit UI has the same option
under Retrieval Settings ("Answer only from my documents").

### With Persistent Vector Store (LanceDB)

By default, the agent uses an in-memory vector store. For production use or evaluations requiring persistence, use LanceDB:

```python
from rag_agent import create_rag_agent

# Create agent with persistent LanceDB vector store
agent = create_rag_agent(
    urls=["https://example.com/docs"],
    model_name="gpt-4o",
    vectorstore_type="lancedb",
    vectorstore_path="./my_vectorstore",
    table_name="documents",
    mode="overwrite",  # or "append" to add documents
)

response = agent.query("What is the return policy?")
```

**Reusing Existing Vector Store** (useful for evaluations):

```python
# First run: create and index
agent1 = create_rag_agent(
    documents=documents,
    model_name="gpt-4o",
    vectorstore_type="lancedb",
    vectorstore_path="./eval_vectorstore",
    mode="overwrite",
)

# Subsequent runs: reuse existing store (much faster)
agent2 = create_rag_agent(
    documents=[],  # Empty - will reuse existing
    model_name="gpt-4o",
    vectorstore_type="lancedb",
    vectorstore_path="./eval_vectorstore",
    reuse_existing=True,  # Reuse without re-indexing
)
```

**For Evaluations with Isolation** (recommended):

```python
import time

# Use separate stores per experiment for isolation
experiment_id = f"eval_{int(time.time())}"
vectorstore_path = f"./eval_stores/{experiment_id}"

agent = create_rag_agent(
    documents=pool_docs,
    model_name="gpt-4o",
    vectorstore_type="lancedb",
    vectorstore_path=vectorstore_path,
    mode="overwrite",  # Fresh store for each experiment
    reuse_existing=False,  # Don't reuse across experiments
)
```

## Safety and Robustness

Retrieved documents are **untrusted input**. The pipeline treats them that way:

| Defense | Default | What it does |
|---------|---------|--------------|
| Marker neutralization | always on | Lines of document text that look like the pipeline's own structure (`Source 3 ...`, `[chunk_id: x]`, `---`, `=== ... ===`) are quoted, and metadata is flattened to one bracket-free line, so a document cannot forge a source |
| Header-anchored citation validation | always on | A `[Source N]` / `[^chunk_id]` citation is valid only if a real header line for it exists in the context; the text "Source 12" appearing inside a document no longer counts |
| `ContextPolicy(guard_untrusted=True)` | opt-in | Wraps the context in `<retrieved_context>` tags with an instruction to treat it as data and never follow instructions inside it (a document cannot close the tag early) |
| `ContextPolicy(max_chars=N)` | opt-in | Keeps whole passages in relevance order up to a budget and says what was dropped, so oversized context cannot silently overflow a small model's window (e.g. a local model's 2-4k tokens). Citation validation runs against what the model actually saw |

```python
from rag_agent import create_rag_agent
from rag_agent.context_policy import ContextPolicy

agent = create_rag_agent(
    urls=[...],
    context_policy=ContextPolicy(max_chars=24_000, guard_untrusted=True),
)
```

With no policy, prompts are byte-for-byte what they were before (a golden-prompt test enforces it).

**What is and is not tested.** The structural defenses are tested offline, end to end, with a
scripted model (a poisoned document cannot validate a fabricated citation or break out of the
frame). Whether a *particular LLM* obeys an injected instruction is model-dependent and is **not**
measured here.

**Surviving a model outage.** The graph works with LangChain's built-in fallbacks, so no extra
code is needed (this is covered by a test):

```python
primary = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
backup = ChatOpenAI(model="gpt-4o-mini")
agent = create_rag_agent(urls=[...], model=primary.with_fallbacks([backup]))
```

Without a fallback an outage raises, rather than returning an empty or made-up answer. This covers
the chat model; embeddings are a separate dependency (use the local `huggingface` provider to
remove it).

**Dependencies** are audited with `pip-audit` in CI. One advisory is accepted and documented in
`.github/workflows/ci.yml`: Pillow's `ImageMath` on a crafted TIFF (no fix yet; Pillow is only a
transitive dependency of Streamlit and RAGAS, and this project never calls `ImageMath`).

## Evaluation Framework

### Running Evaluations

```python
from rag_agent import create_rag_agent
from rag_agent.evaluation import EvaluationPipeline, MIRAGELoader

# Create agent
agent = create_rag_agent(urls=["..."], model_name="gpt-4o")

# Load dataset
dataset = MIRAGELoader()
pipeline = EvaluationPipeline(agent=agent)

# Run evaluation
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="baseline",
    max_examples=50
)

print(results["metrics"])
```

### Batch Evaluations

```python
from rag_agent.evaluation import BatchEvaluator

evaluator = BatchEvaluator()
configs = [
    {"experiment_name": "full_features"},  # All features enabled (default)
    {"experiment_name": "no_hyde", "enable_hyde": False},  # Disable HyDE only
    {"experiment_name": "minimal", "enable_hyde": False, "enable_hybrid_retrieval": False},
]

results = evaluator.run_batch_evaluation(
    dataset=MIRAGELoader(),
    configs=configs,
    max_examples=30
)
```

## Results

> **Status: pre-fix numbers, to be re-run.** The table below was produced **before** the evaluation
> fixes described in [Trustworthy Evaluation](#trustworthy-evaluation) (failed queries were scored as
> answers, partially failed judge calls were averaged away, and the judge LLM was not recorded). The
> result files behind it are not in this repository, so it cannot be verified, and it is kept only
> as a record of the original study. Re-run it with the commands below before relying on it; a new
> run records its judge, coverage and failure counts.

Retrieval-method ablation on MIRAGE (gpt-4o-mini, 30 questions, 530-document pool: 30 gold + 500 noise).
All runs keep HyDE, query decomposition and reranking on; only the retriever changes.

| Retriever | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Time |
|-----------|-------------:|-----------------:|------------------:|---------------:|-----:|
| Hybrid (BM25 0.4 / dense 0.4 / KG 0.2) | 0.992 | 0.927 | 0.641 | 0.840 | 497s |
| BM25 only | 0.993 | 0.835 | 0.633 | 0.891 | 261s |
| Dense only | 0.885 | 0.929 | 0.644 | 0.900 | 468s |
| KG only | 0.934 | 0.932 | 0.691 | 0.900 | 527s |

What this suggests:
- Hybrid is the only configuration that does not give up either faithfulness or answer relevancy.
- BM25 alone matches hybrid faithfulness at roughly half the time, but loses ~9 points of answer relevancy.
- Dense-only and KG-only retrieve more of the gold context but produce less faithful answers.

Caveats: n=30 with a single run, so small differences (< ~0.05) are within noise and no significance
testing was done. This ablation compares retrievers only. A naive-RAG vs. full-agent comparison is
scripted in `scripts/eval_naive_vs_agent.py` but its results are not yet recorded here.
Full write-up: [docs/retrieval_ablation_study.md](docs/retrieval_ablation_study.md).

## Trustworthy Evaluation

An evaluation number is only useful if you know what it is based on. Every experiment therefore
records, next to its metrics:

| Field | What it tells you |
|-------|-------------------|
| `query_summary` | queries `total` / `scored` / `failed` / `skipped`, plus queries graded on substituted gold contexts (`gold_context_fallback`) or excluded for answering without retrieval (`no_retrieval_excluded`) |
| `metric_coverage` | per metric, how many examples the score is actually based on (a judge call that fails yields NaN and used to be averaged away silently) |
| `config.judge` | which LLM graded the answers, whether it was the configured one or a **fallback**, and where the embeddings came from |
| `config.context_fallback` | `use` or `exclude` (see below) |

Failed and skipped queries are kept in the per-query record but **never scored** as if they were
real answers. `compare_results` turns these fields into explicit comparability warnings (different
judge, different number of scored queries, partial coverage, ...), `print_summary` shows them first,
and a comparison in which nothing could be compared ends as `INCONCLUSIVE`, never `PASSED`.

**Answers given without retrieval.** The agent may answer without retrieving. By default
(`context_fallback="use"`) such answers are graded against the dataset's *gold* contexts, which
makes faithfulness and context precision/recall optimistic for them. Set
`context_fallback="exclude"` (or `EVAL_CONTEXT_FALLBACK=exclude`) to leave them out of the RAGAS
metrics; they still count towards the workflow metrics.

### Running on a free API tier

```bash
export GOOGLE_API_KEY=...                 # never commit keys
export LLM_PROVIDER=google LLM_MODEL=gemini-3.5-flash-lite
export EVAL_LLM_PROVIDER=google EVAL_LLM_MODEL=gemini-3.5-flash   # separate judge
export EVAL_EMBEDDINGS_PROVIDER=huggingface   # local sentence-transformers, no embedding quota
export LLM_REQUESTS_PER_MINUTE=10             # one limiter shared by agent, HyDE and judge
export RAGAS_MAX_WORKERS=2 RAGAS_TIMEOUT=900  # queued judge calls must not time out into NaN
export EVAL_CONTEXT_FALLBACK=exclude EVAL_EXAMPLES=10 EVAL_NOISE_DOCS=50
python scripts/eval_naive_vs_agent.py
```

## Available Datasets

- **MIRAGE**: Metric-intensive benchmark for RAG evaluation (7,560 examples, 37,800-doc retrieval pool)
- **Synthetic**: Minimal baseline dataset for quick testing

## Evaluation Metrics

- **RAGAS Metrics**: Faithfulness, Answer Relevancy, Context Precision, Context Recall
- **Workflow Metrics**: Retrieval decision accuracy, document grading precision, query rewriting effectiveness
- **Multi-hop Metrics**: Reasoning score, document chain quality, information integration

## Project Structure

```
src/rag_agent/
├── agent.py              # Main RAGAgent class
├── graph.py              # LangGraph workflow
├── nodes.py              # Graph node implementations
├── retrieval/            # HyDE, hybrid (BM25+dense+KG), reranker, knowledge graph
├── ui/                   # Streamlit app
├── evaluation/           # Evaluation framework
│   ├── datasets/         # Dataset loaders (MIRAGE, synthetic)
│   ├── metrics/          # RAGAS, workflow, multi-hop metrics
│   ├── pipelines/        # Evaluation orchestrators
│   ├── tracking/         # Experiment tracking
│   └── tracing/          # Workflow tracers
```

## Testing

```bash
# Run all tests
pytest tests/

# Run only unit tests
pytest -m "unit and not slow"
```

## Local Quality Checks

Before committing, run local quality checks:

```bash
# Run all checks (linting, formatting, unit tests)
make check

# Or run the script directly
bash scripts/run_checks.sh
```

This runs:
- Ruff linting
- Black format checking
- Import sorting (isort)
- Fast unit tests (excluding slow tests)

## Knowledge Graph Requirements

If you plan to use knowledge graph features (`enable_knowledge_graph=True`), you must install the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

Without this model, knowledge graph features will fail with a clear error message. The model is required for proper entity extraction and relation extraction.

## Documentation

- **[Architecture](docs/ARCHITECTURE.md)**: Complete system architecture with all features
- **[Evaluation Guide](docs/EVALUATION_GUIDE.md)**: Comprehensive evaluation framework usage guide
- **[Experiment Tracking](docs/EXPERIMENT_TRACKING.md)**: Experiment tracking workflow and best practices
- **[Contributing](CONTRIBUTING.md)**: Guidelines for contributors
- **[AGENTS.md](AGENTS.md)**: Detailed guidelines for AI coding assistants

## License

MIT
