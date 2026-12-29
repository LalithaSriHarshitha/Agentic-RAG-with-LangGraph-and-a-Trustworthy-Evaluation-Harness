# RAG Agent Architecture

This document describes the current architecture of the agentic RAG system, including all implemented features and improvements.

Last Updated: December 2025

## Overview

The RAG agent implements an intelligent retrieval-augmented generation system that:

1. **Decides when to retrieve** vs. respond directly
2. **Grades document relevance** with evidence-gap analysis
3. **Rewrites queries** when retrieval yields irrelevant results
4. **Decomposes complex queries** into focused subquestions
5. **Synthesizes answers** from multiple retrieval passes with proper citations

All features are **backward compatible** and configurable via parameters of `create_rag_agent()`. HyDE, query decomposition, hybrid retrieval and reranking are **on by default**; the knowledge graph and MMR are **off by default**.

---

## Graph Architecture

### Current Graph Structure (All Features Enabled)

#### Text-Based Diagram

```text
                        ┌───────┐
                        │ START │
                        └───┬───┘
                            │
                            ▼
                ┌───────────────────────┐
                │      planner          │ (if enable_query_decomposition=True)
                │                       │
                │ • Analyzes question   │
                │ • Creates subquestion │
                │   plan if complex     │
                └───┬───────────────┬───┘
                    │               │
        needs_      │               │ no decomposition
        decomposition│               │
                    ▼               ▼
        ┌──────────────────┐  ┌──────────────────────────────┐
        │  subquery_map    │  │ generate_query_or_respond   │
        │                  │  │                             │
        │ • Retrieves      │  │ • Decides: retrieve or      │
        │   context for    │  │   respond                   │
        │   each subq      │  │ • Optional: HyDE expansion  │
        │ • Tags by        │  │   (if enable_hyde=True)     │
        │   subquestion    │  │ • Forces retrieval on 1st   │
        └────────┬─────────┘  └───┬──────────────────────┬───┘
                 │                 │                      │
                 │                 │ Tool Call?           │ Direct Response?
                 │                 │                      │
                 │                 ▼                      ▼
                 │         ┌─────────────┐         ┌──────────┐
                 │         │   retrieve  │         │   END    │
                 │         │  (ToolNode) │         │          │
                 │         │             │         │ (Answer) │
                 │         │ • Executes  │         └──────────┘
                 │         │   retriever │
                 │         │   tool      │
                 │         └──────┬──────┘
                 │                │
                 │                ▼
                 │    ┌───────────────────────┐
                 │    │ evidence_gap_analysis │
                 │    │                       │
                 │    │ • Analyzes relevance  │
                 │    │ • Identifies gaps     │
                 │    │ • Suggests targeted   │
                 │    │   retrieval tasks     │
                 │    └───┬───────────────┬───┘
                 │        │               │
                 │        │ Sufficient?   │ Need more?
                 │        │               │ (attempts < max)
                 │        │               │
                 │        ▼               ▼
                 │  ┌──────────────┐  ┌────────────────┐
                 │  │ synthesis    │  │rewrite_question│
                 │  │ OR           │  │                │
                 │  │generate_answer│  │ • Reformulates │
                 │  │              │  │   query        │
                 │  │ • Generates  │  │ • Uses gap     │
                 │  │   final      │  │   analysis if  │
                 │  │   answer     │  │   available    │
                 │  │ • Validates  │  └────────┬───────┘
                 │  │   citations  │           │
                 │  └──────┬───────┘           │
                 │         │                   │ (Loops back)
                 │         │                   │
                 └─────────┴───────────────────┘
                            │
                            ▼
                      ┌──────────┐
                      │   END    │
                      │          │
                      │ (Answer) │
                      └──────────┘
```

#### Mermaid Diagram (Alternative Format)

```mermaid
graph TD
    START([START]) --> planner{Query<br/>Decomposition<br/>Enabled?}

    planner -->|Yes| planner_node[planner<br/>Analyzes question<br/>Creates subquestion plan]
    planner -->|No| query_or_respond[generate_query_or_respond<br/>Decides: retrieve or respond<br/>Optional: HyDE expansion]

    planner_node -->|needs_decomposition| subquery_map[subquery_map<br/>Retrieves context for<br/>each subquestion<br/>Tags by subquestion ID]
    planner_node -->|no_decomposition| query_or_respond

    subquery_map --> synthesis[synthesis<br/>Synthesizes answers from<br/>multiple subquestions<br/>Validates citations]
    synthesis --> END([END])

    query_or_respond -->|Tool Call| retrieve[retrieve<br/>ToolNode<br/>Executes retriever tool]
    query_or_respond -->|Direct Response| END

    retrieve --> gap_analysis[evidence_gap_analysis<br/>Analyzes relevance<br/>Identifies gaps<br/>Suggests targeted retrieval]

    gap_analysis -->|Sufficient OR<br/>max attempts| answer_decision{Query<br/>Decomposition<br/>Enabled?}
    gap_analysis -->|Need more| rewrite[rewrite_question<br/>Reformulates query<br/>Uses gap analysis]

    answer_decision -->|Yes| synthesis
    answer_decision -->|No| generate_answer[generate_answer<br/>Generates final answer<br/>Validates citations]

    generate_answer --> END
    rewrite --> query_or_respond

    style START fill:#e1f5e1
    style END fill:#ffe1e1
    style planner_node fill:#e1e5ff
    style subquery_map fill:#e1e5ff
    style synthesis fill:#e1e5ff
    style query_or_respond fill:#fff5e1
    style retrieve fill:#ffe1f5
    style gap_analysis fill:#e1fff5
    style rewrite fill:#f5e1ff
    style generate_answer fill:#e1fff5
```

#### PlantUML Diagram (Alternative Format)

```plantuml
@startuml RAG Agent Architecture
!define START_COLOR #e1f5e1
!define END_COLOR #ffe1e1
!define OPTIONAL_COLOR #e1e5ff
!define DECISION_COLOR #fff5e1
!define RETRIEVE_COLOR #ffe1f5
!define ANALYSIS_COLOR #e1fff5
!define REWRITE_COLOR #f5e1ff

start

if (Query Decomposition\nEnabled?) then (yes)
  :**planner**\nAnalyzes question\nCreates subquestion plan;
  if (needs_decomposition?) then (yes)
    :**subquery_map**\nRetrieves context for\neach subquestion\nTags by subquestion ID;
    :**synthesis**\nSynthesizes answers from\nmultiple subquestions\nValidates citations;
    stop
  else (no)
    :**generate_query_or_respond**\nDecides: retrieve or respond\nOptional: HyDE expansion;
  endif
else (no)
  :**generate_query_or_respond**\nDecides: retrieve or respond\nOptional: HyDE expansion;
endif

if (Tool Call?) then (yes)
  :**retrieve**\nToolNode\nExecutes retriever tool;
  :**evidence_gap_analysis**\nAnalyzes relevance\nIdentifies gaps\nSuggests targeted retrieval;
  if (Evidence sufficient OR\nmax attempts reached?) then (yes)
    if (Query Decomposition\nEnabled?) then (yes)
      :**synthesis**\nSynthesizes answers from\nmultiple subquestions\nValidates citations;
    else (no)
      :**generate_answer**\nGenerates final answer\nValidates citations;
    endif
    stop
  else (no)
    :**rewrite_question**\nReformulates query\nUses gap analysis;
    repeat
      :**generate_query_or_respond**\nDecides: retrieve or respond\nOptional: HyDE expansion;
    repeat while (Tool Call?)
  endif
else (no)
  stop
endif

stop

@enduml
```

### Simplified Graph (Default Configuration)

With query decomposition disabled (`enable_query_decomposition=False`), the graph is simpler:

**Text Format:**
```
START → generate_query_or_respond → retrieve → evidence_gap_analysis → generate_answer → END
                                                          ↓ (insufficient)
                                                  rewrite_question ──┘
```

**Mermaid Format:**
```mermaid
graph TD
    START([START]) --> query[generate_query_or_respond]
    query -->|Tool Call| retrieve[retrieve]
    query -->|Direct Response| END([END])
    retrieve --> gap[evidence_gap_analysis]
    gap -->|Sufficient| answer[generate_answer]
    gap -->|Need more| rewrite[rewrite_question]
    rewrite --> query
    answer --> END

    style START fill:#e1f5e1
    style END fill:#ffe1e1
```

### Diagram Format Notes

The architecture documentation includes multiple diagram formats:

- **Text-based diagrams**: Universal compatibility, readable in any text viewer
- **Mermaid diagrams**: Rendered in GitHub, GitLab, many Markdown viewers, and VS Code with extensions
- **PlantUML diagrams**: Rendered in PlantUML-compatible viewers and IDEs

Choose the format that works best for your viewing environment. For articles and documentation, Mermaid is recommended for its wide compatibility and clean rendering.

### Current Architecture Features

- Citation metadata, prompts, validation
- Structure-aware chunking, structured citations
- Evidence store, gap critic, query decomposition, synthesis
- Map-reduce architecture (subquery_map), metadata filtering

### Key Components

- **Graph Nodes**: planner, generate_query_or_respond, retrieve, evidence_gap_analysis, rewrite_question, subquery_map, synthesis, generate_answer
- **State Management**: InstrumentedMessagesState with evidence store, query plans, execution traces

## Node Descriptions

### Core Nodes

#### `planner` (Optional)

- **Enabled by**: `enable_query_decomposition=True`
- **Purpose**: Analyzes questions and determines if decomposition is needed
- **Output**: Stores `QueryPlan` in `__query_plan__` state
- **Routing**: Routes to `subquery_map` if decomposition needed, otherwise to `generate_query_or_respond`

#### `generate_query_or_respond`

- **Purpose**: Decides whether retrieval is needed or can respond directly
- **Features**:
  - Optional HyDE query expansion (if `enable_hyde=True`)
  - Forces retrieval on first pass
  - Smart routing based on query complexity
- **Routing**:
  - If tool call requested → `retrieve`
  - Otherwise → `END` (direct response)

#### `retrieve`

- **Type**: `ToolNode` (wraps retriever tool)
- **Purpose**: Executes retrieval using the retriever tool
- **Features**:
  - Supports metadata filtering
  - Supports MMR for diversity
  - Formats results with citation metadata
- **Routing**: Always goes to `evidence_gap_analysis`

#### `evidence_gap_analysis`

- **Purpose**: Intelligent analysis of retrieved context (always enabled)
- **Features**:
  - Identifies missing information (`missing_points`)
  - Detects unsupported claims
  - Suggests targeted retrieval tasks (`next_retrieval_tasks`)
- **Output**: Stores `EvidenceGapAnalysis` in `__evidence_gap_analysis__` state
- **Routing**: Routes based on `should_generate` flag

#### `rewrite_question`

- **Purpose**: Improves queries when retrieval fails
- **Features**:
  - Uses evidence-gap analysis if available for targeted rewriting
  - Reformulates query for better retrieval
- **Routing**: Always loops back to `generate_query_or_respond`

#### `subquery_map` (Optional)

- **Enabled by**: `enable_query_decomposition=True`
- **Purpose**: Map phase of map-reduce pattern
- **Features**:
  - Retrieves context for each subquestion separately
  - Tags contexts by subquestion ID
  - Combines all contexts for synthesis
- **Routing**: Always goes to `synthesis`

#### `synthesis` (Optional)

- **Enabled by**: `enable_query_decomposition=True`
- **Purpose**: Reduce phase of map-reduce pattern
- **Features**:
  - Synthesizes answers from multiple subquestions
  - Integrates evidence from all subquestions
  - Validates citations
- **Routing**: Always goes to `END`

#### `generate_answer`

- **Purpose**: Generates final answer from retrieved context
- **Features**:
  - Citation-aware prompts
  - Post-processing citation validation
  - Removes hallucinated citations
- **Routing**: Always goes to `END`

---

## State Management

### InstrumentedMessagesState

The graph state includes:

```python
class InstrumentedMessagesState(TypedDict, total=False):
    # Messages with reducer for accumulation
    messages: Annotated[list[BaseMessage], add_messages]

    # Execution tracking
    __execution_trace__: Optional[ExecutionTrace]
    __rewrite_attempts__: int
    __retrieval_attempts__: int

    # Query decomposition
    __query_plan__: Optional[Dict[str, Any]]  # QueryPlan structure
    __subquery_results__: Optional[Dict[str, Any]]  # Per-subquery retrieval results

    # Evidence-gap analysis
    __evidence_gap_analysis__: Optional[Dict[str, Any]]  # EvidenceGapAnalysis structure
    __retrieval_filters__: Optional[Dict[str, Any]]  # Metadata filters

    # Evidence store for citation tracking
    evidence_by_id: Optional[Dict[str, Dict[str, Any]]]
    evidence_sets: Optional[Dict[str, List[str]]]
    used_citations: Optional[List[str]]
    citation_policy: Optional[str]
```

---

## Feature Flags and Configuration

Defaults below match `create_rag_agent()` in `src/rag_agent/agent.py`; every feature can be toggled:

### Query Decomposition (`enable_query_decomposition`)

- **Default**: `True`
- **Enables**: Planner node, subquery_map, synthesis
- **Use case**: Complex multi-hop queries, compare/contrast questions
- **Graph changes**: Adds planner at START, map-reduce flow

### Evidence-Gap Critic

- **Status**: Always enabled
- **Enables**: Evidence-gap analysis node for intelligent gap analysis
- **Use case**: Better retrieval quality, targeted gap filling
- **Graph changes**: Uses `evidence_gap_analysis` for intelligent gap analysis

### HyDE Query Expansion (`enable_hyde`)

- **Default**: `True`
- **Enables**: Hypothetical Document Embeddings expansion
- **Use case**: Better semantic retrieval for ambiguous queries
- **Graph changes**: Adds HyDE expansion in `generate_query_or_respond`

### Metadata Filtering

- **Enables**: Filtering by source_path, tags, date ranges
- **Features**: Per-source caps, MMR for diversity
- **Configuration**: Pass `MetadataFilter` to `RAGAgent` constructor

---

## Data Flow Examples

### Example 1: Simple Query

```text
User: "What is RAG?"
  ↓
generate_query_or_respond: "Needs retrieval" → tool call
  ↓
retrieve: Fetches relevant documents
  ↓
evidence_gap_analysis: "Sufficient evidence" → yes
  ↓
generate_answer: "RAG is Retrieval-Augmented Generation..."
  ↓
END
```

### Example 2: Complex Query with Decomposition

```
User: "Compare RAG and fine-tuning approaches"
  ↓
planner: Creates subquestion plan
  - SubQ1: "What is RAG?"
  - SubQ2: "What is fine-tuning?"
  - SubQ3: "What are the trade-offs?"
  ↓
subquery_map: Retrieves context for each subquestion
  ↓
synthesis: Integrates answers into comparison
  ↓
END
```

### Example 3: Query Requiring Iteration (Gap Critic)

```text
User: "Explain transformer architecture"
  ↓
generate_query_or_respond → retrieve
  ↓
evidence_gap_analysis: "Missing: attention mechanism details"
  ↓
rewrite_question: "Explain transformer attention mechanism"
  ↓
generate_query_or_respond → retrieve (targeted retrieval)
  ↓
evidence_gap_analysis: "Sufficient"
  ↓
generate_answer: Complete answer with citations
  ↓
END
```

---

## Key Architectural Improvements

### Tier 1: Citation Infrastructure ✅

- **Citation metadata schema**: doc_id, chunk_id, source_path, page numbers
- **Citation prompts**: Enhanced prompts requiring citations
- **Citation validation**: Post-processing to remove hallucinated citations

### Tier 2: Structured Citations & Chunking ✅

- **Structure-aware chunking**: Headings first, then token windows, preserve code blocks
- **Structured citation models**: Pydantic models for citations
- **Normalized chunks**: Consistent citation metadata across documents

### Tier 3: Evidence Management & Query Intelligence ✅

- **Evidence store**: State-based citation tracking
- **Evidence-gap critic**: Intelligent gap analysis and targeted retrieval
- **Query decomposition**: Planner for complex queries
- **Synthesis node**: Multi-subquestion answer integration

### Tier 4: Map-Reduce Architecture ✅

- **subquery_map node**: Map phase for parallel subquery execution
- **Improved synthesis**: Better integration of multi-subquestion evidence
- **Metadata filtering**: Advanced retrieval filtering capabilities
- **MMR and diversity**: Retrieval result diversification

---

## Performance Characteristics

### Latency

- **Simple queries**: 1-2 LLM calls, 1 retrieval pass
- **Complex queries (decomposition)**: 3-6 LLM calls (planner + per-subquery + synthesis), multiple retrieval passes
- **Iterative retrieval (gap critic)**: 2-4 retrieval passes depending on gap analysis

### Efficiency Improvements (Tier 4)

- **Fewer retrieval calls**: 2.32 → 1.68 average (map-reduce optimization)
- **Fewer graph steps**: 6.96 → 6.28 average (better routing)

### Quality Improvements

- **Context precision**: 0 → 1.0 (perfect with map-reduce)
- **Context recall**: 0.04 → 0.96 (+2300% with map-reduce)
- **Answer relevancy**: +35% improvement

---

## Evaluation Results

### Tier 3 Evaluation (MIRAGE, 18 examples)

- Evidence-gap critic: Improves faithfulness (+8%)
- Query decomposition: Dramatically improves context metrics (precision: 0 → 1.0, recall: 0.11 → 0.92)

### Tier 4 Evaluation (MIRAGE, 25 examples)

- Map-reduce architecture: Perfect context precision (1.0), 96% context recall
- Efficiency: 27% fewer retrieval calls, 10% fewer graph steps

## Future Enhancements

### Multi-Query Expansion 🔜

- LLM-based keyword variant generation
- Current: Structure in place (placeholder)
- Future: Improved retrieval recall for ambiguous queries
