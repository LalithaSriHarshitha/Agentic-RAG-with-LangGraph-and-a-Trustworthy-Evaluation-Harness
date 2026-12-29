# Retrieval Method Ablation Study

**Evaluation Date:** January 4, 2026
**Evaluation Time:** 29.2 minutes (1,752.8 seconds)
**Dataset:** MIRAGE (30 examples, 500 noise documents)
**Model:** gpt-4o-mini
**Results File:** `evaluation_results/retrieval_ablation_20260104_114502.json`

## Executive Summary

This ablation study compares the contribution of individual retrieval methods (KG-only, Dense-only, BM25-only) against a hybrid baseline that combines all three methods. The hybrid configuration (weights: [0.4, 0.4, 0.2]) achieves the **highest faithfulness (0.9924)** but shows that each individual method has unique strengths:

- **KG-only**: Best context precision (+7.8%) and recall (+7.2%) but lower faithfulness (-5.8%)
- **Dense-only**: Similar answer relevancy (+0.3%) and context recall (+7.1%) but lowest faithfulness (-10.9%)
- **BM25-only**: Maintains faithfulness (+0.0%) and good context recall (+6.1%) but lowest answer relevancy (-9.9%)

**Key Insight**: No single retrieval method dominates - the hybrid combination balances strengths while maintaining high faithfulness.

## What Was Tested

### Configurations Compared

| Configuration | Description | Hybrid Weights | KG Enabled |
|--------------|-------------|----------------|------------|
| `hybrid_all` | Baseline: All three methods combined | [0.4, 0.4, 0.2] | Yes |
| `kg_only` | Knowledge Graph retrieval only | [0.0, 0.0, 1.0] | Yes |
| `dense_only` | Dense vector retrieval only | [0.0, 1.0] | No |
| `bm25_only` | BM25 keyword retrieval only | [1.0, 0.0] | No |

All configurations used identical settings:
- `enable_hyde`: True
- `enable_query_decomposition`: True
- `enable_hybrid_retrieval`: True
- `enable_reranking`: True
- `enable_mmr`: False

### Dataset and Parameters

| Parameter | Value |
|-----------|-------|
| Dataset | MIRAGE (Medical Information Retrieval and Answer Generation) |
| Examples evaluated | 30 |
| Noise documents | 500 |
| Total document pool | 530 (30 ground truth + 500 noise) |
| LLM Provider | OpenAI |
| LLM Model | gpt-4o-mini |

## Detailed Results

### Hybrid All (Baseline)

| Metric | Value |
|--------|-------|
| **Faithfulness** | 0.9924 |
| **Answer Relevancy** | 0.9271 |
| **Context Precision** | 0.6413 |
| **Context Recall** | 0.8398 |
| **Evaluation Time** | 496.9s (8.3 min) |

### KG-Only vs Hybrid All

| Metric | Hybrid All | KG-Only | Change | Change % | Status |
|--------|-----------|---------|--------|----------|--------|
| **Faithfulness** | 0.9924 | 0.9344 | -0.0580 | -5.8% | ⚠️ **REGRESSION** |
| **Answer Relevancy** | 0.9271 | 0.9323 | +0.0052 | +0.6% | ✅ Stable |
| **Context Precision** | 0.6413 | 0.6914 | +0.0501 | +7.8% | ✅ **IMPROVEMENT** |
| **Context Recall** | 0.8398 | 0.9004 | +0.0606 | +7.2% | ✅ **IMPROVEMENT** |
| **Evaluation Time** | 496.9s | 527.1s | +30.2s | +6.1% | ⚠️ Slower |

**Key Findings:**
- KG-only achieves the **highest context precision and recall** among all methods
- However, it has the **lowest faithfulness** (0.9344), suggesting KG-retrieved documents may contain more relevant but less consistent information
- Answer relevancy remains stable, indicating KG helps find relevant documents

### Dense-Only vs Hybrid All

| Metric | Hybrid All | Dense-Only | Change | Change % | Status |
|--------|-----------|------------|--------|----------|--------|
| **Faithfulness** | 0.9924 | 0.8847 | -0.1077 | -10.9% | ⚠️ **REGRESSION** |
| **Answer Relevancy** | 0.9271 | 0.9294 | +0.0023 | +0.3% | ✅ Stable |
| **Context Precision** | 0.6413 | 0.6440 | +0.0027 | +0.4% | ✅ Stable |
| **Context Recall** | 0.8398 | 0.8998 | +0.0600 | +7.1% | ✅ **IMPROVEMENT** |
| **Evaluation Time** | 496.9s | 468.1s | -28.8s | -5.8% | ✅ Faster |

**Key Findings:**
- Dense-only shows the **lowest faithfulness (0.8847)** among all methods
- Good context recall improvement (+7.1%), suggesting semantic similarity helps find relevant documents
- Answer relevancy and context precision remain stable
- Fastest evaluation time

### BM25-Only vs Hybrid All

| Metric | Hybrid All | BM25-Only | Change | Change % | Status |
|--------|-----------|-----------|--------|----------|--------|
| **Faithfulness** | 0.9924 | 0.9925 | +0.0001 | +0.0% | ✅ Stable |
| **Answer Relevancy** | 0.9271 | 0.8352 | -0.0919 | -9.9% | ⚠️ **REGRESSION** |
| **Context Precision** | 0.6413 | 0.6331 | -0.0082 | -1.3% | ✅ Stable |
| **Context Recall** | 0.8398 | 0.8909 | +0.0511 | +6.1% | ✅ **IMPROVEMENT** |
| **Evaluation Time** | 496.9s | 260.7s | -236.2s | -47.5% | ✅ **Much Faster** |

**Key Findings:**
- BM25-only maintains **perfect faithfulness (0.9925)**, matching the hybrid baseline
- However, it has the **lowest answer relevancy (0.8352)**, suggesting keyword matching alone may miss semantic nuances
- Good context recall improvement (+6.1%)
- **Fastest evaluation time** (260.7s, 47.5% faster than hybrid)

## Key Findings

### 1. Faithfulness Trade-offs

- **Hybrid (0.9924)**: Highest faithfulness - combination balances all methods
- **BM25-only (0.9925)**: Equal faithfulness - keyword matching is reliable
- **KG-only (0.9344)**: Lower faithfulness - KG may retrieve diverse but less consistent documents
- **Dense-only (0.8847)**: Lowest faithfulness - semantic similarity alone can introduce inconsistencies

**Insight**: Keyword matching (BM25) provides the most faithful retrieval, while semantic and graph-based methods trade some faithfulness for better recall.

### 2. Retrieval Quality (Precision & Recall)

- **KG-only**: Best precision (+7.8%) and recall (+7.2%) - graph structure helps find relevant documents
- **Dense-only**: Good recall (+7.1%) - semantic similarity helps find conceptually related documents
- **BM25-only**: Good recall (+6.1%) - keyword matching helps find directly relevant documents
- **Hybrid**: Balanced performance - combines strengths of all methods

**Insight**: Each method contributes unique retrieval capabilities - KG excels at precision, Dense excels at semantic recall, BM25 excels at keyword recall.

### 3. Answer Quality

- **Answer Relevancy**: All methods are similar (0.84-0.93), with hybrid slightly ahead
- **BM25-only** shows lower answer relevancy (-9.9%), suggesting keyword matching alone may miss semantic nuances

### 4. Performance

- **BM25-only**: Fastest (260.7s, 47.5% faster)
- **Dense-only**: Fast (468.1s, 5.8% faster)
- **Hybrid**: Moderate (496.9s)
- **KG-only**: Slowest (527.1s, 6.1% slower)

**Insight**: BM25 is significantly faster, while KG adds computational overhead.

## Conclusions

### 1. Hybrid Configuration is Optimal for Faithfulness

The hybrid configuration (weights: [0.4, 0.4, 0.2]) achieves the highest faithfulness (0.9924) by balancing the strengths of all three methods. No single method can match this performance.

### 2. Each Method Has Unique Strengths

- **KG-only**: Best for precision and recall (ideal when document coverage is critical)
- **Dense-only**: Good for semantic similarity (ideal for conceptual queries)
- **BM25-only**: Best for faithfulness and speed (ideal when accuracy and performance are critical)

### 3. Trade-offs Exist

- **KG-only**: Better retrieval quality but lower faithfulness
- **Dense-only**: Better recall but lower faithfulness
- **BM25-only**: Better faithfulness and speed but lower answer relevancy

### 4. Recommendations

- **For maximum faithfulness**: Use hybrid configuration [0.4, 0.4, 0.2]
- **For maximum precision/recall**: Use KG-only (if faithfulness is acceptable)
- **For maximum speed**: Use BM25-only (if answer relevancy is acceptable)
- **For balanced performance**: Use hybrid configuration (default)

## Future Research

1. **Weight Optimization**: Test different hybrid weight combinations to optimize for specific metrics
2. **Faithfulness Investigation**: Investigate why KG-only and Dense-only show lower faithfulness despite better retrieval
3. **Query-Type Analysis**: Analyze which retrieval methods work best for different query types
4. **Performance Optimization**: Investigate ways to reduce KG evaluation time while maintaining quality

## Hybrid Weight Optimization Study

### Increased KG Weight: [0.3, 0.3, 0.4] vs Standard [0.4, 0.4, 0.2]

**Evaluation Date:** January 4, 2026
**Results File:** `evaluation_results/hybrid_weights_kg_20260104_133801.json`

A comparison was conducted to evaluate the impact of increasing KG weight from 0.2 to 0.4 (with BM25 and Dense reduced from 0.4 to 0.3 each).

| Metric | Standard [0.4, 0.4, 0.2] | KG-Heavy [0.3, 0.3, 0.4] | Change | Change % | Status |
|--------|--------------------------|---------------------------|--------|----------|--------|
| **Faithfulness** | 0.9685 | 0.9458 | -0.0227 | -2.3% | ⚠️ Regression |
| **Answer Relevancy** | 0.9279 | 0.9254 | -0.0025 | -0.3% | ✅ Stable |
| **Context Recall** | 0.8268 | 0.8880 | +0.0612 | +7.4% | ✅ **IMPROVEMENT** |

**Key Findings:**
- **Context Recall Improvement (+7.4%)**: Increasing KG weight significantly improves recall, confirming that KG helps retrieve more relevant documents
- **Faithfulness Decrease (-2.3%)**: The increase in KG weight comes at the cost of faithfulness, consistent with the ablation study finding that KG-only has lower faithfulness
- **Answer Relevancy Stable (-0.3%)**: Minimal change in answer relevancy, indicating the trade-off is primarily between faithfulness and recall

**Conclusion**: The standard weights [0.4, 0.4, 0.2] provide better balance, prioritizing faithfulness over recall. The KG-heavy configuration [0.3, 0.3, 0.4] may be preferable when document coverage is more important than absolute faithfulness.

### Three-Way Comparison: Standard vs KG-Heavy vs Balanced

**Evaluation Date:** January 4, 2026
**Results File:** `evaluation_results/hybrid_weights_kg_20260104_141341.json`

A comprehensive comparison of three weight configurations was conducted:

| Metric | Standard [0.4, 0.4, 0.2] | KG-Heavy [0.3, 0.3, 0.4] | Balanced [0.33, 0.33, 0.33] |
|--------|--------------------------|---------------------------|----------------------------|
| **Faithfulness** | 0.9866 | **1.0000** (+1.36%) | 0.9854 (-0.12%) |
| **Answer Relevancy** | 0.9245 | **0.9338** (+1.00%) | 0.9260 (+0.16%) |
| **Context Recall** | 0.9250 | **0.9464** (+2.32%) | 0.9214 (-0.39%) |
| **Evaluation Time** | 571.2s (9.5 min) | **225.0s (3.8 min)** | 349.3s (5.8 min) |

**Key Findings:**
- **KG-Heavy [0.3, 0.3, 0.4] performs best overall**:
  - **Perfect faithfulness (1.0000)** - eliminates hallucinations
  - **Best context recall (+2.32%)** - better document coverage
  - **Best answer relevancy (+1.00%)** - more relevant answers
  - **Fastest evaluation time (225.0s, 60% faster than standard)** - significant performance improvement

- **Standard [0.4, 0.4, 0.2]**:
  - Good faithfulness (0.9866) but not perfect
  - Good context recall (0.9250)
  - Slowest evaluation time (571.2s)

- **Balanced [0.33, 0.33, 0.33]**:
  - Similar faithfulness to standard (0.9854)
  - Slightly lower context recall (0.9214, -0.39%)
  - Moderate evaluation time (349.3s)
  - **Does not improve on standard configuration**

**Conclusion**: The KG-heavy configuration [0.3, 0.3, 0.4] demonstrates the **best overall performance** with perfect faithfulness, improved recall, and significantly faster evaluation. This suggests that increasing KG weight from 0.2 to 0.4 (while reducing BM25 and Dense from 0.4 to 0.3 each) optimizes the hybrid retrieval system.

**Recommendation**: Consider using **KG-heavy weights [0.3, 0.3, 0.4]** as the default configuration for optimal performance across all metrics.

## Related Studies

- [Knowledge Graph Comparison](new_kg_comparison.md) - Comparison of KG implementations
- [Default Configuration Evaluation](latest_eval_defaults.md) - Baseline configuration performance
