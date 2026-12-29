#!/bin/bash
# Run baseline evaluations for HyDE/KG development
#
# This script runs two evaluation configs:
# 1. baseline - Current defaults (KG off, HyDE enabled)
# 2. with_kg  - Baseline + Knowledge Graph enabled
#
# Usage:
#   ./scripts/run_baselines.sh           # Run with defaults (10 examples)
#   EVAL_EXAMPLES=5 ./scripts/run_baselines.sh  # Quick run with 5 examples
#
# Results saved to: evaluation_results/optional_features_eval_*.json
# Expected runtime: ~15-20 minutes (10 examples, 2 configs)

set -e

# Change to project root
cd "$(dirname "$0")/.."

# Default configuration
export EVAL_EXAMPLES="${EVAL_EXAMPLES:-10}"
export EVAL_CONFIGS="${EVAL_CONFIGS:-baseline,with_kg}"

echo "=================================================="
echo "BASELINE EVALUATION FOR HYDE/KG DEVELOPMENT"
echo "=================================================="
echo "Examples: $EVAL_EXAMPLES"
echo "Configs:  $EVAL_CONFIGS"
echo "Start:    $(date)"
echo "=================================================="

# Run evaluation
python scripts/eval_optional_features.py

# Find the latest results file
LATEST=$(ls -t evaluation_results/optional_features_eval_*.json 2>/dev/null | head -1)

if [ -n "$LATEST" ]; then
    echo ""
    echo "=================================================="
    echo "Results saved to: $LATEST"
    echo "=================================================="
    echo ""
    echo "View results:"
    echo "  python scripts/compare_baselines.py $LATEST"
    echo ""
    echo "Compare with previous run:"
    echo "  python scripts/compare_baselines.py $LATEST <previous_results.json>"
fi
