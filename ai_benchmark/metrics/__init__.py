"""
Metrics module for benchmarking AI agents.

This module provides various metrics to evaluate agent performance:
- BaseMetric: Abstract base class for all metrics
- LLMJudgeMetric: Uses an LLM to judge agent responses against ground truth
- ObservationalMetric: Tracks tokens, cost, time, and execution statistics
- QAFactualityMetric: Measures factuality and completeness using Q&A approach
"""

from ai_benchmark.metrics.base import BaseMetric
from ai_benchmark.metrics.llmjudge import LLMJudgeMetric
from ai_benchmark.metrics.observational import ObservationalMetric
from ai_benchmark.metrics.qa_factuality import QAFactualityMetric

from ai_benchmark.metrics.embeddings import EmbeddingSimilarity

__all__ = [
    "BaseMetric",
    "LLMJudgeMetric",
    "ObservationalMetric",
    "QAFactualityMetric",
    "EmbeddingSimilarity",
]
