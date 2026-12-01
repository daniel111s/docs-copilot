"""Which variants rerank. The retrieval itself is tested on Postgres in test_hybrid.py."""

import pytest

from docs_copilot.config import RetrievalVariant
from docs_copilot.retrieval.variants import uses_reranker


@pytest.mark.parametrize(
    ("variant", "expected"),
    [("vector", False), ("hybrid", False), ("vector_rerank", True), ("hybrid_rerank", True)],
)
def test_only_the_rerank_variants_use_the_reranker(
    variant: RetrievalVariant, expected: bool
) -> None:
    assert uses_reranker(variant) is expected
