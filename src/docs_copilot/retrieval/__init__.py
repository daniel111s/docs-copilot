"""Retrieval: find the chunks most relevant to a question.

Vector search (vector.py), full-text search (fulltext.py) and both merged with RRF (hybrid.py).
The reranker (rerank.py) reorders the top of vector or hybrid search. variants.py picks a
variant by name.
"""
