# Failure modes

Real failures found while building and running docs-copilot: what broke, how it was found,
the cause, the fix, and what now guards against it.

## 1. NUL characters in the docs broke ingestion (DC-3)

**Symptom:** the first ingestion run over the full corpus stopped with
`psycopg.DataError: PostgreSQL text fields cannot contain NUL (0x00) bytes`.

**How it was found:** running the real pipeline on all 83 pages. The unit tests used small
hand-written HTML and could not show it.

**Cause:** two pages (`features/logging.html`, `features/spring-application.html`) contain
112 NUL characters inside pasted console output, between these two log lines:

```
... Started MyApplication in 7.226 seconds (process running for 8.13)
<112 x NUL>
... Commencing graceful shutdown ...
```

The text comes from the Spring Boot docs themselves, not from the download.

**Fix:** the HTML parser removes NUL characters before parsing. They carry no meaning in HTML.

**Guard:** `test_nul_characters_are_removed_because_postgres_rejects_them` in
`tests/test_html_parser.py`.

**What went right:** the chunks are written in one transaction, so the failed run left the
previous index untouched instead of half of a new one.

## 2. Vector search ranked the wrong "port" first (DC-5)

**Symptom:** for "How do I change the server port?" the top vector result was
`actuator/monitoring.html > Customizing the Management Server Port` (similarity 0.602), which is
about the separate Actuator port. The chunk that shows `server.port` for the application,
`web/servlet.html > Customizing Embedded Servlet Containers`, was only fifth (0.543).

**How it was found:** a manual check of the first real retrieval results, before any LLM was
involved.

**Cause:** embeddings compare meaning, not exact words. "Management server port" is
semantically almost the same as "server port", so it wins even though the property name differs.
`server.port` itself appears in 11 chunks. A second cause is the corpus scope: the classic
"Change the HTTP Port" page lives in the how-to guides (`/how-to/...`), which are not part of
the reference documentation this project downloads.

**Fix (planned):** hybrid search (full-text on `content_tsv` + RRF) should rank the exact term
`server.port` higher; a reranker is the next step after that. Adding the how-to guides would
change the corpus defined in SCOPE.md, so it is a separate decision, best made after the first
evals show how often such questions fail.

**Guard:** this question goes into the evaluation, so the vector and hybrid variants can be
compared on it with numbers.
