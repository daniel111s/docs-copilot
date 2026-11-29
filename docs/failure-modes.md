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
