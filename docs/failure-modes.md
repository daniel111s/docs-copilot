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

## 3. The chunker dropped section headings (DC-7)

**Symptom:** three golden cases pointed at sections that no chunk matched, although the
sections were in the database: `actuator/metrics.html > Prometheus`,
`features/external-config.html > Profile Specific Files` and
`data/sql.html > Supported Connection Pools`. Their recall would have been 0 for every
retrieval variant.

**How it was found:** a review of the draft golden set counted, for each expected source, how
many ingested chunks match it. The chunk that starts with "Prometheus expects to scrape..."
had the heading path `Metrics > Supported Monitoring Systems` and no "Prometheus" heading at all.

**Cause:** a chunk's heading path keeps only the headings shared by all its sections. A small
section (h3, h4) that opened a fresh chunk got no heading line in the text, because heading
lines were written only for sections that started in the middle of a chunk. When a sibling
section was then added to the same chunk, the heading path was cut to the parent and the
section's own heading disappeared from the chunk completely. 427 of 510 chunks with
position > 0 did not start with a heading line. Only the chunk text is embedded, so the
heading was also missing from the vectors and from what the LLM sees as context.

A second form of the same bug: an h2 with no text of its own (its first text is in an h3) did
not start a new chunk, because the chunker decided by the level of the section with text. Four
chunks spanned two h2 sections, for example `OAuth2 > Authorization Server` and
`SAML 2.0 > Build Configuration` on `web/spring-security.html`; their heading path was cut to the
page title and "SAML 2.0" was not written anywhere.

**Fix:** a chunk never spans two top-level sections: the chunker compares the h2 ancestor, not
the level. Every chunk starts with the full heading path of its first section as Markdown
heading lines (`# Spring Security`, `## SAML 2.0`, `### Build Configuration`), and every
further section in the chunk adds the headings the previous section did not have. The overlap
now comes only from the current section, so the repeated headings never label text from an
earlier section. The page title is now in every chunk, so as an expected source in the golden
set it means only the page intro (chunks whose heading path is the title alone).

**Guard:** `test_every_chunk_starts_with_the_full_heading_path_of_its_first_section`,
`test_a_chunk_never_spans_two_top_level_sections`,
`test_a_section_joining_a_chunk_writes_every_heading_the_chunk_does_not_have_yet` and
`test_a_section_that_opens_a_chunk_keeps_its_heading_when_a_sibling_joins` in
`tests/test_chunker.py`, and `check_golden --db`, which fails when an expected source matches
no ingested chunk.

## 4. The golden set was too easy for retrieval (DC-8)

**Symptom:** the first retrieval eval gave the plain vector variant recall@5 1.000 and MRR
0.938 on the 45 answerable questions of `golden.jsonl`. 41 questions had the expected source at
rank 1, the other four at rank 3 or 5. A metric at its ceiling cannot show that hybrid search or
a reranker is better, so the planned comparison would have measured nothing.

**How it was found:** the result looked too good, so it was checked before being trusted. A
random retriever is the control: a question has a median of 1 matching chunk out of 518, so
picking 5 chunks at random finds it with probability about 0.016. The scoring code was right;
the questions were too easy.

**Cause:** the questions were written with the docs open, by the same model that drafted the
expected sources. They reuse the words of the headings and of the text they point at (54% of
question words appear in the headings), and most ask about a section whose topic has only one
place in the corpus. Real users describe a symptom in their own words, use an old property
name or ask about a small section inside a long page.

**Fix:** a second golden set, `golden_v2.jsonl`. The questions were written by another model
(Gemini) from a prompt that described the corpus but did not include the docs, then reviewed:
duplicates of v1 and questions that cannot be graded were dropped, questions the reference docs
do not answer (how-to guides, the properties appendix) became `not_in_docs`, and 15 questions
were added for small sections in long pages. Every case records its `author`, `style` and
whether it is `messy`, so the report can show if the added questions are easier. v1 stays as a
regression set. The prompt and the raw Gemini output are kept in `evals/golden/v2_source/`.

**Guard:** the eval report shows scores per question style and per author, and the random
control above is the check to repeat whenever a metric is at its ceiling. The limit of a set
this size stays: with about 55 answerable questions, only a recall difference of about 0.10 or
more between two variants can be told apart from noise.

## 5. Hybrid retrieval with plain RRF ranked worse than vector alone (DC-10)

**Symptom:** the first `hybrid` run (vector + full-text, RRF k=60, 50 candidates each) scored
below `vector` on both golden sets:

| golden set | variant | recall@5 | MRR |
|---|---|---|---|
| v1 (45 questions) | vector | 1.000 | 0.938 |
| v1 | hybrid | 0.933 | 0.849 |
| v2 (57 questions) | vector | 0.947 | 0.786 |
| v2 | hybrid | 0.895 | 0.753 |

On v2, 13 questions improved and 13 got worse. Better: G66 (rank 5 -> 1), G01 (5 -> 2),
G46 (5 -> 2), G49 (8 -> 4), G24 (not in the top 10 -> 10), mostly symptom questions. Worse:
G42 (1 -> not in the top 10), G53 (2 -> none), G04 (2 -> none), G38 (1 -> 5), G12 (1 -> 4) and
eight smaller drops. On v1, 2 improved and 8 got worse; g022 and g038 fell from rank 1 out of
the top 10.

**How it was found:** the per-question comparison of `evals/reports/retrieval_hybrid*.json`
with the vector reports.

**Cause:** the full-text query joins the question's words with OR, so it matches 450-500 of the
518 chunks for a typical question. The full-text list is then a weak ranking of nearly the
whole corpus, not a filter: the chunks that vector search ranks first sat at full-text ranks
176 (g022), 119 (g038), 313 (G53) and 103 (G42). Outside the 50 full-text candidates they get
one RRF vote (1/61), while chunks that are mediocre in both lists get two and push them down.
Plain RRF weighs both lists the same, although full-text alone is much weaker (v2 MRR 0.596
against 0.786 for vector).

**Fix:** none yet; the default variant stays `vector`, so answers are unchanged. Tuning RRF
weights, the number of full-text candidates or the query on the same 45 + 57 questions would
partly fit the golden sets, so it is a separate task with the protocol fixed in advance: tune
on v1, check on v2. Before that, the next step measures recall of the candidate pool
(top 20-50): for `hybrid_rerank` a reranker orders the candidates, so hybrid may help there
even though it hurts the top 5.

**Guard:** both hybrid reports are committed, so any change to hybrid is compared per question
with this run.

**Update (DC-11):** the candidate pool was measured. Vector has every v2 expected source in its
top 20, hybrid in its top 50, so hybrid adds nothing measurable to the pool a reranker would get
(docs/decisions.md, "Candidate pool for the reranker").

## 6. The judge failed correct answers (DC-14, DC-17)

**Symptom:** the first answer evals gave correctness 0.281 for `vector`, although reading the
answers showed most of them were right.

**How it was found:** a second model went through all 32 correctness fails of that run. Only 3
really missed the fix; 21 gave the fix but left out an alternative, a caveat or background,
and the judge often called the omission minor and failed the answer anyway.

**Cause:** rubric `answer_v1` made every fact of the reference answer required.

**Fix:** rubric `answer_v2` splits the reference into core facts (the fix, the cause when the
question asks why) and supporting facts, and fails only a missing or wrong core fact.
Correctness for the same answers rose to 0.684.

**Guard:** calibration against 50 human-reviewed labels (`evals/calibrate.py`). Cohen's kappa
for correctness rose from 0.14 [0.05, 0.28] with `answer_v1` to 0.60 [0.29, 0.86] with
`answer_v2`, and the judge model was then chosen by the same measurement (Qwen, 0.78). A judge
is trusted only after it agrees with people on labelled answers.

## 7. A correct refusal was counted as an answer (DC-20, DC-21)

**Symptom:** with the candidate prompt `answer_v2`, refusal fell from 1.000 to 0.818: two
questions the docs do not answer (G51 Spring Cloud Gateway, G70 Resilience4j) counted as
answered.

**How it was found:** reading the two answers behind the drop. The model did refuse, with the
exact not-found sentence, and then added "The provided sources do not mention ...".

**Cause:** `parse_answer` recognised a refusal only when the whole answer was that sentence.
The new prompt's rule to say what the sources do not cover leaked into refusals.

**Fix:** a refusal is now an answer that starts with the not-found sentence and cites nothing.
One that goes on to cite sources states facts from them, so it stays an answer and its
citations are checked. `answer_v2` was still rejected, because its faithfulness fell below
the rule fixed before the runs.

**Guard:** `test_not_found_sentence_followed_by_an_explanation_without_citations_is_a_refusal`
and `test_not_found_sentence_followed_by_cited_claims_is_an_answer` in
`tests/test_prompt_and_citations.py`.

## 8. One empty judge reply hid the eval gate's result (DC-22)

**Symptom:** the first run of the broken-prompt demo in CI failed before the gate: no
thresholds and no list of worse questions in the job summary.

**How it was found:** the job log ended with `EmptyCompletionError` from the judge.

**Cause:** grading one of the long, unsourced answers, the judge model used its whole output
budget on reasoning and returned no text. `calibrate` already counted such a reply as a judge
error, but the answer evals did not, so one bad reply stopped the whole run.

**Fix:** `Judge.grade` turns an empty reply into a judge error for both callers. A judge error
stays in the report, is counted and is left out of the average.

**Guard:** a test in `tests/test_judge.py` for an empty judge reply. The demo's second run reached the gate and
failed it on faithfulness 0.353 and refusal 0.364.

## 9. A check script deleted the production chunks (DC-24)

**Symptom:** after a check meant to prove that the service's database role cannot delete
rows, the `chunks` table in Neon was empty.

**How it was found:** the check printed "delete was allowed" and a count of 0, and the
`current_user` it printed was the owner role, not the read-only one.

**Cause:** the script was run with the owner's URL instead of the read-only role's, and it ran
the `DELETE` inside psycopg's `with connect()` block, expecting a rollback at the end. psycopg 3
commits when that block ends without an exception.

**Fix:** a second ingest without `--reset`. All 518 embeddings came from the cache, so it cost
nothing and took seconds.

**Guard:** checks against a real database must be unable to change data: they use
`autocommit=True` with `transaction(force_rollback=True)`, a `WHERE false` on any write, and
stop unless `current_user` is the expected role. The service itself connects with a role that
has only `SELECT` on `chunks` (`docs/deploy.md`).
