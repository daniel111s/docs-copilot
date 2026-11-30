# Where golden_v2.jsonl comes from

`golden_v2.jsonl` exists because the v1 set was too easy for retrieval (see
docs/failure-modes.md, entry 4). These files record how it was made. They are frozen together
with it.

- `gemini_prompt.txt`: the prompt given to Gemini in a fresh chat, without web search and
  without the docs.
- `gemini_output.json`: the 70 questions Gemini returned, unchanged (reformatted as JSON).
  `n` is the question number.
- `dropped.json`: the 17 questions left out in review, each with the reason.

## From the Gemini output to golden_v2.jsonl

1. An independent review checked every question against the corpus with substring and
   heading searches only (no vector search, so the review does not favour one retrieval
   variant).
2. Dropped: duplicates of v1 facts, questions that are half outside the docs, and comparisons
   the docs do not make (`dropped.json`).
3. Relabelled to `not_in_docs`: five questions Gemini thought the docs answer, but whose
   answer is in the How-to Guides or the properties appendix, which are not in the corpus.
4. Reworded so they can be graded: six questions, `author: "gemini_edited"`, with the first
   wording in `original_question`.
5. Added in review: 15 questions (`C01`-`C15`, `author: "claude"`) for small sections inside
   long pages and for identifiers that differ between question and docs. They were written
   with the docs open, like v1, so the report shows their scores separately.
6. Expected sources and answers were drafted by Claude from the section text, each with a
   supporting quote, then checked by two independent reviewers (Claude subagents) against the
   docs. Every finding was confirmed in the section text before it was applied, and the
   project owner approved the result. The second review found that G38 (Jasypt) is answered
   in part by "Encrypting Properties", so it is answerable, not `not_in_docs`. It also removed
   facts the docs do not state and alternative sources that alone do not answer the question.

Case ids: `G<n>` is Gemini question `n`, `C<n>` is a question added in review.
