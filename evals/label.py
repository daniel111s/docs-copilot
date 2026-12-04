"""Label the calibration answers by hand: uv run python -m evals.label

Shows one answer at a time on a cleared screen: the sources the answer model was given (cited
ones first), then the question, the reference answer and the answer to grade, just above the
prompt. Asks for two verdicts, using the same
definitions as the judge's rubric (evals/rubrics/answer_v2.yaml):
- faithfulness: is every claim of the answer in the sources?
- correctness: does the answer give every core fact of the reference (the fix, the cause when
  the question asks why)? Missing supporting facts (alternatives, caveats, background) do not
  fail it.

Every label is written to evals/calibration/labels_v1.jsonl as soon as it is given, so a
session can stop (q) and continue later. `--redo K07` labels one answer again; the newest label
counts. The judge's verdicts are never shown, so they cannot sway the person labelling.

The tool writes only what the person types: labels written by a model would make kappa compare
a model with a model.
"""

import argparse
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from evals.calibration_set import (
    ANSWERS_FILE,
    LABELS_FILE,
    CalibrationCase,
    HumanLabel,
    Verdict,
    append_jsonl,
    labels_by_id,
    load_jsonl,
)

RULE = "=" * 100

QUESTIONS = (
    ("faithfulness", "Faithfulness: is every claim in the sources? (p/f, q to stop) "),
    ("correctness", "Correctness: are all core facts of the reference there? (p/f, q to stop) "),
)


class Stop(Exception):
    """The person typed q."""


def render_case(case: CalibrationCase, *, position: int, total: int) -> str:
    """Sources first (long, cited ones first), then the question, the reference and the answer,
    so what is graded stays on screen just above the prompt. Scroll up to check the sources."""
    cited = [source for source in case.sources if source.number in case.cited]
    others = [source for source in case.sources if source.number not in case.cited]
    lines = [RULE, f"{case.id} ({position}/{total}): sources the answer model was given", RULE]
    for source in cited + others:
        mark = " (cited)" if source.number in case.cited else ""
        heading = " > ".join(source.heading_path)
        lines += ["", f"[{source.number}] {heading}{mark}", source.content]
    lines += [
        "",
        RULE,
        f"{case.id} ({position}/{total})",
        RULE,
        f"Question:\n{case.question}",
        "",
        f"Reference answer:\n{case.reference_answer}",
        "",
        f"Answer to grade:\n{case.answer}",
        "",
    ]
    return "\n".join(lines)


def parse_verdict(text: str) -> Verdict | None:
    match text.strip().lower():
        case "p" | "pass":
            return "pass"
        case "f" | "fail":
            return "fail"
        case _:
            return None


def ask_verdict(
    prompt: str,
    ask: Callable[[str], str],
    show: Callable[[str], None],
    draft: Verdict | None = None,
) -> Verdict:
    """Ask until p or f is typed. In a review, Enter keeps the draft verdict."""
    if draft is not None:
        prompt = f"{prompt.rstrip()} [draft: {draft}, Enter keeps it] "
    while True:
        text = ask(prompt)
        if text.strip().lower() == "q":
            raise Stop
        if draft is not None and not text.strip():
            return draft
        verdict = parse_verdict(text)
        if verdict is not None:
            return verdict
        show("Type p or f (or q to stop).")


def label_session(
    cases: Sequence[CalibrationCase],
    *,
    already_labelled: set[str],
    ask: Callable[[str], str],
    show: Callable[[str], None],
    save: Callable[[HumanLabel], None],
    now: Callable[[], str],
    clear: Callable[[], None] = lambda: None,
    drafts: dict[str, HumanLabel] | None = None,
) -> int:
    """Label every case not labelled yet, in order. Returns how many were labelled now.

    With drafts (a review), each question shows the draft verdict and Enter keeps it; the
    person still decides every verdict, so the saved label is theirs (labeller "human") and
    records which draft it reviewed. Input and output are passed in (input() and print() by
    default), so tests can script them.
    """
    to_label = [case for case in cases if case.id not in already_labelled]
    count = 0
    for case in to_label:
        position = [c.id for c in cases].index(case.id) + 1
        clear()
        show(render_case(case, position=position, total=len(cases)))
        draft = drafts.get(case.id) if drafts is not None else None
        draft_verdicts: dict[str, Verdict] | None = None
        if draft is not None:
            draft_verdicts = {"faithfulness": draft.faithfulness, "correctness": draft.correctness}
            if draft.note:
                show(f"Draft note: {draft.note}")
        try:
            verdicts = {
                name: ask_verdict(
                    prompt, ask, show, draft_verdicts[name] if draft_verdicts else None
                )
                for name, prompt in QUESTIONS
            }
        except Stop:
            break
        note = ask(note_prompt(draft)).strip()
        if not note and draft is not None:
            note = draft.note
        save(
            HumanLabel(
                id=case.id,
                faithfulness=verdicts["faithfulness"],
                correctness=verdicts["correctness"],
                note=note,
                labelled_at=now(),
                reviewed_draft=draft_verdicts,
            )
        )
        count += 1
    return count


def note_prompt(draft: HumanLabel | None) -> str:
    if draft is not None and draft.note:
        return "Note (Enter keeps the draft note, or type your own): "
    return "Note (optional, Enter to skip): "


def clear_screen() -> None:
    """ANSI codes: clear the terminal and move the cursor to the top left."""
    print("\033[2J\033[H", end="")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Label the calibration answers by hand.")
    parser.add_argument("--redo", help="label this answer again, e.g. K07")
    parser.add_argument(
        "--review",
        type=Path,
        help="draft labels to review: each draft verdict is shown and Enter keeps it",
    )
    args = parser.parse_args(argv)
    drafts = labels_by_id(load_jsonl(args.review, HumanLabel)) if args.review else None

    cases = load_jsonl(ANSWERS_FILE, CalibrationCase)
    labelled = set(labels_by_id(load_jsonl(LABELS_FILE, HumanLabel)))
    if args.redo is not None:
        cases = [case for case in cases if case.id == args.redo]
        labelled.discard(args.redo)
        if not cases:
            raise SystemExit(f"no answer {args.redo} in {ANSWERS_FILE}")

    count = label_session(
        cases,
        already_labelled=labelled,
        ask=input,
        show=print,
        save=lambda label: append_jsonl(LABELS_FILE, label),
        now=lambda: datetime.now(UTC).isoformat(timespec="seconds"),
        clear=clear_screen,
        drafts=drafts,
    )
    total = len(labels_by_id(load_jsonl(LABELS_FILE, HumanLabel)))
    print(f"Labelled {count} now, {total} in {LABELS_FILE}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
