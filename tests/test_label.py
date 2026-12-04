"""The labelling tool with scripted input: what it shows, what it saves, how it resumes."""

from collections.abc import Callable

from evals.calibration_set import CalibrationCase, HumanLabel, Source
from evals.label import label_session, parse_verdict, render_case


def case(case_id: str = "K01") -> CalibrationCase:
    sources = [
        Source(
            number=number,
            chunk_id=100 + number,
            source_path="web/servlet.html",
            source_url="https://docs.spring.io/x",
            heading_path=("Servlet", heading),
            content=text,
        )
        for number, heading, text in [
            (1, "Address", "Set server.address."),
            (2, "Port", "Set server.port."),
        ]
    ]
    return CalibrationCase(
        id=case_id,
        case_id="G07",
        variant="vector",
        run_id="r1",
        category="property",
        question="How do I change the port?",
        reference_answer="Set server.port.",
        answer="Set server.port [2].",
        cited=[2],
        sources=sources,
    )


def scripted(*answers: str) -> Callable[[str], str]:
    queue = list(answers)

    def ask(prompt: str) -> str:
        return queue.pop(0)

    return ask


def test_a_case_shows_everything_to_grade_with_cited_sources_first() -> None:
    text = render_case(case(), position=3, total=50)

    assert "K01 (3/50)" in text
    assert "How do I change the port?" in text
    assert "Reference answer:\nSet server.port." in text
    assert "Answer to grade:\nSet server.port [2]." in text
    assert text.index("[2] Servlet > Port (cited)") < text.index("[1] Servlet > Address")
    assert "vector" not in text  # nothing that hints at how the answer was made or judged


def test_the_answer_to_grade_is_shown_last_just_above_the_prompt() -> None:
    text = render_case(case(), position=3, total=50)

    # Sources are long: they come first, and what is graded stays on screen by the prompt.
    assert text.index("[1] Servlet > Address") < text.index("Question:")
    assert text.index("Question:") < text.index("Reference answer:")
    assert text.index("Reference answer:") < text.index("Answer to grade:")
    assert text.rstrip().endswith("Set server.port [2].")


def test_verdicts_accept_short_and_long_forms() -> None:
    assert [parse_verdict(text) for text in ("p", "PASS", " f ", "fail", "x", "")] == [
        "pass",
        "pass",
        "fail",
        "fail",
        None,
        None,
    ]


def test_each_label_is_saved_as_it_is_given() -> None:
    saved: list[HumanLabel] = []

    count = label_session(
        [case("K01"), case("K02")],
        already_labelled=set(),
        ask=scripted("p", "f", "misses the default", "f", "p", ""),
        show=lambda text: None,
        save=saved.append,
        now=lambda: "2026-12-04T16:00:00+00:00",
    )

    assert count == 2
    assert [(s.id, s.faithfulness, s.correctness, s.note) for s in saved] == [
        ("K01", "pass", "fail", "misses the default"),
        ("K02", "fail", "pass", ""),
    ]


def test_a_wrong_key_asks_again() -> None:
    saved: list[HumanLabel] = []
    shown: list[str] = []

    label_session(
        [case()],
        already_labelled=set(),
        ask=scripted("y", "p", "p", ""),
        show=shown.append,
        save=saved.append,
        now=lambda: "t",
    )

    assert saved[0].faithfulness == "pass"
    assert any("p or f" in text for text in shown)


def test_q_stops_without_saving_the_unfinished_case() -> None:
    saved: list[HumanLabel] = []

    count = label_session(
        [case("K01"), case("K02")],
        already_labelled=set(),
        ask=scripted("p", "p", "", "p", "q"),
        show=lambda text: None,
        save=saved.append,
        now=lambda: "t",
    )

    assert count == 1
    assert [label.id for label in saved] == ["K01"]


def test_labelled_cases_are_skipped_so_a_session_can_resume() -> None:
    saved: list[HumanLabel] = []

    label_session(
        [case("K01"), case("K02")],
        already_labelled={"K01"},
        ask=scripted("f", "f", ""),
        show=lambda text: None,
        save=saved.append,
        now=lambda: "t",
    )

    assert [label.id for label in saved] == ["K02"]


def draft(case_id: str, faithfulness: str, correctness: str, note: str) -> HumanLabel:
    return HumanLabel.model_validate(
        {
            "id": case_id,
            "faithfulness": faithfulness,
            "correctness": correctness,
            "note": note,
            "labelled_at": "t0",
            "labeller": "claude-opus-5-5",
        }
    )


def test_in_review_the_draft_is_shown_and_enter_keeps_it() -> None:
    saved: list[HumanLabel] = []
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return ""  # Enter on every question

    label_session(
        [case("K01")],
        already_labelled=set(),
        ask=ask,
        show=lambda text: None,
        save=saved.append,
        now=lambda: "t1",
        drafts={"K01": draft("K01", "pass", "fail", "misses the default")},
    )

    assert "[draft: pass, Enter keeps it]" in prompts[0]
    assert "[draft: fail, Enter keeps it]" in prompts[1]
    [label] = saved
    assert (label.faithfulness, label.correctness, label.note) == (
        "pass",
        "fail",
        "misses the default",
    )
    assert label.labeller == "human"  # the person decided, keeping the draft or not
    assert label.reviewed_draft == {"faithfulness": "pass", "correctness": "fail"}


def test_in_review_a_typed_verdict_and_note_replace_the_draft() -> None:
    saved: list[HumanLabel] = []

    label_session(
        [case("K01")],
        already_labelled=set(),
        ask=scripted("", "p", "the missing part is only background"),
        show=lambda text: None,
        save=saved.append,
        now=lambda: "t1",
        drafts={"K01": draft("K01", "pass", "fail", "misses the default")},
    )

    [label] = saved
    assert (label.faithfulness, label.correctness) == ("pass", "pass")
    assert label.note == "the missing part is only background"


def test_without_a_draft_enter_is_not_a_verdict() -> None:
    saved: list[HumanLabel] = []

    label_session(
        [case("K01")],
        already_labelled=set(),
        ask=scripted("", "f", "p", ""),
        show=lambda text: None,
        save=saved.append,
        now=lambda: "t",
    )

    assert saved[0].faithfulness == "fail"
    assert saved[0].reviewed_draft is None
