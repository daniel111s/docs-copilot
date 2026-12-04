"""The judge calibration set: frozen answers, and the human labels for them.

evals/calibration/answers_v1.jsonl holds the answers to grade, one per line, with everything a
judge (or a person) needs to grade them: the question, the reference answer, the service's
answer and the full text of the sources it was given. Stored, not rebuilt, so every judge
version grades exactly the same material.

evals/calibration/labels_v1.jsonl holds the human verdicts, written only by the labelling tool
(evals/label.py) from what the person types. Once committed, both files are frozen.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from docs_copilot.retrieval.vector import RetrievedChunk

ANSWERS_FILE = Path("evals/calibration/answers_v1.jsonl")
LABELS_FILE = Path("evals/calibration/labels_v1.jsonl")
# Labels written by a model at the owner's request, kept apart from the human labels: kappa
# against them compares the judge with another model, not with a person.
MODEL_LABELS_FILE = Path("evals/calibration/labels_v1_claude-opus-5-5.jsonl")

Verdict = Literal["pass", "fail"]


class Source(BaseModel):
    """A chunk exactly as the answer model saw it, numbered as in the prompt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    number: int
    chunk_id: int
    source_path: str
    source_url: str
    heading_path: tuple[str, ...]
    content: str

    def as_chunk(self) -> RetrievedChunk:
        # The score is not part of the prompt, so any value rebuilds the same prompt.
        return RetrievedChunk(
            self.chunk_id, self.source_path, self.source_url, self.heading_path, self.content, 0.0
        )


class CalibrationCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str  # K01, K02, ... in labelling order
    case_id: str  # the golden case
    variant: str  # the retrieval variant that produced the answer
    run_id: str  # the eval run the answer came from
    category: str
    question: str
    reference_answer: str
    answer: str
    cited: list[int]  # source numbers the answer cites
    sources: list[Source]

    def chunks(self) -> list[RetrievedChunk]:
        return [source.as_chunk() for source in sorted(self.sources, key=lambda s: s.number)]


class HumanLabel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    faithfulness: Verdict
    correctness: Verdict
    note: str = ""
    labelled_at: str
    labeller: str = "human"  # who wrote the label: "human", or the model that did
    # In a review (evals.label --review), the draft verdicts the person kept or changed.
    reviewed_draft: dict[str, Verdict] | None = None


def load_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    """Read one model per line. A missing file is an empty list (no labels written yet)."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]


def write_jsonl(path: Path, items: list[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(item.model_dump_json() + "\n" for item in items)
    path.write_text(text, encoding="utf-8")


def append_jsonl(path: Path, item: BaseModel) -> None:
    """Add one line at the end, so a label is saved as soon as it is given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(item.model_dump_json() + "\n")


def labels_by_id(labels: list[HumanLabel]) -> dict[str, HumanLabel]:
    """The last label per answer counts, so a label can be corrected by labelling again."""
    return {label.id: label for label in labels}


def to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)
