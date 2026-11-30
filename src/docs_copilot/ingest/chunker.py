"""Heading-aware chunking of one parsed page.

Rules (from CLAUDE.md): 400-800 tokens, about 10% overlap, never split code blocks or tables.

How it works:
1. The page is cut into sections at every heading. Each section remembers its heading path,
   for example ("Externalized Configuration", "Profile Specific Files").
2. Blocks are packed into a chunk one by one until the next block would go over max_tokens.
3. A new top-level section (h2 or the page intro) always starts a new chunk, also when the h2
   has no text of its own and its first text is in a subsection. A smaller section (h3, h4,
   ...) is added to the current chunk while that chunk is still under min_tokens.
4. Headings are written into the text as Markdown heading lines ("## Heading"). Every chunk
   starts with the full heading path of its first section, and every further section in the
   chunk adds the headings the section before it did not have. Only the text is embedded, and
   the heading path of a chunk keeps only the headings shared by all of its sections, so
   without these lines a section could lose its heading completely.
5. When a section continues in a new chunk, its last short paragraphs in the previous chunk are
   repeated at the start of the new one (the overlap). Code and tables are never repeated, and
   the overlap never reaches into an earlier section.

Known exceptions to the 400-800 range, on purpose:
- a single code block or table larger than max_tokens becomes one oversized chunk,
- the last chunk of a top-level section can be smaller than min_tokens.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from docs_copilot.ingest.html_parser import Block, BlockKind, ParsedPage

TokenCounter = Callable[[str], int]

# Only these blocks may be repeated as overlap. Repeating code or tables would waste space.
OVERLAP_KINDS = {BlockKind.PARAGRAPH, BlockKind.LIST, BlockKind.ADMONITION}

BLOCK_SEPARATOR = "\n\n"


def approximate_token_count(text: str) -> int:
    """Rough token count for English text: about 4 characters per token.

    A placeholder until the embedding model, and so its tokenizer, is chosen.
    """
    return round(len(text) / 4)


@dataclass(frozen=True)
class Chunk:
    heading_path: tuple[str, ...]
    position: int  # order of the chunk inside its page, starting at 0
    text: str
    token_count: int


@dataclass
class Section:
    heading_path: tuple[str, ...]
    blocks: list[Block] = field(default_factory=list)


@dataclass(frozen=True)
class Piece:
    """One block inside a chunk that is being built, possibly with heading lines in front."""

    body: str
    kind: BlockKind
    heading_lines: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return BLOCK_SEPARATOR.join([*self.heading_lines, self.body])


def chunk_page(
    page: ParsedPage,
    *,
    min_tokens: int,
    max_tokens: int,
    overlap_ratio: float,
    count_tokens: TokenCounter = approximate_token_count,
) -> list[Chunk]:
    """Split one page into chunks. The same input always gives the same output."""
    overlap_budget = int(max_tokens * overlap_ratio)
    chunks: list[Chunk] = []
    pieces: list[Piece] = []
    paths: list[tuple[str, ...]] = []

    def tokens_of(candidate: list[Piece]) -> int:
        return count_tokens(join_pieces(candidate))

    def flush() -> None:
        if pieces:
            text = join_pieces(pieces)
            chunks.append(Chunk(common_prefix(paths), len(chunks), text, count_tokens(text)))
        pieces.clear()
        paths.clear()

    for section in split_into_sections(page):
        if pieces and (
            top_level_section(section.heading_path) != top_level_section(paths[-1])
            or tokens_of(pieces) >= min_tokens
        ):
            flush()
        section_start = len(pieces)  # where this section's pieces begin in the current chunk

        for index, block in enumerate(section.blocks):
            piece = Piece(block.text, block.kind)
            if index == 0:
                previous_path = paths[-1] if paths else ()
                piece = replace(piece, heading_lines=new_heading_lines(previous_path, section))

            if pieces and tokens_of([*pieces, piece]) > max_tokens:
                # The section continues in a new chunk. The overlap comes only from this
                # section and never includes the first piece of the chunk.
                own_pieces = pieces[max(section_start, 1) :]
                carried = overlap_pieces(own_pieces, overlap_budget, count_tokens)
                flush()
                section_start = 0
                restart = opening_chunk(section, [*carried, piece])
                if tokens_of(restart) > max_tokens:
                    restart = opening_chunk(section, [piece])
                pieces.extend(restart[:-1])
                piece = restart[-1]

            pieces.append(piece)
            paths.append(section.heading_path)

    flush()
    return chunks


def top_level_section(heading_path: tuple[str, ...]) -> tuple[str, ...]:
    """The page title and the h2 heading, e.g. ("Externalized Configuration", "Profiles")."""
    return heading_path[:2]


def split_into_sections(page: ParsedPage) -> list[Section]:
    """Cut the page at every heading. Sections without any content block are dropped,
    because their heading is still part of the heading path of their subsections."""
    sections: list[Section] = []
    path: tuple[str, ...] = ()
    current = Section(heading_path=(page.title,) if page.title else ())
    sections.append(current)

    for block in page.blocks:
        if block.kind is BlockKind.HEADING:
            path = (*path[: block.level - 1], block.text)
            current = Section(heading_path=path)
            sections.append(current)
        else:
            current.blocks.append(block)

    return [section for section in sections if section.blocks]


def new_heading_lines(previous_path: tuple[str, ...], section: Section) -> tuple[str, ...]:
    """Heading lines for the headings of `section` that the previous section did not have.

    With no previous section in the chunk, that is the whole heading path.
    """
    shared = len(common_prefix([previous_path, section.heading_path]))
    return tuple(
        "#" * (depth + 1) + " " + heading
        for depth, heading in enumerate(section.heading_path)
        if depth >= shared
    )


def opening_chunk(section: Section, pieces: list[Piece]) -> list[Piece]:
    """The pieces of a new chunk inside `section`: the full heading path goes in front of the
    first piece, and any heading lines the pieces had before are dropped."""
    headings = new_heading_lines((), section)
    bare = [replace(piece, heading_lines=()) for piece in pieces]
    return [replace(bare[0], heading_lines=headings), *bare[1:]]


def overlap_pieces(pieces: list[Piece], budget: int, count_tokens: TokenCounter) -> list[Piece]:
    """The trailing paragraphs or lists of `pieces` that fit into the overlap budget.

    It stops at the first code block or table.
    """
    carried: list[Piece] = []
    for piece in reversed(pieces):
        if piece.kind not in OVERLAP_KINDS:
            break
        if count_tokens(join_pieces([piece, *carried])) > budget:
            break
        carried.insert(0, piece)
    return carried


def join_pieces(pieces: list[Piece]) -> str:
    return BLOCK_SEPARATOR.join(piece.text for piece in pieces)


def common_prefix(paths: list[tuple[str, ...]]) -> tuple[str, ...]:
    """The longest heading path shared by all sections in a chunk.

    Example: ("Title", "A", "A1") and ("Title", "A", "A2") give ("Title", "A").
    """
    if not paths:
        return ()
    prefix = paths[0]
    for path in paths[1:]:
        length = 0
        while length < min(len(prefix), len(path)) and prefix[length] == path[length]:
            length += 1
        prefix = prefix[:length]
    return prefix
