"""Heading-aware chunking of one parsed page.

Rules (from CLAUDE.md): 400-800 tokens, about 10% overlap, never split code blocks or tables.

How it works:
1. The page is cut into sections at every heading. Each section remembers its heading path,
   for example ("Externalized Configuration", "Profile Specific Files").
2. Blocks are packed into a chunk one by one until the next block would go over max_tokens.
3. A new top-level section (h2 or the page title) always starts a new chunk. A smaller section
   (h3, h4, ...) is added to the current chunk while that chunk is still under min_tokens, with
   its heading written into the text as a Markdown heading line.
4. When a section continues in a new chunk, the last short paragraphs of the previous chunk are
   repeated at the start of the new one (the overlap). Code and tables are never repeated.

Known exceptions to the 400-800 range, on purpose:
- a single code block or table larger than max_tokens becomes one oversized chunk,
- the last chunk of a top-level section can be smaller than min_tokens.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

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
    level: int
    blocks: list[Block] = field(default_factory=list)


@dataclass(frozen=True)
class Piece:
    """One block inside a chunk that is being built, possibly with a heading line in front."""

    text: str
    kind: BlockKind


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
        if pieces and (section.level <= 2 or tokens_of(pieces) >= min_tokens):
            flush()

        for index, block in enumerate(section.blocks):
            opens_section_mid_chunk = index == 0 and bool(pieces)
            text = with_heading(section, block) if opens_section_mid_chunk else block.text
            piece = Piece(text, block.kind)

            if pieces and tokens_of([*pieces, piece]) > max_tokens:
                # The section continues in a new chunk. Overlap only inside one section.
                carried = overlap_pieces(pieces, overlap_budget, count_tokens) if index > 0 else []
                flush()
                piece = Piece(block.text, block.kind)
                if carried and tokens_of([*carried, piece]) <= max_tokens:
                    pieces.extend(carried)
                    paths.append(section.heading_path)

            pieces.append(piece)
            paths.append(section.heading_path)

    flush()
    return chunks


def split_into_sections(page: ParsedPage) -> list[Section]:
    """Cut the page at every heading. Sections without any content block are dropped,
    because their heading is still part of the heading path of their subsections."""
    sections: list[Section] = []
    path: tuple[str, ...] = ()
    current = Section(heading_path=(page.title,) if page.title else (), level=1)
    sections.append(current)

    for block in page.blocks:
        if block.kind is BlockKind.HEADING:
            path = (*path[: block.level - 1], block.text)
            current = Section(heading_path=path, level=block.level)
            sections.append(current)
        else:
            current.blocks.append(block)

    return [section for section in sections if section.blocks]


def with_heading(section: Section, block: Block) -> str:
    """The block text with the section heading in front, as a Markdown heading line."""
    heading_line = "#" * section.level + " " + section.heading_path[-1]
    return heading_line + BLOCK_SEPARATOR + block.text


def overlap_pieces(pieces: list[Piece], budget: int, count_tokens: TokenCounter) -> list[Piece]:
    """The trailing paragraphs or lists that fit into the overlap budget.

    It never takes the whole chunk and stops at the first code block or table.
    """
    carried: list[Piece] = []
    for piece in reversed(pieces[1:]):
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
