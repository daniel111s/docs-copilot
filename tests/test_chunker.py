"""Chunker tests. Tokens are counted as words here, so the expected sizes are easy to check."""

from docs_copilot.ingest.chunker import Chunk, approximate_token_count, chunk_page
from docs_copilot.ingest.html_parser import Block, BlockKind, ParsedPage


def count_words(text: str) -> int:
    return len(text.split())


def heading(level: int, text: str) -> Block:
    return Block(BlockKind.HEADING, text, level)


def paragraph(words: int, word: str = "word") -> Block:
    return Block(BlockKind.PARAGRAPH, " ".join([word] * words))


def code(words: int) -> Block:
    return Block(BlockKind.CODE, "```\n" + " ".join(["code"] * words) + "\n```")


def chunks_of(*blocks: Block, overlap_ratio: float = 0.0) -> list[Chunk]:
    page = ParsedPage(title="Title", blocks=[heading(1, "Title"), *blocks])
    return chunk_page(
        page, min_tokens=10, max_tokens=20, overlap_ratio=overlap_ratio, count_tokens=count_words
    )


def test_each_top_level_section_starts_a_new_chunk_with_its_heading_path() -> None:
    chunks = chunks_of(heading(2, "A"), paragraph(3), heading(2, "B"), paragraph(3))

    assert [chunk.heading_path for chunk in chunks] == [("Title", "A"), ("Title", "B")]


def test_small_subsections_are_merged_and_keep_their_headings_in_the_text() -> None:
    chunks = chunks_of(
        heading(2, "A"),
        heading(3, "A1"),
        paragraph(3, "alpha"),
        heading(3, "A2"),
        paragraph(3, "beta"),
    )

    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Title", "A")
    assert "### A2" in chunks[0].text
    assert "alpha" in chunks[0].text and "beta" in chunks[0].text


def test_a_long_section_is_split_into_chunks_within_the_size_limit() -> None:
    chunks = chunks_of(heading(2, "A"), *[paragraph(6, f"p{i}") for i in range(6)])

    assert len(chunks) > 1
    assert all(chunk.token_count <= 20 for chunk in chunks)
    assert all(chunk.heading_path == ("Title", "A") for chunk in chunks)


def test_a_code_block_larger_than_the_limit_stays_whole() -> None:
    big = code(30)

    chunks = chunks_of(heading(2, "A"), paragraph(5), big, paragraph(5))

    assert sum(big.text in chunk.text for chunk in chunks) == 1
    # Alone in its chunk, only with the heading lines of its section in front.
    assert any(chunk.text == "# Title\n\n## A\n\n" + big.text for chunk in chunks)


def test_every_code_block_and_table_appears_whole_in_some_chunk() -> None:
    table = Block(BlockKind.TABLE, "Name | Value\na | 1\nb | 2")
    blocks = [heading(2, "A"), paragraph(8), code(7), paragraph(8), table, code(12), paragraph(4)]

    chunks = chunks_of(*blocks)

    for block in blocks:
        if block.kind in (BlockKind.CODE, BlockKind.TABLE):
            assert any(block.text in chunk.text for chunk in chunks)


def test_split_inside_a_section_repeats_the_last_short_paragraph_as_overlap() -> None:
    chunks = chunks_of(
        heading(2, "A"),
        paragraph(9, "first"),
        paragraph(4, "bridge"),
        paragraph(9, "second"),
        overlap_ratio=0.25,  # up to 5 words of overlap with max_tokens=20
    )

    assert len(chunks) == 2
    assert chunks[0].text.endswith("bridge")
    assert chunks[1].text.startswith("# Title\n\n## A\n\nbridge")


def test_no_overlap_across_sections_and_code_is_never_repeated() -> None:
    chunks = chunks_of(
        heading(2, "A"),
        paragraph(9),
        code(4),
        paragraph(9, "next"),
        heading(2, "B"),
        paragraph(3, "fresh"),
        overlap_ratio=0.25,
    )

    assert chunks[-1].text.startswith("# Title\n\n## B\n\nfresh")
    assert "```" not in chunks[1].text


def test_positions_are_sequential_and_output_is_deterministic() -> None:
    blocks = [heading(2, "A"), *[paragraph(7, f"p{i}") for i in range(5)]]

    first = chunks_of(*blocks, overlap_ratio=0.1)
    second = chunks_of(*blocks, overlap_ratio=0.1)

    assert [chunk.position for chunk in first] == list(range(len(first)))
    assert first == second


def test_every_chunk_starts_with_the_full_heading_path_of_its_first_section() -> None:
    # Only the chunk text is embedded, not the heading path, so the headings must be in the text.
    chunks = chunks_of(
        heading(2, "A"), *[paragraph(7, f"p{i}") for i in range(4)], heading(2, "B"), paragraph(3)
    )

    assert len(chunks) > 2
    assert all(chunk.text.startswith("# Title\n\n## A\n\n") for chunk in chunks[:-1])
    assert chunks[-1].text.startswith("# Title\n\n## B\n\n")


def test_a_chunk_never_spans_two_top_level_sections() -> None:
    # B has no text of its own, only a subsection. It must still start a new chunk, or the
    # heading path is cut to the title and B is lost.
    chunks = chunks_of(
        heading(2, "A"),
        heading(3, "A1"),
        paragraph(3, "alpha"),
        heading(2, "B"),
        heading(3, "B1"),
        paragraph(3, "beta"),
    )

    assert [chunk.heading_path for chunk in chunks] == [("Title", "A", "A1"), ("Title", "B", "B1")]
    assert chunks[1].text.startswith("# Title\n\n## B\n\n### B1\n\nbeta")


def test_a_section_joining_a_chunk_writes_every_heading_the_chunk_does_not_have_yet() -> None:
    # A2 has no text of its own, so x is its first section with text. Both headings are new.
    chunks = chunks_of(
        heading(2, "A"),
        heading(3, "A1"),
        paragraph(2, "alpha"),
        heading(3, "A2"),
        heading(4, "x"),
        paragraph(2, "beta"),
    )

    assert len(chunks) == 1
    assert "### A2\n\n#### x\n\nbeta" in chunks[0].text


def test_a_section_that_opens_a_chunk_keeps_its_heading_when_a_sibling_joins() -> None:
    # A1 starts a fresh chunk and A2 joins it, so the heading path is cut to the common
    # ("Title", "A"). The text must still name A1, or A1 is lost from the chunk.
    chunks = chunks_of(
        heading(2, "A"),
        paragraph(12),
        heading(3, "A1"),
        paragraph(3, "alpha"),
        heading(3, "A2"),
        paragraph(3, "beta"),
    )

    assert len(chunks) == 2
    assert chunks[1].heading_path == ("Title", "A")
    assert chunks[1].text.startswith("# Title\n\n## A\n\n### A1\n\nalpha")
    assert "### A2\n\nbeta" in chunks[1].text


def test_overlap_never_carries_text_from_a_previous_section() -> None:
    chunks = chunks_of(
        heading(2, "A"),
        heading(3, "A1"),
        paragraph(2, "first"),
        paragraph(1, "old"),
        heading(3, "A2"),
        paragraph(1, "own"),
        paragraph(9, "long"),
        overlap_ratio=0.5,  # up to 10 words: "old" and A2 together would fit
    )

    assert len(chunks) == 2
    assert "old" not in chunks[1].text
    assert chunks[1].text.startswith("# Title\n\n## A\n\n### A2\n\nown")


def test_page_with_only_a_title_has_no_chunks() -> None:
    assert chunks_of() == []


def test_approximate_token_count_uses_four_characters_per_token() -> None:
    assert approximate_token_count("abcd" * 10) == 10
    assert approximate_token_count("") == 0
