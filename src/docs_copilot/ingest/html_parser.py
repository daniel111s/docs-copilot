"""Turn one rendered docs page (Antora HTML) into an ordered list of text blocks.

A block is the smallest unit the chunker may move around: a heading, a paragraph, a list,
a code block, a table or an admonition (NOTE, TIP, ...). Code blocks and tables are single
blocks, so the chunker can never cut them in half.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum

from bs4 import BeautifulSoup, Tag


class BlockKind(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    CODE = "code"
    TABLE = "table"
    ADMONITION = "admonition"


@dataclass(frozen=True)
class Block:
    kind: BlockKind
    text: str
    level: int = 0  # only used for headings: 1 for the page title, 2 for h2, ...


@dataclass(frozen=True)
class ParsedPage:
    title: str
    blocks: list[Block]


HEADING_LEVELS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

# Page furniture inside the article: breadcrumbs, the "use the latest version" banner and the
# list of tab names (the tab contents are handled as one block).
SKIPPED_CLASSES = {"breadcrumbs-container", "latest", "tablist"}

ADMONITION_LABELS = ("note", "tip", "important", "warning", "caution")

# The "Edit this Page" link points at the git tag the page was built from.
SOURCE_VERSION_PATTERN = re.compile(
    r"github\.com/spring-projects/spring-boot/blob/(v\d+\.\d+\.\d+)/"
)


def parse_page(html: str) -> ParsedPage:
    """Parse one docs page. Raises ValueError if the page has no documentation article."""
    # NUL characters carry no meaning in HTML, and Postgres rejects them in text columns.
    # Two pages (logging, spring-application) have them inside pasted console output.
    soup = BeautifulSoup(html.replace("\x00", ""), "html.parser")
    article = soup.find("article", class_="doc")
    if not isinstance(article, Tag):
        raise ValueError('page has no <article class="doc"> element')

    blocks = [block for block in blocks_in(article) if block.text]
    title = next((b.text for b in blocks if b.kind is BlockKind.HEADING and b.level == 1), "")
    return ParsedPage(title=title, blocks=blocks)


def find_source_version(html: str) -> str | None:
    """Return the git tag the page was built from, for example 'v3.5.16', or None."""
    match = SOURCE_VERSION_PATTERN.search(html)
    return match.group(1) if match else None


def blocks_in(element: Tag) -> Iterator[Block]:
    """Walk the children in document order. A recognised block is emitted whole, without
    looking inside it. Anything else (section wrappers, plain divs) is searched recursively."""
    for child in element.children:
        if not isinstance(child, Tag):
            continue
        classes = set(child.get_attribute_list("class"))
        if classes & SKIPPED_CLASSES:
            continue
        block = to_block(child, classes)
        if block is not None:
            yield block
        else:
            yield from blocks_in(child)


def to_block(tag: Tag, classes: set[str]) -> Block | None:
    """Return the block this element represents, or None if it is only a container."""
    if tag.name in HEADING_LEVELS:
        return Block(BlockKind.HEADING, normalize(tag.get_text()), HEADING_LEVELS[tag.name])
    if "tabs" in classes:
        return Block(BlockKind.CODE, tabs_text(tag))
    if classes & {"listingblock", "literalblock"}:
        return Block(BlockKind.CODE, code_text(tag))
    if "admonitionblock" in classes:
        return Block(BlockKind.ADMONITION, admonition_text(tag, classes))
    if tag.name == "table":
        return Block(BlockKind.TABLE, table_text(tag))
    if classes & {"ulist", "olist", "colist", "dlist"}:
        return Block(BlockKind.LIST, list_text(tag))
    if "paragraph" in classes:
        return Block(BlockKind.PARAGRAPH, normalize(tag.get_text()))
    return None


def normalize(text: str) -> str:
    """Collapse every run of whitespace (spaces, newlines, tabs) into one space."""
    return " ".join(text.split())


def code_text(block: Tag) -> str:
    """The code exactly as written (indentation and blank lines kept), in a Markdown fence."""
    pre = block.find("pre")
    if not isinstance(pre, Tag):
        return ""
    code = pre.find("code")
    language = code.get("data-lang") if isinstance(code, Tag) else None
    fence_language = language if isinstance(language, str) else ""
    return f"```{fence_language}\n{pre.get_text().strip(chr(10))}\n```"


def tabs_text(tabs: Tag) -> str:
    """All tab panels (Java/Kotlin, Properties/YAML) as one text, each with its tab name."""
    parts = []
    for panel in tabs.find_all("div", class_="tabpanel"):
        if not isinstance(panel, Tag):
            continue
        label_id = panel.get("aria-labelledby")
        label_tag = tabs.find(id=label_id) if isinstance(label_id, str) else None
        label = normalize(label_tag.get_text()) if isinstance(label_tag, Tag) else ""
        body = "\n".join(block.text for block in blocks_in(panel) if block.text)
        parts.append(f"{label}:\n{body}" if label else body)
    return "\n\n".join(parts)


def admonition_text(block: Tag, classes: set[str]) -> str:
    """'NOTE: text'. Antora renders admonitions as a small table, so this runs before tables."""
    label = next((name.upper() for name in ADMONITION_LABELS if name in classes), "NOTE")
    content = block.find("td", class_="content")
    text = normalize(content.get_text()) if isinstance(content, Tag) else ""
    return f"{label}: {text}"


def table_text(table: Tag) -> str:
    """Caption on the first line, then one line per row with cells joined by ' | '."""
    lines = []
    caption = table.find("caption")
    if isinstance(caption, Tag):
        lines.append(normalize(caption.get_text()))
    for row in table.find_all("tr"):
        if not isinstance(row, Tag):
            continue
        cells = [normalize(cell.get_text()) for cell in row.find_all(["th", "td"])]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def list_text(block: Tag) -> str:
    """One line per item: '- item' for bullets, '1. item' for numbered, 'term: text' for
    definition lists. A nested list stays inside the text of its parent item."""
    definition_list = block.find("dl")
    if isinstance(definition_list, Tag):
        terms = definition_list.find_all("dt", recursive=False)
        descriptions = definition_list.find_all("dd", recursive=False)
        return "\n".join(
            f"{normalize(term.get_text())}: {normalize(description.get_text())}"
            for term, description in zip(terms, descriptions, strict=False)
        )

    list_tag = block.find(["ul", "ol"])
    if not isinstance(list_tag, Tag):
        return normalize(block.get_text())
    items = [normalize(item.get_text()) for item in list_tag.find_all("li", recursive=False)]
    if list_tag.name == "ol":
        return "\n".join(f"{number}. {item}" for number, item in enumerate(items, start=1))
    return "\n".join(f"- {item}" for item in items)
