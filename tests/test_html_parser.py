"""Parser tests on small hand-written HTML that mirrors the structure of the Antora pages."""

import pytest

from docs_copilot.ingest.html_parser import Block, BlockKind, find_source_version, parse_page


def page(body: str, *, edit_link: str = "") -> str:
    return f"""
    <html><body>
      <nav class="nav-menu"><ul><li>Navigation must be ignored</li></ul></nav>
      <div class="toolbar">{edit_link}</div>
      <article class="doc">
        <div class="breadcrumbs-container"><ul><li>Reference</li></ul></div>
        <div class="admonitionblock important latest"><table><tbody><tr>
          <td class="icon"></td>
          <td class="content"><div class="paragraph"><p>For the latest stable version,
            please use Spring Boot 4.2.0!</p></div></td>
        </tr></tbody></table></div>
        <h1 class="page">Externalized Configuration</h1>
        {body}
      </article>
      <footer>Footer must be ignored</footer>
    </body></html>
    """


def kinds(blocks: list[Block]) -> list[BlockKind]:
    return [block.kind for block in blocks]


def test_title_and_section_headings_keep_their_levels() -> None:
    html = page("""
        <div class="sect1"><h2 id="a">Accessing Command Line Properties</h2>
          <div class="sectionbody">
            <div class="sect2"><h3 id="b">Optional Locations</h3></div>
          </div>
        </div>
    """)

    headings = [b for b in parse_page(html).blocks if b.kind is BlockKind.HEADING]

    assert [(h.level, h.text) for h in headings] == [
        (1, "Externalized Configuration"),
        (2, "Accessing Command Line Properties"),
        (3, "Optional Locations"),
    ]


def test_title_is_the_page_heading() -> None:
    assert parse_page(page("")).title == "Externalized Configuration"


def test_navigation_breadcrumbs_banner_and_footer_are_skipped() -> None:
    text = " ".join(block.text for block in parse_page(page("")).blocks)

    assert "Navigation" not in text
    assert "Reference" not in text
    assert "latest stable version" not in text
    assert "Footer" not in text


def test_paragraph_whitespace_is_normalized() -> None:
    html = page('<div class="paragraph"><p>Spring Boot lets you\n   externalize  config.</p></div>')

    blocks = parse_page(html).blocks

    assert blocks[-1] == Block(BlockKind.PARAGRAPH, "Spring Boot lets you externalize config.")


def test_code_block_is_kept_verbatim_in_a_fence() -> None:
    html = page("""
        <div class="listingblock"><div class="content">
        <pre class="highlightjs highlight"><code class="language-java hljs" data-lang="java"><span
        class="fold-block is-hidden-folded">import a.B;

</span><span class="fold-block">@Component
public class MyBean {

	private String name;
}</span></code></pre>
        </div></div>
    """)

    code = parse_page(html).blocks[-1]

    assert code.kind is BlockKind.CODE
    assert code.text == (
        "```java\nimport a.B;\n\n"
        "@Component\npublic class MyBean {\n\n\tprivate String name;\n}\n```"
    )


def test_table_becomes_one_block_with_caption_and_rows() -> None:
    html = page("""
        <table class="tableblock frame-all grid-all stretch">
          <caption class="title">Table 1. activation properties</caption>
          <thead><tr><th>Property</th><th>Note</th></tr></thead>
          <tbody>
            <tr><td><p class="tableblock"><code>on-profile</code></p></td>
                <td><p class="tableblock">A profile   expression.</p></td></tr>
            <tr><td><p>on-cloud-platform</p></td><td><p>The platform.</p></td></tr>
          </tbody>
        </table>
    """)

    table = parse_page(html).blocks[-1]

    assert table == Block(
        BlockKind.TABLE,
        "Table 1. activation properties\n"
        "Property | Note\n"
        "on-profile | A profile expression.\n"
        "on-cloud-platform | The platform.",
    )


def test_admonition_is_not_treated_as_a_table() -> None:
    html = page("""
        <div class="admonitionblock note"><table><tbody><tr>
          <td class="icon"><i class="fa icon-note" title="Note"></i></td>
          <td class="content"><div class="paragraph"><p>Profiles are   ignored here.</p></div></td>
        </tr></tbody></table></div>
    """)

    blocks = parse_page(html).blocks

    assert blocks[-1] == Block(BlockKind.ADMONITION, "NOTE: Profiles are ignored here.")
    assert BlockKind.TABLE not in kinds(blocks)


def test_tabs_become_one_code_block_with_labels() -> None:
    html = page("""
        <div class="openblock tabs is-sync is-loading" id="_tabs_1"><div class="content">
          <div class="ulist tablist"><ul>
            <li class="tab" id="_tabs_1_java"><p>Java</p></li>
            <li class="tab" id="_tabs_1_kotlin"><p>Kotlin</p></li>
          </ul></div>
          <div class="tabpanel" aria-labelledby="_tabs_1_java">
            <div class="listingblock"><div class="content">
              <pre><code data-lang="java">class A</code></pre>
            </div></div>
          </div>
          <div class="tabpanel" aria-labelledby="_tabs_1_kotlin">
            <div class="listingblock"><div class="content">
              <pre><code data-lang="kotlin">class A</code></pre>
            </div></div>
          </div>
        </div></div>
    """)

    blocks = parse_page(html).blocks

    assert blocks[-1] == Block(
        BlockKind.CODE, "Java:\n```java\nclass A\n```\n\nKotlin:\n```kotlin\nclass A\n```"
    )
    assert BlockKind.LIST not in kinds(blocks)


def test_lists_become_one_block_with_one_line_per_item() -> None:
    html = page("""
        <div class="ulist"><ul>
          <li><p>Java properties   files</p></li>
          <li><p>YAML files</p></li>
        </ul></div>
        <div class="olist arabic"><ol><li><p>First</p></li><li><p>Second</p></li></ol></div>
    """)

    blocks = parse_page(html).blocks

    assert blocks[-2] == Block(BlockKind.LIST, "- Java properties files\n- YAML files")
    assert blocks[-1] == Block(BlockKind.LIST, "1. First\n2. Second")


def test_page_without_article_is_rejected() -> None:
    with pytest.raises(ValueError, match="article"):
        parse_page("<html><body><p>Not a docs page</p></body></html>")


def test_source_version_is_read_from_the_edit_link() -> None:
    edit = (
        '<a href="https://github.com/spring-projects/spring-boot/blob/v3.5.16/'
        'spring-boot-project/x.adoc">Edit this Page</a>'
    )

    assert find_source_version(page("", edit_link=edit)) == "v3.5.16"


def test_source_version_is_none_without_edit_link() -> None:
    assert find_source_version(page("")) is None


def test_nul_characters_are_removed_because_postgres_rejects_them() -> None:
    # Real case: console output in features/logging.html contains 112 NUL characters.
    html = page(
        '<div class="literalblock"><div class="content">'
        "<pre>Started MyApplication\n\x00\x00\x00Commencing graceful shutdown</pre>"
        "</div></div>"
    )

    code = parse_page(html).blocks[-1]

    assert "\x00" not in code.text
    assert code.text == "```\nStarted MyApplication\nCommencing graceful shutdown\n```"
