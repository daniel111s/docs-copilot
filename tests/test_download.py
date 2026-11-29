"""Download tests. respx replaces the network, so nothing leaves the machine."""

import hashlib
import json
from pathlib import Path

import httpx
import pytest
import respx

from docs_copilot.ingest.download import (
    SITEMAP_URL,
    UnsafePathError,
    VersionMismatchError,
    download_corpus,
    download_tokenizer,
    page_file_name,
    reference_page_urls,
    reference_url_for,
    safe_path,
)
from docs_copilot.ingest.tokens import ChecksumMismatchError

REFERENCE = "https://docs.spring.io/spring-boot/3.5/reference/"

SITEMAP = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>{REFERENCE}web/servlet.html</loc></url>
  <url><loc>{REFERENCE}features/external-config.html</loc></url>
  <url><loc>{REFERENCE}features/external-config.html</loc></url>
  <url><loc>https://docs.spring.io/spring-boot/4.2/reference/web/servlet.html</loc></url>
  <url><loc>https://docs.spring.io/spring-boot/3.5/api/java/index.html</loc></url>
</urlset>
"""


def docs_page(version: str, text: str) -> str:
    edit = f"https://github.com/spring-projects/spring-boot/blob/{version}/x.adoc"
    return f'<html><a href="{edit}">Edit</a><article class="doc"><p>{text}</p></article></html>'


def test_reference_url_uses_the_minor_version_line() -> None:
    assert reference_url_for("v3.5.16") == REFERENCE


def test_only_reference_pages_of_the_version_are_kept_sorted_and_unique() -> None:
    assert reference_page_urls(SITEMAP, REFERENCE) == [
        f"{REFERENCE}features/external-config.html",
        f"{REFERENCE}web/servlet.html",
    ]


def test_file_name_is_the_path_below_the_reference_root() -> None:
    url = f"{REFERENCE}features/external-config.html"

    assert page_file_name(url, REFERENCE) == "features/external-config.html"


@respx.mock
def test_pages_and_manifest_are_written(tmp_path: Path) -> None:
    respx.get(SITEMAP_URL).respond(text=SITEMAP)
    external = docs_page("v3.5.16", "external config")
    respx.get(f"{REFERENCE}features/external-config.html").respond(text=external)
    respx.get(f"{REFERENCE}web/servlet.html").respond(text=docs_page("v3.5.16", "servlet"))
    pauses: list[float] = []

    with httpx.Client() as client:
        manifest = download_corpus(client, "v3.5.16", tmp_path, sleep=pauses.append)

    saved = tmp_path / "features" / "external-config.html"
    assert saved.read_text(encoding="utf-8") == external
    written = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert written["spring_boot_version"] == "v3.5.16"
    assert [page["path"] for page in written["pages"]] == [
        "features/external-config.html",
        "web/servlet.html",
    ]
    assert written["pages"][0]["sha256"] == hashlib.sha256(external.encode()).hexdigest()
    assert len(manifest.pages) == 2
    assert pauses == [1.0]  # one polite pause between the two page requests


@respx.mock
def test_wrong_version_stops_the_download_and_writes_nothing(tmp_path: Path) -> None:
    respx.get(SITEMAP_URL).respond(text=SITEMAP)
    respx.get(f"{REFERENCE}features/external-config.html").respond(
        text=docs_page("v3.5.17", "newer patch release")
    )

    with httpx.Client() as client, pytest.raises(VersionMismatchError, match="v3.5.17"):
        download_corpus(client, "v3.5.16", tmp_path, sleep=lambda _: None)

    assert list(tmp_path.iterdir()) == []


@respx.mock
def test_http_error_stops_the_download(tmp_path: Path) -> None:
    respx.get(SITEMAP_URL).respond(text=SITEMAP)
    respx.get(f"{REFERENCE}features/external-config.html").respond(status_code=503)

    with httpx.Client() as client, pytest.raises(httpx.HTTPStatusError):
        download_corpus(client, "v3.5.16", tmp_path, sleep=lambda _: None)


@pytest.mark.parametrize(
    "url",
    [
        f"{REFERENCE}../../../../tmp/evil.html",  # climbs out of the target directory
        f"{REFERENCE}features/../../evil.html",
        f"{REFERENCE}features//evil.html",  # empty segment
        f"{REFERENCE}./evil.html",
        "https://evil.example/spring-boot/3.5/reference/evil.html",  # other host
        "http://docs.spring.io/spring-boot/3.5/reference/evil.html",  # not https
        REFERENCE,  # no page at all
    ],
)
def test_unsafe_page_urls_are_rejected(url: str) -> None:
    with pytest.raises(UnsafePathError):
        page_file_name(url, REFERENCE)


def test_path_outside_the_target_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(UnsafePathError):
        safe_path(tmp_path, "../outside.html")


@respx.mock
def test_sitemap_with_a_traversal_url_stops_before_any_page_request(tmp_path: Path) -> None:
    evil = f"{REFERENCE}../../../../tmp/evil.html"
    respx.get(SITEMAP_URL).respond(text=f"<urlset><url><loc>{evil}</loc></url></urlset>")

    # respx fails on any request without a route, so no page can be fetched here.
    with httpx.Client() as client, pytest.raises(UnsafePathError):
        download_corpus(client, "v3.5.16", tmp_path, sleep=lambda _: None)

    assert list(tmp_path.iterdir()) == []


TOKENIZER_URL = "https://huggingface.co/MongoDB/voyage-4-lite/resolve/abc123/tokenizer.json"
TOKENIZER_BYTES = b'{"version": "1.0"}'


@respx.mock
def test_tokenizer_is_saved_when_the_checksum_matches(tmp_path: Path) -> None:
    respx.get(TOKENIZER_URL).respond(content=TOKENIZER_BYTES)
    target = tmp_path / "tokenizer" / "voyage-4-lite.json"

    with httpx.Client() as client:
        download_tokenizer(
            client, TOKENIZER_URL, hashlib.sha256(TOKENIZER_BYTES).hexdigest(), target
        )

    assert target.read_bytes() == TOKENIZER_BYTES


@respx.mock
def test_tokenizer_with_another_checksum_is_not_saved(tmp_path: Path) -> None:
    respx.get(TOKENIZER_URL).respond(content=b"a different file")
    target = tmp_path / "voyage-4-lite.json"

    with httpx.Client() as client, pytest.raises(ChecksumMismatchError):
        download_tokenizer(
            client, TOKENIZER_URL, hashlib.sha256(TOKENIZER_BYTES).hexdigest(), target
        )

    assert not target.exists()
