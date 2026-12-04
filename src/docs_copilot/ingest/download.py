"""Download the Spring Boot reference docs (rendered HTML) into the corpus directory.

Run: uv run python -m docs_copilot.ingest.download

Steps:
1. Read the site's sitemap and keep the reference pages of one minor line (e.g. 3.5).
2. Download every page, one request per second (the site's robots.txt asks for a crawl delay).
3. Check that every page was built from the pinned git tag (e.g. v3.5.16). docs.spring.io only
   serves the minor line, so a newer patch release would silently change the corpus otherwise.
4. Only when all pages are fine: write them to disk plus a manifest.json with a SHA-256 per page.

It also downloads the embedding model's tokenizer file (pinned revision and SHA-256 in settings).
`--tokenizer-only` skips the pages.
"""

import argparse
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from docs_copilot.config import get_settings
from docs_copilot.ingest.html_parser import find_source_version
from docs_copilot.ingest.tokens import ChecksumMismatchError, sha256_of_bytes
from docs_copilot.logging_setup import configure_logging

logger = logging.getLogger(__name__)

SITEMAP_URL = "https://docs.spring.io/spring-boot/sitemap.xml"
MANIFEST_FILE = "manifest.json"
CRAWL_DELAY_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 30.0

LOC_PATTERN = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>")


class VersionMismatchError(Exception):
    """A downloaded page was built from a different Spring Boot version than the pinned one."""


class UnsafePathError(ValueError):
    """A page URL or manifest path would read or write a file outside the corpus directory."""


@dataclass(frozen=True)
class ManifestPage:
    url: str
    path: str  # file path below the corpus directory, e.g. "features/external-config.html"
    sha256: str


@dataclass(frozen=True)
class Manifest:
    spring_boot_version: str
    downloaded_at: str
    pages: list[ManifestPage]


def reference_url_for(version: str) -> str:
    """'v3.5.16' -> 'https://docs.spring.io/spring-boot/3.5/reference/'."""
    major, minor = version.removeprefix("v").split(".")[:2]
    return f"https://docs.spring.io/spring-boot/{major}.{minor}/reference/"


def reference_page_urls(sitemap_xml: str, reference_url: str) -> list[str]:
    """All page URLs below reference_url, without duplicates, in a stable (sorted) order."""
    urls = {url for url in LOC_PATTERN.findall(sitemap_xml) if url.startswith(reference_url)}
    return sorted(urls)


def page_file_name(url: str, reference_url: str) -> str:
    """The file path of a page below the corpus directory, e.g. 'features/external-config.html'.

    The URL comes from the network, so it is checked before it becomes a file path: same https
    host as the reference docs, and no '..', '.' or empty path segments that could climb out of
    the corpus directory.
    """
    page, reference = urlsplit(url), urlsplit(reference_url)
    if page.scheme != "https" or page.netloc != reference.netloc:
        raise UnsafePathError(f"{url} is not on {reference.netloc} over https")
    if page.query or page.fragment or not page.path.startswith(reference.path):
        raise UnsafePathError(f"{url} is not a reference page")
    relative = page.path.removeprefix(reference.path)
    if not relative or any(segment in ("", ".", "..") for segment in relative.split("/")):
        raise UnsafePathError(f"{url} has an unsafe path")
    return relative


def safe_path(base_dir: Path, relative: str) -> Path:
    """base_dir / relative, but only if the result really stays inside base_dir.

    resolve() turns '..' and symlinks into the real absolute path, so this is the final check
    before any file is read or written.
    """
    path = (base_dir / relative).resolve()
    if not path.is_relative_to(base_dir.resolve()):
        raise UnsafePathError(f"{relative} points outside {base_dir}")
    return path


def download_corpus(
    client: httpx.Client,
    version: str,
    target_dir: Path,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> Manifest:
    """Download all reference pages of `version` into target_dir and return the manifest.

    Raises VersionMismatchError or httpx.HTTPStatusError before anything is written.
    """
    reference_url = reference_url_for(version)
    sitemap = fetch_text(client, SITEMAP_URL)
    urls = reference_page_urls(sitemap, reference_url)
    logger.info("Found %d reference pages for %s", len(urls), version)
    # Check every file name before the first page request, so a bad sitemap stops early.
    file_names = {url: page_file_name(url, reference_url) for url in urls}

    pages: dict[str, str] = {}
    for index, url in enumerate(urls):
        if index > 0:
            sleep(CRAWL_DELAY_SECONDS)
        html = fetch_text(client, url)
        found = find_source_version(html)
        if found != version:
            raise VersionMismatchError(f"{url} was built from {found}, expected {version}")
        pages[url] = html
        logger.info("Downloaded %d/%d %s", index + 1, len(urls), url)

    manifest = Manifest(
        spring_boot_version=version,
        downloaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
        pages=[write_page(target_dir, file_names[url], url, html) for url, html in pages.items()],
    )
    manifest_path = target_dir / MANIFEST_FILE
    manifest_path.write_text(json.dumps(asdict(manifest), indent=2) + "\n", encoding="utf-8")
    return manifest


def fetch_text(client: httpx.Client, url: str) -> str:
    response = client.get(url)
    response.raise_for_status()
    return response.text


def write_page(target_dir: Path, file_name: str, url: str, html: str) -> ManifestPage:
    path = safe_path(target_dir, file_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return ManifestPage(url=url, path=file_name, sha256=sha256_of(html))


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def download_tokenizer(client: httpx.Client, url: str, expected_sha256: str, path: Path) -> None:
    """Download the tokenizer file and save it only if its SHA-256 matches the pinned one."""
    response = client.get(url)
    response.raise_for_status()
    if sha256_of_bytes(response.content) != expected_sha256:
        raise ChecksumMismatchError(f"{url} does not match the pinned SHA-256")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Download the Spring Boot reference docs.")
    parser.add_argument("--target", type=Path, default=settings.corpus_dir)
    parser.add_argument("--tokenizer-only", action="store_true", help="skip the docs pages")
    args = parser.parse_args()

    configure_logging(console="text")
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True) as client:
        download_tokenizer(
            client, settings.tokenizer_url, settings.tokenizer_sha256, settings.tokenizer_path
        )
        logger.info("Wrote the tokenizer to %s", settings.tokenizer_path)
        if args.tokenizer_only:
            return
        manifest = download_corpus(client, settings.spring_boot_version, args.target)
    logger.info("Wrote %d pages and %s to %s", len(manifest.pages), MANIFEST_FILE, args.target)


if __name__ == "__main__":
    main()
