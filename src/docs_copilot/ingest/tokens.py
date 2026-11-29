"""Count tokens exactly as the embedding model does, with its own tokenizer file.

The file (tokenizer.json from Hugging Face) is downloaded once by the download script and pinned
by its SHA-256 in the settings, so ingestion runs offline and always counts the same way.
"""

import hashlib
from pathlib import Path

from tokenizers import Tokenizer

from docs_copilot.ingest.chunker import TokenCounter

DOWNLOAD_COMMAND = "uv run python -m docs_copilot.ingest.download --tokenizer-only"


class ChecksumMismatchError(ValueError):
    """A file does not have the SHA-256 it was pinned to."""


def sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_token_counter(path: Path, expected_sha256: str) -> TokenCounter:
    """Load the tokenizer file, check its checksum and return a token counting function."""
    if not path.exists():
        raise FileNotFoundError(f"No tokenizer at {path}. Download it first: {DOWNLOAD_COMMAND}")
    data = path.read_bytes()
    if sha256_of_bytes(data) != expected_sha256:
        raise ChecksumMismatchError(f"{path.name} does not match the pinned SHA-256")
    tokenizer = Tokenizer.from_str(data.decode("utf-8"))

    def count_tokens(text: str) -> int:
        # add_special_tokens=False: count only the text itself, not markers the library may add.
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count_tokens
