"""Token counter tests on a tiny tokenizer built here, so no download is needed."""

import hashlib
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from docs_copilot.ingest.tokens import ChecksumMismatchError, load_token_counter


def save_word_tokenizer(path: Path) -> str:
    """A tokenizer with one token per word. Returns the SHA-256 of the saved file."""
    vocabulary = {"[UNK]": 0, "spring": 1, "boot": 2}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_counter_counts_tokens_with_the_saved_tokenizer(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    checksum = save_word_tokenizer(path)

    count_tokens = load_token_counter(path, checksum)

    assert count_tokens("spring boot") == 2
    assert count_tokens("spring boot actuator endpoints") == 4  # unknown words count too
    assert count_tokens("") == 0


def test_changed_tokenizer_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    save_word_tokenizer(path)

    with pytest.raises(ChecksumMismatchError, match="tokenizer.json"):
        load_token_counter(path, "0" * 64)


def test_missing_tokenizer_file_points_to_the_download(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="docs_copilot.ingest.download"):
        load_token_counter(tmp_path / "missing.json", "0" * 64)
