"""
This file contains unit tests for the letter-token discovery function
used by the local vision-language model scorer.

The tests verify that different token representations of answer letters
are correctly identified, including lowercase letters and letters with
leading spaces. They also ensure that unrelated tokens are ignored
and missing answer letters raise an appropriate error.

A fake tokenizer is used to test this logic without loading an actual
vision-language model or requiring a GPU.
"""

import pytest

from src.local_vlm import letter_token_ids


class FakeTokenizer:
    """
    A simple replacement for a real model tokenizer.

    Provides the vocabulary and token conversion methods required
    to test the letter-token discovery function.
    """

    def __init__(self, vocab):
        self.vocab = vocab

    def get_vocab(self):
        # Return the stored vocabulary and its token IDs.
        return self.vocab

    def convert_tokens_to_string(self, toks):
        # Replace underscores with spaces to simulate how
        # some tokenizers represent leading spaces.
        return toks[0].replace("_", " ")


# --------------------------------------------------------
# Letter-token discovery tests
# --------------------------------------------------------

def test_finds_bare_and_space_prefixed_forms_of_each_letter():
    # Create a vocabulary containing both plain letters
    # and letters with leading spaces.
    tok = FakeTokenizer({
        "A": 1,
        "_A": 2,
        "B": 3,
        "C": 4,
        "D": 5,
        "E": 6,
        "hello": 9,
    })

    ids = letter_token_ids(tok, 5)

    # Check that both forms of A are identified as the same answer.
    assert sorted(ids["A"]) == [1, 2]
    assert ids["B"] == [3]


def test_lowercase_counts_as_the_same_letter():
    # Create a vocabulary containing uppercase and lowercase forms of A.
    tok = FakeTokenizer({
        "A": 1,
        "a": 2,
        "B": 3,
        "C": 4,
        "D": 5,
        "E": 6,
    })

    # Check that lowercase and uppercase letters are grouped together.
    assert sorted(letter_token_ids(tok, 5)["A"]) == [1, 2]


def test_non_letter_tokens_are_ignored():
    # Include valid answer letters along with multiple-letter tokens,
    # punctuation, and an empty string.
    tok = FakeTokenizer({
        "A": 1,
        "B": 2,
        "C": 3,
        "D": 4,
        "E": 5,
        "AB": 6,
        "!": 7,
        "": 8,
    })

    ids = letter_token_ids(tok, 5)

    # Check that only the valid single-letter tokens are included.
    assert all(len(v) == 1 for v in ids.values())


# --------------------------------------------------------
# Error handling tests
# --------------------------------------------------------

def test_missing_letter_fails_loudly_rather_than_scoring_garbage():
    # Create a vocabulary that is missing the required answer letter E.
    tok = FakeTokenizer({
        "A": 1,
        "B": 2,
        "C": 3,
        "D": 4,
    })

    # Ensure the function raises an error when a required answer
    # letter is missing instead of returning incomplete token IDs.
    with pytest.raises(RuntimeError, match="no single-letter token"):
        letter_token_ids(tok, 5)