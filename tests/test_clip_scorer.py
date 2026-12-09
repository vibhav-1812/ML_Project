"""
This file contains unit tests for the helper functions used by the
CLIP scorer.

The tests verify that text prompts are formatted correctly, softmax
produces valid probabilities, and embeddings are handled correctly
across different versions of transformers.

A fake tensor is used to test embedding extraction without loading
the actual CLIP model or requiring PyTorch.
"""

from types import SimpleNamespace

import pytest

from src.clip_scorer import build_prompts, projected, softmax


# --------------------------------------------------------
# Text prompt tests
# --------------------------------------------------------

def test_prompts_use_readable_class_names():
    # Check that underscores in class names are replaced with spaces.
    assert build_prompts(["inside_subway"]) == [
        "a photo of a inside subway"
    ]


def test_prompt_template_is_configurable():
    # Check that a custom prompt template can be used.
    assert build_prompts(
        ["bakery"],
        "an indoor photo of a {}",
    ) == ["an indoor photo of a bakery"]


# --------------------------------------------------------
# Softmax tests
# --------------------------------------------------------

def test_softmax_is_a_distribution_over_the_offered_options():
    p = softmax([3.0, 1.0, 1.0])

    # Check that the probabilities sum to 1.
    assert pytest.approx(sum(p)) == 1.0

    # Check that there is one probability for each answer option.
    assert len(p) == 3

    # Higher scores should receive higher probabilities, while
    # equal scores should receive equal probabilities.
    assert p[0] > p[1] == p[2]


def test_softmax_survives_clip_scale_logits():
    """
    Check that softmax remains numerically stable when given
    large scores, such as those produced by CLIP.
    """

    p = softmax([800.0, 799.0, 10.0])

    # Check that the probabilities still sum to 1.
    assert pytest.approx(sum(p)) == 1.0

    # Ensure numerical overflow does not produce NaN values.
    assert all(x == x for x in p)


# --------------------------------------------------------
# Fake tensor for embedding tests
# --------------------------------------------------------

class _FakeTensor:
    """
    A lightweight replacement for a PyTorch tensor.

    Provides the shape attribute and norm method required by
    the projected function without importing PyTorch.
    """

    def __init__(self, width: int = 512):
        # Simulate an embedding containing one sample.
        self.shape = (1, width)

    def norm(self, **kwargs):
        # Provide the norm method expected by the projected function.
        return self


# --------------------------------------------------------
# Embedding extraction and validation tests
# --------------------------------------------------------

def test_transformers_4_style_tensor_passes_through():
    # Transformers 4 returns the embedding tensor directly.
    t = _FakeTensor()

    # Check that the original tensor is returned unchanged.
    assert projected(t, 512) is t


def test_transformers_5_style_output_is_unwrapped():
    # Transformers 5 stores the projected embedding in pooler_output.
    t = _FakeTensor()

    # Check that the embedding is correctly extracted from the output.
    assert projected(
        SimpleNamespace(pooler_output=t),
        512,
    ) is t


def test_wrong_width_raises_instead_of_corrupting_every_score():
    # Check that an embedding with incorrect dimensions raises an
    # error instead of being used to calculate incorrect scores.
    with pytest.raises(RuntimeError, match="width 768"):
        projected(
            SimpleNamespace(pooler_output=_FakeTensor(768)),
            512,
        )


def test_output_with_no_embedding_raises():
    # Check that an output without a usable projected embedding
    # raises an appropriate error.
    with pytest.raises(RuntimeError, match="no usable embedding"):
        projected(
            SimpleNamespace(last_hidden_state=_FakeTensor()),
            512,
        )