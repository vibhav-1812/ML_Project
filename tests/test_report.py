"""
This file contains unit tests for the shared helper functions used
by the reporting scripts.

The tests verify that the correct model is selected from the
experiment configuration, an unknown model raises an error,
and the appropriate test conditions are selected for figures.

A sample configuration is used to test these functions without
loading the actual experiment configuration or model.
"""

import pytest

from src.report import headline_conditions, resolve_model


# Sample configuration containing two supported models.
CFG = {
    "models": [
        {
            "name": "gpt-4o",
            "provider": "openai",
        },
        {
            "name": "clip-vit-base-patch32",
            "provider": "clip",
        },
    ]
}


# --------------------------------------------------------
# Model selection tests
# --------------------------------------------------------

def test_default_model_is_the_first_in_the_config():
    # Check that the first model is selected when no name is provided.
    assert resolve_model(CFG)["name"] == "gpt-4o"


def test_named_model_is_found():
    # Check that the correct model configuration is returned
    # when a specific model name is provided.
    assert resolve_model(CFG, "clip-vit-base-patch32")["provider"] == "clip"


def test_unknown_model_fails_loudly_rather_than_silently_using_the_default():
    # Ensure an unknown model raises an error instead of
    # silently selecting the default model.
    with pytest.raises(SystemExit):
        resolve_model(CFG, "gemini-2.5")


# --------------------------------------------------------
# Test condition selection
# --------------------------------------------------------

def test_headline_is_clean_plus_every_family_at_full_strength():
    # Create a list containing clean and corrupted test conditions
    # at different severity levels.
    conds = [
        "clean",
        "gaussian_noise:50",
        "gaussian_noise:100",
        "fisheye:100",
    ]

    # Check that only the clean condition and full-strength
    # corruption conditions are selected for figures.
    assert headline_conditions(conds) == [
        "clean",
        "gaussian_noise:100",
        "fisheye:100",
    ]