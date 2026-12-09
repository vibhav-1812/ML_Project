"""
This file contains shared helper functions used by the reporting
scripts: analyze.py, sweep_alpha.py, and robustness.py.

It handles converting saved probabilities and correct answers into
NumPy arrays, selecting models from the experiment configuration,
and identifying the main test conditions to include in figures.

Keeping these functions in one file avoids repeated code and ensures
consistent data preparation across the reporting scripts.
"""

from __future__ import annotations

import numpy as np

from .dataset import LETTERS


def arrays(rows, items):
    """
    Convert saved probability rows and dataset manifest items into
    NumPy arrays.

    Returns:
        probabilities: An (n, K) array of predicted probabilities,
                       where n is the number of samples and K is
                       the number of answer options.

        gold indices: An (n,) array containing the index of the
                      correct answer for each sample.
    """

    # Map each sample ID to the index of its correct answer.
    gold = {
        it["id"]: LETTERS.index(it["answer"])
        for it in items
    }

    # Build the probability and correct-answer arrays in the same
    # order to ensure predictions match their corresponding labels.
    return (
        np.array([r["probs"] for r in rows], dtype=float),
        np.array([gold[r["id"]] for r in rows]),
    )


def resolve_model(cfg: dict, name: str | None = None) -> dict:
    """
    Find and return the configuration for the selected model.

    If no model name is provided, use the first model listed
    in the experiment configuration.
    """

    # Get the list of configured models.
    models = cfg["models"]

    # Use the default model if no name is specified.
    if name is None:
        return models[0]

    # Search for the requested model by name.
    for m in models:
        if m["name"] == name:
            return m

    # If the model is not found, display the available model names
    # and stop execution.
    have = ", ".join(m["name"] for m in models)

    raise SystemExit(
        f"model {name!r} is not in the config; it has: {have}"
    )


def headline_conditions(conds) -> list[str]:
    """
    Select the main test conditions to include in figures.

    Includes the clean condition and every corruption condition
    at its highest severity level (100).
    """

    # Keep the clean baseline first, followed by the full-strength
    # corruption conditions to avoid overcrowding the figures.
    return ["clean"] + [
        c for c in conds
        if c.endswith(":100")
    ]