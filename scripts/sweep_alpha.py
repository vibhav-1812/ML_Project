"""
This file evaluates how conformal prediction results change when 
different reliability targets are used.

For each alpha value, the script calculates a new conformal threshold
using the clean calibration set and evaluates it across all available
test conditions. It measures coverage, shortlist length, empty prediction
sets, multi-option prediction sets, and silent failure rates.

The file generates a CSV file and a figure containing two plots:
1. Actual coverage compared to the requested reliability target.
2. Average shortlist length as the reliability target increases.

All calculations use saved probabilities, so no additional model
inference, API calls, or API keys are required.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

# Add the project root to the Python path to access modules in src.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.conformal import calibrate, evaluate, prediction_sets, true_scores  # noqa: E402
from src.dataset import load_manifest  # noqa: E402
from src.grid import conditions_from_config, load_probs  # noqa: E402
from src.report import arrays, headline_conditions, resolve_model  # noqa: E402


# Default alpha values, corresponding to reliability targets from 80% to 98%.
# The reliability target is calculated as 1 - alpha.
DEFAULT_ALPHAS = [
    0.20, 0.15, 0.12, 0.10, 0.08, 0.07,
    0.06, 0.05, 0.04, 0.03, 0.02,
]


def figure(
    rows,
    model: str,
    conds: list[str],
    path: Path,
) -> None:
    """
    Create two plots showing how coverage and average shortlist length
    change as the requested reliability target increases.
    """
    import matplotlib

    # Use a non-interactive backend to save figures without opening a window.
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    # Create two plots side by side.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Get all unique reliability targets in increasing order.
    targets = sorted({r["target"] for r in rows})

    # Add a reference line where actual coverage equals requested coverage.
    ax1.plot(
        targets,
        targets,
        ls="--",
        lw=1,
        color="0.6",
        label="what was promised",
    )

    # Plot coverage and average shortlist length for each condition.
    for cond in conds:

        # Collect and sort the results for the current condition.
        pts = sorted(
            [r for r in rows if r["condition"] == cond],
            key=lambda r: r["target"],
        )

        if not pts:
            continue

        # Simplify condition names and highlight the clean condition.
        label = cond.replace(":100", "").replace("_", " ")

        style = (
            {"lw": 2.2, "color": "black"}
            if cond == "clean"
            else {"lw": 1.4}
        )

        # Plot actual coverage against the requested reliability target.
        ax1.plot(
            [p["target"] for p in pts],
            [p["coverage"] for p in pts],
            marker="o",
            ms=3,
            label=label,
            **style,
        )

        # Plot average shortlist length against the reliability target.
        ax2.plot(
            [p["target"] for p in pts],
            [p["mean_size"] for p in pts],
            marker="o",
            ms=3,
            label=label,
            **style,
        )

    # Set the axis labels and grid for both plots.
    for ax, ylab in (
        (ax1, "coverage actually delivered"),
        (ax2, "mean shortlist length"),
    ):
        ax.set_xlabel("reliability requested")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)

    # Set plot titles and add a reference line for a shortlist
    # containing exactly one answer.
    ax1.set_title(f"{model}: what you ask for vs what you get")
    ax2.set_title("cost of asking for more")
    ax2.axhline(1, ls=":", lw=1, color="0.6")

    ax1.legend(fontsize=7, ncol=2)

    # Adjust the layout, create the output directory, and save the figure.
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)

    print(f"wrote {path}")


def main() -> int:

    # Parse command-line arguments for the configuration, model,
    # alpha values, and figure generation.
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--model", default=None)

    ap.add_argument(
        "--alphas",
        type=float,
        nargs="*",
        default=DEFAULT_ALPHAS,
    )

    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    # Load the experiment configuration.
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Get the selected model and saved probability directory.
    model = resolve_model(cfg, args.model)["name"]
    out = cfg.get("probs_dir", "results/probs")

    # Load the dataset manifest containing the calibration and test splits.
    man = load_manifest(cfg["task"]["manifest"])

    # --------------------------------------------------------
    # Load calibration and test probabilities
    # --------------------------------------------------------

    # Load the saved probabilities for the clean calibration set.
    cal = load_probs(out, model, "calibration", "clean")

    if cal is None:
        print(
            f"No clean calibration probs for {model}. "
            "Run scripts/run_grid.py first."
        )
        return 1

    # Convert calibration data into arrays and calculate true-label scores.
    # These scores are reused for every alpha value.
    Pc, gc = arrays(cal, man["splits"]["calibration"])
    cal_scores = true_scores(Pc, gc)

    # Load saved test probabilities for every available condition.
    # Store them in a dictionary to avoid loading the same files repeatedly.
    test = {}

    for cond in conditions_from_config(cfg):
        rows = load_probs(out, model, "test", cond)

        if rows is not None:
            test[cond] = arrays(rows, man["splits"]["test"])

    # Stop if no test probabilities are available.
    if not test:
        print(f"No test probs for {model}.")
        return 1

    # --------------------------------------------------------
    # Evaluate each reliability target
    # --------------------------------------------------------

    rows_out = []

    # Process alpha values from largest to smallest, which means
    # reliability targets are processed from lowest to highest.
    for a in sorted(args.alphas, reverse=True):

        # Calculate a new conformal threshold for the current alpha.
        q = calibrate(cal_scores, a)

        # Apply the same threshold to every available test condition.
        for cond, (P, g) in test.items():

            # Calculate coverage and prediction set metrics.
            m = evaluate(P, g, q)

            # Store the results for the current alpha and condition.
            # The minimum probability required for an option to enter
            # the shortlist is calculated as 1 - q.
            rows_out.append({
                "model": model,
                "alpha": round(a, 4),
                "target": round(1 - a, 4),
                "qhat": q,
                "min_prob_to_enter": max(0.0, 1.0 - q),
                "condition": cond,
                "coverage": m["coverage"],
                "empty_rate": m["empty_rate"],
                "multi_rate": m["multi_rate"],
                "mean_size": m["mean_size"],
                "max_size": int(
                    prediction_sets(P, q).sum(axis=1).max()
                ),
                "silent_failure": m["silent_failure"],
            })

    # --------------------------------------------------------
    # Display the results
    # --------------------------------------------------------

    # Create the header for the summary table.
    hdr = (
        f"{'target':>8}{'cut-off':>10}{'min prob':>10}"
        f"{'clean':>8}{'worst cond':>12}"
        f"{'longest':>9}{'2+ sets':>9}"
    )

    # Display the model name, number of test conditions,
    # and number of calibration photos.
    print(
        f"model {model} | {len(test)} conditions | "
        f"{len(man['splits']['calibration'])} calibration photos\n"
    )

    print(hdr)
    print("-" * len(hdr))

    # Summarize the results for each reliability target.
    for a in sorted(args.alphas, reverse=True):

        # Collect all results associated with the current alpha.
        sub = [
            r for r in rows_out
            if r["alpha"] == round(a, 4)
        ]

        # Find the clean condition and the condition with the lowest coverage.
        clean = next(r for r in sub if r["condition"] == "clean")
        worst = min(sub, key=lambda r: r["coverage"])

        # Count prediction sets containing two or more options
        # across all conditions, assuming 500 test photos per condition.
        multi = sum(r["multi_rate"] * 500 for r in sub)

        # Display the threshold, coverage, longest shortlist,
        # and total number of multi-option prediction sets.
        print(
            f"{1 - a:>8.0%}"
            f"{clean['qhat']:>10.4f}"
            f"{clean['min_prob_to_enter']:>10.4f}"
            f"{clean['coverage']:>8.1%}"
            f"{worst['coverage']:>12.1%}"
            f"{max(r['max_size'] for r in sub):>9}"
            f"{int(multi):>9}"
        )

    # Explain how to interpret the columns in the summary table.
    print(
        "\ncut-off = the largest score an option may have "
        "and still make the shortlist."
    )

    print(
        "min prob = how confident the model must be in an option "
        "for it to make the shortlist."
    )

    print(
        "worst cond = the condition with the lowest coverage "
        "at that target."
    )

    print(
        "2+ sets = shortlists holding two or more options, "
        "counted over all conditions."
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    # Save the results for every alpha and test condition to a CSV file.
    p = Path("results") / f"alpha_sweep_{model}.csv"
    p.parent.mkdir(exist_ok=True)

    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)

    print(f"wrote {p}")

    # Generate the figure using the selected main test conditions
    # unless the --no-figure flag is provided.
    if not args.no_figure:
        figure(
            rows_out,
            model,
            headline_conditions(test),
            Path("results/figures") / f"alpha_sweep_{model}.png",
        )

    return 0


# Run the alpha sweep when this file is executed directly.
if __name__ == "__main__":
    sys.exit(main())