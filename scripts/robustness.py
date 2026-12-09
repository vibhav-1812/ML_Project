"""
This file checks how sensitive the conformal prediction results are
to the selection of calibration photos. It performs two robustness checks:
1. Calibration re-draw:
   Randomly resamples the calibration photos with replacement, calculates
   a new threshold, and evaluates coverage on the same test conditions.
   This shows how coverage changes with different calibration samples.

2. Clean re-split:
   Combines the clean calibration and test photos and randomly divides
   them into new calibration and test sets of the original sizes.
   This checks whether the average coverage is close to the target.

Both checks use previously saved probabilities, so no additional model
inference or API calls are required. The results are saved to a CSV file and an optional figure.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

# Add the project root to the Python path to access modules in src
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.conformal import calibrate, true_scores  # noqa: E402
from src.dataset import load_manifest  # noqa: E402
from src.grid import conditions_from_config, load_probs  # noqa: E402
from src.report import arrays, resolve_model  # noqa: E402


def bootstrap_qhats(
    cal_scores: np.ndarray,
    alpha: float,
    reps: int,
    rng,
) -> np.ndarray:
    """
    Resample the calibration scores with replacement and calculate
    a new conformal threshold for each repetition.
    """
    n = len(cal_scores)

    # Each resample contains the same number of scores as the original set.
    return np.array([
        calibrate(cal_scores[rng.integers(0, n, n)], alpha)
        for _ in range(reps)
    ])


def coverage_at(
    test_scores: np.ndarray,
    qhats: np.ndarray,
) -> np.ndarray:
    """
    Calculate coverage for a fixed test set at each calibration threshold.
    """
    # Sort the scores once to avoid checking every score for each threshold.
    s = np.sort(test_scores)

    # Count the scores at or below each threshold and divide by
    # the total number of test samples to calculate coverage.
    return np.searchsorted(s, qhats, side="right") / len(s)


def resplit(
    pooled_scores: np.ndarray,
    n_cal: int,
    alpha: float,
    reps: int,
    rng,
) -> np.ndarray:
    """
    Randomly split the combined clean scores into new calibration and
    test sets, then calculate coverage for each split.
    """
    out = np.empty(reps)

    for b in range(reps):

        # Randomly shuffle the indices of the combined dataset.
        perm = rng.permutation(len(pooled_scores))

        # Use the first n_cal samples to calculate a new threshold.
        q = calibrate(pooled_scores[perm[:n_cal]], alpha)

        # Evaluate coverage using the remaining samples as the test set.
        out[b] = float((pooled_scores[perm[n_cal:]] <= q).mean())

    return out


def figure(
    rows,
    model: str,
    target: float,
    path: Path,
) -> None:
    """
    Create a plot showing coverage and its variation across
    calibration re-draws for each test condition.
    """
    import matplotlib

    # Use a non-interactive backend to save figures without opening a window.
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    # Sort conditions by their original coverage.
    rows = sorted(rows, key=lambda r: r["coverage"])
    y = np.arange(len(rows))

    # Get the original coverage and the distances to the
    # 5th and 95th percentile coverage values.
    point = [r["coverage"] for r in rows]
    lo = [r["coverage"] - r["cov_p05"] for r in rows]
    hi = [r["cov_p95"] - r["coverage"] for r in rows]

    # Create the figure, adjusting its height based on the number
    # of test conditions.
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.8))

    # Plot the original coverage with error bars showing the
    # variation across calibration re-draws.
    ax.errorbar(
        point,
        y,
        xerr=[lo, hi],
        fmt="o",
        ms=5,
        capsize=3,
        lw=1.2,
        color="#1f4e79",
    )

    # Add a vertical reference line for the target coverage.
    ax.axvline(target, ls="--", lw=1, color="0.5")
    ax.set_ylim(-1.3, len(rows) - 0.4)

    ax.text(
        target,
        -1.2,
        f"promised {target:.0%}",
        fontsize=8,
        color="0.45",
        ha="center",
        va="bottom",
    )

    # Set the condition names, axis labels, title, and grid.
    ax.set_yticks(y)
    ax.set_yticklabels(
        [r["condition"].replace("_", " ") for r in rows],
        fontsize=8,
    )

    ax.set_xlabel(
        "coverage (bars: 5th to 95th percentile over calibration re-draws)"
    )
    ax.set_title(f"{model}: sensitivity to the calibration draw")
    ax.grid(axis="x", alpha=0.3)

    # Create the output directory and save the figure.
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)

    print(f"wrote {path}")


def main() -> int:

    # Parse command-line arguments for the configuration, model,
    # number of repetitions, random seed, and figure generation.
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    # Load the experiment configuration.
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Get the selected model, probability directory, and alpha value.
    model = resolve_model(cfg, args.model)["name"]
    out = cfg.get("probs_dir", "results/probs")
    alpha = cfg["conformal"]["alpha"]

    # Load the dataset manifest and initialize the random number
    # generator with a fixed seed for reproducible results.
    man = load_manifest(cfg["task"]["manifest"])
    rng = np.random.default_rng(args.seed)

    # Load the saved probabilities for the clean calibration set.
    cal = load_probs(out, model, "calibration", "clean")

    if cal is None:
        print(
            f"No clean calibration probs for {model}. "
            "Run scripts/run_grid.py first."
        )
        return 1

    # Convert calibration data into arrays and calculate the original
    # conformal threshold using the true-label scores.
    Pc, gc = arrays(cal, man["splits"]["calibration"])
    cal_scores = true_scores(Pc, gc)
    real_q = calibrate(cal_scores, alpha)

    # --------------------------------------------------------
    # Robustness check 1: Calibration re-draw
    # --------------------------------------------------------

    # Generate new thresholds by repeatedly resampling the
    # original calibration scores.
    qs = bootstrap_qhats(cal_scores, alpha, args.reps, rng)

    print(
        f"model {model} | target {1 - alpha:.0%} | "
        f"{args.reps} re-draws of "
        f"{len(cal_scores)} calibration photos\n"
    )

    # Compare the original threshold with the thresholds
    # obtained from the resampled calibration sets.
    print(f"cut-off on the real calibration set: {real_q:.4f}")

    print(
        f"cut-off across re-draws: median {np.median(qs):.4f}, "
        f"5th {np.percentile(qs, 5):.4f}, "
        f"95th {np.percentile(qs, 95):.4f}\n"
    )

    # Store the results and create the header for the coverage table.
    rows_out = []

    hdr = (
        f"{'condition':<20}{'coverage':>10}"
        f"{'5th':>8}{'95th':>8}{'spread':>9}"
    )

    print(hdr)
    print("-" * len(hdr))

    # Evaluate how coverage changes across the resampled thresholds
    # for every saved test condition.
    for cond in conditions_from_config(cfg):

        # Load the saved test probabilities for the current condition.
        rows = load_probs(out, model, "test", cond)

        if rows is None:
            continue

        # Convert the test data into arrays and calculate true-label scores.
        P, g = arrays(rows, man["splits"]["test"])
        ts = true_scores(P, g)

        # Calculate coverage using the original calibration threshold.
        point = float((ts <= real_q).mean())

        # Calculate coverage using every resampled threshold.
        cov = coverage_at(ts, qs)

        # Find the lower and upper percentiles of the coverage values.
        p05 = float(np.percentile(cov, 5))
        p95 = float(np.percentile(cov, 95))

        # Store the coverage statistics for CSV export and plotting.
        rows_out.append({
            "model": model,
            "condition": cond,
            "coverage": point,
            "cov_p05": p05,
            "cov_p95": p95,
            "cov_median": float(np.median(cov)),
            "spread_points": 100 * (p95 - p05),
        })

        # Display coverage, percentiles, and spread in percentage points.
        print(
            f"{cond:<20}{point:>10.1%}"
            f"{p05:>8.1%}{p95:>8.1%}"
            f"{100 * (p95 - p05):>8.1f}p"
        )

    # Explain how to interpret the spread between the two percentiles.
    print(
        "\nspread = width of the 5th-to-95th band, "
        "in percentage points. A wide band means the "
        "number would have come out differently with another "
        "500 calibration photos."
    )

    # --------------------------------------------------------
    # Robustness check 2: Clean re-split
    # --------------------------------------------------------

    # Load the clean test probabilities for the second robustness check.
    test_clean = load_probs(out, model, "test", "clean")

    if test_clean is not None:

        # Combine the clean calibration and test scores into one dataset.
        Pt, gt = arrays(test_clean, man["splits"]["test"])
        pooled = np.concatenate([cal_scores, true_scores(Pt, gt)])

        # Randomly divide the combined dataset into new calibration
        # and test sets. Limit this check to 1000 repetitions.
        r = resplit(
            pooled,
            len(cal_scores),
            alpha,
            min(args.reps, 1000),
            rng,
        )

        # Report the coverage statistics across all random splits.
        print(
            f"\nClean re-split check "
            f"({min(args.reps, 1000)} random halves of "
            f"{len(pooled)} clean photos):"
        )

        print(
            f"  mean coverage {r.mean():.1%}, "
            f"sd {r.std(ddof=1):.1%}, "
            f"5th {np.percentile(r, 5):.1%}, "
            f"95th {np.percentile(r, 95):.1%}"
        )

        # Average coverage close to the target provides a useful
        # check that the calibration procedure works as expected.
        print(
            f"  target is {1 - alpha:.0%}; "
            "the mean sitting on it is the correctness check."
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    # Save the calibration re-draw results to a model-specific CSV file.
    p = Path("results") / f"robustness_{model}.csv"
    p.parent.mkdir(exist_ok=True)

    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)

    print(f"\nwrote {p}")

    # Generate the coverage plot unless the --no-figure flag is provided.
    if not args.no_figure:
        figure(
            rows_out,
            model,
            1 - alpha,
            Path("results/figures") / f"robustness_{model}.png",
        )

    return 0


# Run the robustness analysis when this file is executed directly.
if __name__ == "__main__":
    sys.exit(main())