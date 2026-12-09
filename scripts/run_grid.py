"""
This file scores images using the selected model under different
test conditions and saves the predicted probabilities.

The calibration split is always scored using clean images. The test
split can be scored using both clean and corrupted images, depending
on the command-line arguments.

Model responses are cached on disk so that completed requests do not
need to be repeated when a run is restarted. The script supports OpenAI, 
CLIP, Gemini, and local vision-language models.

"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Add the project root to the Python path to access modules in src.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import find_images_root, load_manifest, verify_manifest  # noqa: E402
from src.grid import conditions_from_config, run_condition, save_probs  # noqa: E402
from src.partners import PartnerPool  # noqa: E402
from src.report import resolve_model  # noqa: E402
from src.scoring import GPTScorer, OutOfCredits  # noqa: E402


def build_scorer(mcfg: dict, cfg: dict):
    """
    Create a scorer based on the selected model provider.

    All scorers use the same score method, which takes an image
    and answer options and returns probabilities and letter mass.
    """
    provider = mcfg["provider"]

    # Initialize the OpenAI scorer using the configured model settings.
    if provider == "openai":
        return GPTScorer(
            model=mcfg["name"],
            cache_dir=cfg["cache_dir"],
            detail=mcfg.get("image_detail", "high"),
            jpeg_quality=mcfg.get("jpeg_quality", 95),
        )

    # Initialize the CLIP scorer.
    if provider == "clip":

        # Import CLIP only when needed to avoid loading PyTorch
        # when using other providers.
        from src.clip_scorer import CLIPScorer

        return CLIPScorer(
            model=mcfg["name"],
            hf_id=mcfg["hf_id"],
            cache_dir=cfg["cache_dir"],
            jpeg_quality=mcfg.get("jpeg_quality", 95),
            prompt_template=mcfg.get("prompt_template", "a photo of a {}"),
        )

    # Initialize the Gemini scorer using its configured settings.
    if provider == "gemini":
        from src.gemini_scorer import GeminiScorer

        return GeminiScorer(
            model=mcfg["name"],
            cache_dir=cfg["cache_dir"],
            jpeg_quality=mcfg.get("jpeg_quality", 95),
            top_logprobs=mcfg.get("top_logprobs", 20),
        )

    # Initialize a locally hosted vision-language model.
    if provider == "local":

        # Import the local scorer only when needed because it uses PyTorch.
        from src.local_vlm import LocalVLMScorer

        return LocalVLMScorer(
            model=mcfg["name"],
            hf_id=mcfg["hf_id"],
            cache_dir=cfg["cache_dir"],
            jpeg_quality=mcfg.get("jpeg_quality", 95),
            load_in_4bit=mcfg.get("load_in_4bit", False),
            dtype=mcfg.get("dtype", "bfloat16"),
            n_options=cfg["task"]["n_options"],
            max_image_side=mcfg.get("max_image_side"),
            processor_kwargs=mcfg.get("processor_kwargs"),
        )

    # Stop execution if the configured provider is not supported.
    raise SystemExit(
        f"unknown provider {provider!r} for model {mcfg['name']!r}"
    )


def main() -> int:

    # Parse command-line arguments for the configuration, model,
    # test conditions, and number of workers.
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")

    ap.add_argument(
        "--all",
        action="store_true",
        help="also score every corruption on the test split",
    )

    ap.add_argument(
        "--model",
        default=None,
        help="model name from the config; default is the first",
    )

    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="default: 6 for API models, 1 for local ones",
    )

    args = ap.parse_args()

    # Load environment variables, including API keys, from the .env file.
    load_dotenv()

    # Load the experiment configuration.
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Find the configuration for the selected model.
    mcfg = resolve_model(cfg, args.model)

    # Load and verify the dataset manifest.
    man = load_manifest(cfg["task"]["manifest"])
    verify_manifest(man)

    # Locate the image directory and initialize the selected scorer.
    root = find_images_root(cfg["task"]["data_dir"])
    scorer = build_scorer(mcfg, cfg)

    # Use the specified number of workers if provided.
    # Otherwise, use 6 workers for API models and 1 for local models.
    workers = (
        args.workers
        if args.workers is not None
        else (6 if mcfg["provider"] in {"openai", "gemini"} else 1)
    )

    # Check which device the model is running on and whether
    # it is using 4-bit quantization.
    where = getattr(scorer, "device", None)

    extra = (
        f", on {where}"
        + (" [4-bit]" if getattr(scorer, "four_bit", False) else "")
        if where
        else ""
    )

    # Display the model and its execution settings.
    print(
        f"model {mcfg['name']} ({mcfg['provider']}), "
        f"{workers} worker(s){extra}"
    )

    # Get the output directory for the saved probabilities.
    out = cfg.get("probs_dir", "results/probs")

    # Create a pool of partner images, excluding images that
    # already belong to the dataset splits.
    partners = PartnerPool(
        root,
        {
            it["image"]
            for sp in man["splits"].values()
            for it in sp
        },
    )

    # --------------------------------------------------------
    # Prepare scoring jobs
    # --------------------------------------------------------

    # Always score the clean calibration and clean test splits.
    jobs = [
        ("calibration", "clean"),
        ("test", "clean"),
    ]

    # If --all is provided, include every configured corruption
    # condition for the test split.
    if args.all:
        jobs += [
            ("test", c)
            for c in conditions_from_config(cfg)
            if c != "clean"
        ]

    # --------------------------------------------------------
    # Run scoring and save probabilities
    # --------------------------------------------------------

    # Process each dataset split under its assigned condition.
    for split, cond in jobs:

        try:

            # Score the images using the selected model and condition.
            # The fixed seed helps make the experiment reproducible.
            rows = run_condition(
                man["splits"][split],
                root,
                scorer,
                cond,
                seed=cfg["seed"],
                workers=workers,
                desc=f"{split} {cond}",
                partners=partners,
            )

        except OutOfCredits as e:

            # Stop the experiment if the API runs out of credits.
            # Previously cached responses can be reused in later runs.
            print(f"\nSTOPPED at {split} {cond}: {e}")
            return 2

        # Count responses where less than 95% of the probability
        # mass is assigned to the expected answer letters.
        low = sum(r["letter_mass"] < 0.95 for r in rows)

        # Save the predicted probabilities for the current model,
        # dataset split, and test condition.
        path = save_probs(
            out,
            mcfg["name"],
            split,
            cond,
            rows,
        )

        # Report the saved file, number of samples, and low
        # letter-mass responses.
        print(
            f"saved {path}  "
            f"({len(rows)} rows, {low} with letter mass < 0.95)"
        )

    # Include the model argument in the analysis command if
    # a model other than the default was selected.
    tail = (
        ""
        if mcfg is cfg["models"][0]
        else f" --model {mcfg['name']}"
    )

    # Display the next command for analyzing the saved probabilities.
    print(f"\nNext: python scripts/analyze.py{tail}")

    return 0


# Run the scoring experiment when this file is executed directly.
if __name__ == "__main__":
    sys.exit(main())