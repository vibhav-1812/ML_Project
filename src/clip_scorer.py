"""
This file implements CLIP as a baseline model for image classification.

CLIP measures the similarity between an image and a set of text prompts.
Each answer option is converted into a text prompt, and softmax is applied
to the similarity scores to obtain a probability for each option.

The scorer follows the same interface as the other models, allowing the
existing scoring and conformal prediction code to work without changes.

Unlike vision-language models that generate answer letters, CLIP directly
calculates probabilities across the provided options. Therefore, letter_mass
is always 1.0.

Images undergo the same JPEG encoding as the API models to ensure a fair
comparison. Results are cached on disk, and text embeddings are cached
in memory to avoid repeated computations.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .scoring import encode_image, pretty


# Default Hugging Face model and text prompt template.
DEFAULT_HF_ID = "openai/clip-vit-base-patch32"
PROMPT_TEMPLATE = "a photo of a {}"


def softmax(x) -> list[float]:
    """
    Convert similarity scores into probabilities that sum to 1.
    """
    a = np.asarray(x, dtype=float)

    # Subtract the maximum value to prevent numerical overflow.
    e = np.exp(a - a.max())

    return (e / e.sum()).tolist()


def build_prompts(
    options: list[str],
    template: str = PROMPT_TEMPLATE,
) -> list[str]:
    """
    Convert each answer option into a text prompt for CLIP.
    """
    return [template.format(pretty(o)) for o in options]


def projected(out, expected_dim: int | None = None):
    """
    Extract projected embeddings from the CLIP model output.

    Different versions of transformers return embeddings in different
    formats. This function supports both formats and checks that the
    returned embeddings have the expected dimensions.
    """

    # Transformers 4 returns a tensor directly, while transformers 5
    # returns an object containing the tensor in pooler_output.
    feat = out if hasattr(out, "norm") else getattr(out, "pooler_output", None)

    # Check that the model returned a usable embedding.
    if feat is None or not hasattr(feat, "norm"):
        raise RuntimeError(
            f"CLIP returned {type(out).__name__}, "
            "which holds no usable embedding."
        )

    # Ensure the embeddings have the expected projection dimension.
    # Using unprojected hidden states could produce incorrect scores.
    if expected_dim is not None and feat.shape[-1] != expected_dim:
        raise RuntimeError(
            f"CLIP returned features of width {feat.shape[-1]}, "
            f"expected {expected_dim}. "
            "The transformers feature API has changed again; "
            "these are probably unprojected hidden states, "
            "which would corrupt every score silently."
        )

    return feat


class CLIPScorer:
    """
    Score images against text prompts using CLIP.

    Uses the same score(image, options) interface as GPTScorer so
    that it can be used with the existing experiment pipeline.
    """

    def __init__(
        self,
        model: str = "clip-vit-base-patch32",
        hf_id: str = DEFAULT_HF_ID,
        cache_dir: str | Path = "results/raw/cache",
        jpeg_quality: int = 95,
        prompt_template: str = PROMPT_TEMPLATE,
        device: str | None = None,
    ):

        # Import dependencies only when the CLIP scorer is initialized.
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch

        # Use a GPU if CUDA is available, otherwise use the CPU.
        # A specific device can also be provided by the caller.
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Store the model and image processing settings.
        self.model_name = model
        self.hf_id = hf_id
        self.quality = jpeg_quality
        self.template = prompt_template

        # Create a model-specific path for cached scoring results.
        self.cache_dir = Path(cache_dir) / model

        # Load the pretrained CLIP model and switch to evaluation mode.
        self.net = CLIPModel.from_pretrained(hf_id).to(self.device).eval()

        # Load the processor used to prepare images and text prompts.
        self.processor = CLIPProcessor.from_pretrained(hf_id)

        # Store the expected dimension of the projected embeddings.
        self.dim = int(self.net.config.projection_dim)

        # Cache text embeddings in memory to avoid encoding the same
        # room names repeatedly.
        self._text_cache: dict[str, "torch.Tensor"] = {}

    def _key(self, image_bytes: bytes, options: list[str]) -> str:
        """
        Generate a cache key based on the model, prompt template,
        image content, and answer options.
        """

        # Combine all inputs that affect the scoring result.
        blob = json.dumps({
            "m": self.hf_id,
            "t": self.template,
            "img": hashlib.sha1(image_bytes).hexdigest(),
            "opt": options,
        })

        # Hash the combined inputs to create a cache filename.
        return hashlib.sha1(blob.encode()).hexdigest()

    def _text_features(self, options: list[str]):
        """
        Generate normalized text embeddings for the answer options.

        Previously calculated embeddings are reused from the cache.
        """

        # Identify options that have not been encoded yet.
        missing = [
            o for o in options
            if o not in self._text_cache
        ]

        if missing:

            # Convert missing options into text prompts and prepare
            # them as tensors for the model.
            batch = self.processor(
                text=build_prompts(missing, self.template),
                return_tensors="pt",
                padding=True,
            ).to(self.device)

            # Generate text embeddings without tracking gradients,
            # since the model is only being used for inference.
            with self.torch.no_grad():
                feats = projected(
                    self.net.get_text_features(**batch),
                    self.dim,
                )

            # Normalize each embedding to have a length of 1.
            # This allows similarity to be calculated using dot products.
            feats = feats / feats.norm(dim=-1, keepdim=True)

            # Store the newly calculated embeddings in the text cache.
            for name, row in zip(missing, feats):
                self._text_cache[name] = row

        # Return the embeddings in the same order as the answer options.
        return self.torch.stack([
            self._text_cache[o] for o in options
        ])

    def score(self, img: Image.Image, options: list[str]) -> dict:
        """
        Calculate the probability of each answer option for an image.

        Return cached results if available. Otherwise, generate image
        and text embeddings, calculate similarity scores, and apply
        softmax to obtain probabilities.
        """

        # --------------------------------------------------------
        # Prepare image and check cache
        # --------------------------------------------------------

        # Apply the same JPEG encoding used by the API models
        # to ensure that all models receive comparable images.
        data = encode_image(img, self.quality)

        # Generate the cache key and corresponding file path.
        key = self._key(data, options)
        path = self.cache_dir / key[:2] / f"{key}.json"

        # Return previously saved results if the image and options
        # have already been scored.
        if path.exists():
            return json.loads(path.read_text())

        # --------------------------------------------------------
        # Generate image embeddings
        # --------------------------------------------------------

        # Reopen the JPEG-encoded image, convert it to RGB,
        # and prepare it for the CLIP model.
        with Image.open(io.BytesIO(data)) as reopened:
            inputs = self.processor(
                images=reopened.convert("RGB"),
                return_tensors="pt",
            ).to(self.device)

        # Generate image embeddings without tracking gradients.
        with self.torch.no_grad():
            feat = projected(
                self.net.get_image_features(**inputs),
                self.dim,
            )

            # Normalize the image embedding to have a length of 1.
            feat = feat / feat.norm(dim=-1, keepdim=True)

            # Calculate cosine similarity between the image and each
            # text embedding, using CLIP's learned scaling factor.
            logits = (
                self.net.logit_scale.exp()
                * feat
                @ self._text_features(options).T
            )

        # --------------------------------------------------------
        # Calculate probabilities and save results
        # --------------------------------------------------------

        # Convert similarity scores into probabilities using softmax.
        # Letter mass is always 1.0 because CLIP directly scores
        # the provided options instead of generating answer letters.
        out = {
            "probs": softmax(logits[0].float().cpu().numpy()),
            "letter_mass": 1.0,
            "served_model": self.hf_id,
        }

        # Create the cache directory and save the scoring results.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))

        return out