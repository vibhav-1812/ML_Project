"""
This file implements scoring for local vision-language models using
first-token letter probabilities, similar to the GPT-4o scorer.

The model receives an image and a set of lettered answer options.
Instead of generating a response, a single forward pass is used to
obtain the probability distribution of the next token.

The probabilities of tokens representing the offered answer letters
are extracted and normalized to obtain a probability for each option.

Letter mass represents the total probability assigned to the answer
letters before normalization. A low letter mass indicates that the
model may not be following the requested single-letter answer format.

The scorer supports compatible Hugging Face vision-language models,
including Ministral, Qwen VL, and Gemma. It also supports optional
4-bit quantization to reduce memory usage.

Images undergo the same JPEG encoding as the API models to ensure
a fair comparison. Scoring results are cached on disk to avoid
repeated model inference.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from .scoring import LETTERS, build_prompt, encode_image


# Used to distinguish cached results if the prompt format changes.
PROMPT_VERSION = "v1"


def letter_token_ids(
    tokenizer,
    n_options: int,
) -> dict[str, list[int]]:
    """
    Find all token IDs that represent each offered answer letter.

    Different tokenizers may represent the same letter differently,
    depending on surrounding spaces or other formatting.
    """

    # Determine which answer letters are needed.
    wanted = set(LETTERS[:n_options])
    out: dict[str, list[int]] = {L: [] for L in wanted}

    # Scan the tokenizer vocabulary to find all tokens that
    # represent a single answer letter.
    for tok, idx in tokenizer.get_vocab().items():

        try:
            s = tokenizer.convert_tokens_to_string([tok]).strip().upper()

        except Exception:  # noqa: BLE001
            # Some tokenizers cannot convert certain byte tokens.
            continue

        # Store tokens that match one of the offered answer letters.
        if len(s) == 1 and s in wanted:
            out[s].append(int(idx))

    # Check that every answer letter has at least one matching token.
    missing = [L for L, ids in out.items() if not ids]

    if missing:
        raise RuntimeError(
            f"tokenizer has no single-letter token for {missing}; "
            "this model cannot be scored by first-token letter probability"
        )

    return out


class LocalVLMScorer:
    """
    Score images using the next-token probabilities of a local
    vision-language model.

    Uses the same score(image, options) interface as GPTScorer
    so that it works with the existing experiment pipeline.
    """

    def __init__(
        self,
        model: str,
        hf_id: str,
        cache_dir: str | Path = "results/raw/cache",
        jpeg_quality: int = 95,
        load_in_4bit: bool = False,
        dtype: str = "bfloat16",
        device: str | None = None,
        n_options: int = 5,
        max_image_side: int | None = None,
        processor_kwargs: dict | None = None,
    ):

        # Import dependencies only when the local scorer is initialized.
        import torch
        from transformers import AutoConfig, AutoProcessor

        # Prevent applying 4-bit quantization to a model that already
        # contains quantized weights.
        if load_in_4bit and getattr(
            AutoConfig.from_pretrained(hf_id),
            "quantization_config",
            None,
        ):
            raise SystemExit(
                f"{hf_id} already ships quantised weights, "
                "so 4-bit loading cannot be applied on top of them. "
                "Point hf_id at the BF16 release of the same model "
                "(Mistral publishes one per Instruct variant, "
                "suffixed -BF16) and rerun."
            )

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
        self.four_bit = load_in_4bit
        self.max_side = max_image_side

        # Create a model-specific path for cached scoring results.
        self.cache_dir = Path(cache_dir) / model

        # --------------------------------------------------------
        # Configure model loading
        # --------------------------------------------------------

        # Set the numerical precision used by the model.
        kwargs: dict = {
            "dtype": getattr(torch, dtype),
        }

        # Configure optional 4-bit quantization to reduce memory usage.
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=getattr(torch, dtype),
                bnb_4bit_use_double_quant=True,
            )

            # Automatically assign model components to available devices.
            kwargs["device_map"] = "auto"

        # --------------------------------------------------------
        # Load model and processor
        # --------------------------------------------------------

        # Load the processor used to prepare images and text prompts.
        self.processor = AutoProcessor.from_pretrained(
            hf_id,
            **(processor_kwargs or {}),
        )

        # Load the model using a compatible transformers model class.
        self.net = self._load(hf_id, kwargs)

        # Move non-quantized models to the selected device.
        # Quantized models already use automatic device placement.
        if not load_in_4bit:
            self.net = self.net.to(self.device)

        # Switch the model to evaluation mode for inference.
        self.net.eval()

        # Find the token IDs corresponding to each answer letter.
        # This is done once during initialization and reused for all images.
        tok = getattr(self.processor, "tokenizer", self.processor)
        self.letter_ids = letter_token_ids(tok, n_options)

    @staticmethod
    def _load(hf_id: str, kwargs: dict):
        """
        Load the model using a compatible transformers auto class.

        Different vision-language models and transformers versions
        may require different model classes.
        """
        import transformers

        # Store loading errors in case none of the classes work.
        errors = []

        # Try the newer image-text model class first, followed by
        # older or more general model classes.
        for name in (
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForCausalLM",
        ):

            # Skip classes that are unavailable in the installed version.
            cls = getattr(transformers, name, None)

            if cls is None:
                continue

            # Attempt to load the model using the current class.
            try:
                return cls.from_pretrained(hf_id, **kwargs)

            except Exception as e:  # noqa: BLE001
                errors.append(f"{name}: {type(e).__name__}: {e}")

        # Report all loading errors if no compatible class was found.
        raise RuntimeError(
            "could not load "
            + hf_id
            + " with any auto class:\n  "
            + "\n  ".join(errors)
        )

    def _key(self, image_bytes: bytes, options: list[str]) -> str:
        """
        Generate a cache key based on the model, prompt version,
        quantization setting, image content, and answer options.
        """

        # Combine the inputs used to identify a cached scoring result.
        blob = json.dumps({
            "m": self.hf_id,
            "pv": PROMPT_VERSION,
            "q4": self.four_bit,
            "img": hashlib.sha1(image_bytes).hexdigest(),
            "opt": options,
        })

        # Hash the combined inputs to create a cache filename.
        return hashlib.sha1(blob.encode()).hexdigest()

    def _inputs(self, img: Image.Image, options: list[str]):
        """
        Prepare the image and answer options in the model's chat format.

        The prompt ends where the model would begin generating its
        answer, allowing the next-token probabilities to be extracted.
        """

        # Build the same multiple-choice prompt used by the API models.
        prompt = build_prompt(options)

        # Format the image and text as a user message.
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Apply the model-specific chat template and include the
        # generation prompt so the model is ready to answer.
        try:
            text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )

        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"{self.hf_id} has no usable chat template: {e}"
            ) from e

        # Process the image and text into tensors for model inference.
        return self.processor(
            text=[text],
            images=[img],
            return_tensors="pt",
        )

    def score(self, img: Image.Image, options: list[str]) -> dict:
        """
        Calculate the probability of each offered answer letter.

        A single forward pass is used to obtain next-token probabilities
        without generating a full response. The probabilities of the
        answer letters are extracted, normalized, and cached.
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
        # Prepare model inputs
        # --------------------------------------------------------

        # Reopen the JPEG-encoded image and convert it to RGB.
        with Image.open(io.BytesIO(data)) as reopened:
            im = reopened.convert("RGB")

            # Resize the image if a maximum image size is configured.
            # Thumbnail preserves the original aspect ratio.
            if self.max_side:
                im.thumbnail((self.max_side, self.max_side))

            # Prepare the image and answer options for inference.
            inputs = self._inputs(im, options)

        # Move input tensors to the same device as the model.
        # Leave non-tensor values unchanged.
        inputs = {
            k: (v.to(self.net.device) if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }

        # --------------------------------------------------------
        # Calculate next-token probabilities
        # --------------------------------------------------------

        # Perform a single forward pass without tracking gradients.
        # Only the logits at the final token position are needed
        # because they predict the next token.
        with self.torch.no_grad():
            logits = self.net(**inputs).logits[0, -1].float()

        # Convert logits into probabilities across the entire vocabulary.
        probs = self.torch.softmax(logits, dim=-1)

        # Sum the probabilities of all token variations that
        # represent each offered answer letter.
        raw = [
            float(probs[self.letter_ids[L]].sum())
            for L in LETTERS[:len(options)]
        ]

        # Calculate the total probability assigned to the answer letters
        # before normalization.
        mass = sum(raw)

        # Normalize the answer probabilities so they sum to 1.
        # If no probability is assigned to the answer letters,
        # use a uniform distribution to avoid division by zero.
        norm = (
            [r / mass for r in raw]
            if mass > 0
            else [1.0 / len(options)] * len(options)
        )

        # --------------------------------------------------------
        # Save scoring results
        # --------------------------------------------------------

        # Store the normalized probabilities, original letter mass,
        # and the Hugging Face model identifier.
        out = {
            "probs": norm,
            "letter_mass": mass,
            "served_model": self.hf_id,
        }

        # Create the cache directory and save the scoring results.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))

        return out