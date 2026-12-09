# Which models can this method actually be applied to?

Audited 2026-11-23 to 2026-11-25. The method needs a probability per answer option. For a
generative VLM that means the first output token's log-probabilities over the option letters.
A model that does not expose them cannot be scored at all, at any cost, by any amount of
engineering. This file records what was tried and what came back, because the answer turned out
to be a finding rather than a setup detail.

## Commercial models

| model | logprobs | reachable by a new project | evidence |
|---|---|---|---|
| OpenAI GPT-4o | yes | yes | in the panel, 7,000 images scored |
| OpenAI GPT-6.2 Astra | no | yes | OpenAI's migration guide instructs callers to omit `logprobs` and `top_logprobs`; the Astra changelog states log probabilities are unsupported |
| OpenAI GPT-6 Astra | no | yes | same |
| Anthropic Claude (all, incl. Opus 5.5) | no | yes | Anthropic's OpenAI-compatibility docs list `logprobs` and `top_logprobs` as "Ignored" and the response field as "Always empty" |
| Google Gemini 3.x, Gemini 4 | no | yes | Google: "Logprobs are not supported on Gemini 3.x and Gemini 4 models"; the parameter is marked deprecated in the Gemini docs |
| Google Gemini 2.5 Pro | yes | NO | 404: "no longer available to new users" |
| Google Gemini 2.5 Flash | yes | NO | 404: same |
| Google Gemini 2.5 Flash-Lite | yes | NO | 404: same |

Reproduce the Google rows with `python scripts/check_gemini.py`.

Of every commercial vision-language model a researcher could obtain access to in November 2026,
exactly one can be evaluated by first-token letter probability: GPT-4o, released in 2024. Every
current frontier model from all three major providers either never exposed token probabilities or
has had them removed, and the one Google line that still returns them was closed to new projects
sometime before 2026-11-25.

## Open-weight models

Running the weights locally sidesteps the question entirely: the logits are right there. This is
why the open models are not a budget substitute in this study. They are the only substrate on
which the method remains reproducible at all.

| model | status |
|---|---|
| Ministral 3 3B Instruct (BF16 repo, 4-bit load) | in the panel, 7,000 images scored |
| Ministral 3 8B Instruct (BF16 repo, 4-bit load) | queued |
| Ministral 3 14B | will not fit 8 GB VRAM at any precision |
| Qwen 3.5 VL | queued, repo ID to be fixed |
| Gemma 4 | queued, repo ID to be fixed; confirm the variant is multimodal |
| CLIP ViT-B/32, ViT-L/14 | in the panel; contrastive baselines, not VLMs |

## Why this matters for the paper

Embodied planners that decide when a robot should ask for help (KnowNo, LAP, Introspective
Planning and others) are built on conformal prediction over token probabilities. That machinery is
quietly becoming inapplicable to the models those systems would actually be deployed on. Three
providers have moved the same way within roughly fifteen months, apparently independently.

Two consequences, both of which belong in the discussion rather than the limitations:

1. Work in this line is being pushed onto open-weight models whether or not authors intend it.
2. A guarantee that cannot be computed on the deployed model is not a guarantee. If the field
   wants calibrated abstention from commercial VLMs, the probabilities have to be part of the
   API contract, and right now they are being withdrawn from it.

## Caveat

Availability is a moving target and was checked from one account on the dates above. Access tiers
differ, and an organisation with existing Gemini 2.x usage may still reach those models. The claim
is specifically about what a new project can obtain.
