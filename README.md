# Does Confidence Survive? Conformal Prediction Guarantees for VLMs Under Image Corruption

- Study of whether the coverage guarantee of conformal prediction still holds when a vision-language model is given a corrupted image.
- The model picks a room from five options, the way a robot might pick an action.
- Corruptions used: noise, pixelation, blur, colour loss, content mixing, fisheye.
- Six models are compared on the same images and the same corruptions.
- Authors: Viren Agarwal, Vibhav Podar.

## The question

- Fit a conformal threshold on clean images.
- Keep that threshold fixed.
- Test it on corrupted versions of images the model has not seen.
- Measure two things: how often the true answer is in the set, and how big the set is.
- A model can miss the target in two ways. It can return nothing, or it can return almost everything.

## What we found

- All six models reach at least 90% coverage on clean images.
- 57 of the 72 corrupted model-condition pairs fall below the 90% target.
- GPT-4o drops to 23.2% coverage under the heaviest noise, while still getting 50.6% of answers right. Most of the loss is empty sets.
- Gemma 4 E2B holds 96.0% coverage under the same noise, but returns 4.67 of the 5 options on average, so the set rules almost nothing out.
- Which way a model fails depends on whether its clean accuracy is above or below the target you ask for.
- Models whose accuracy sits closest to the target produce the most confident wrong answers.

## Models

| config name | model | clean calibration accuracy |
|---|---|---|
| `gpt-4o` | GPT-4o | 94.8% |
| `qwen3-vl-4b` | Qwen3-VL 4B Instruct | 90.4% |
| `clip-vit-large-patch14` | CLIP ViT-L/14 | 88.4% |
| `clip-vit-base-patch32` | CLIP ViT-B/32 | 86.4% |
| `ministral-3-3b` | Ministral 3 3B Instruct | 85.2% |
| `gemma-4-e2b` | Gemma 4 E2B it | 74.0% |

## Layout

- `configs/` holds `experiment.yaml`, the only place settings live.
- `src/` holds the dataset, corruptions, partners, conformal, grid and report modules.
- `src/` also holds one scorer per provider: `scoring.py` for GPT-4o, `gemini_scorer.py`, `local_vlm.py` for Ministral, Qwen and Gemma, and `clip_scorer.py`.
- `scripts/` holds the entry points. See Pipeline below.
- `splits/` holds the committed manifest. This is the source of truth for which images and options are used.
- `tests/` holds the unit tests.
- `results/` holds the screening records, saved probabilities, per-model summaries, sweeps, robustness checks, cross-model comparisons and figures.
- `docs/dropped_corruptions.py` is kept for reference. The pipeline does not use it.
- `data/` holds the datasets and is gitignored. Never commit images or corrupted copies.

## Corruptions

- Severity is a percent of each family's hardest usable setting, written `family:severity`, for example `pixelate:75`.
- 100 is the hardest level that still looks like a room.
- Percentages compare within a family only. They do not mean equal damage across families.
- The frozen grid of 12 conditions is in `configs/experiment.yaml`. Not every family uses every level.
- Corrupted images are rebuilt on demand from the seed and are never saved.
- Details are in `src/corruptions.py`.

What the levels 25 / 50 / 75 / 100 mean:

- `gaussian_noise`: sigma 0.20 / 0.40 / 0.60 / 0.80
- `pixelate`: resolution kept 50% / 25% / 12.5% / 6.25%
- `defocus_blur`: disk radius 3.5 / 7 / 10.5 / 14 px
- `blur_gray`: the same blur, then grayscale
- `cutmix`: 7.5% / 15% / 22.5% / 30% of the frame from another room, label stays the base room
- `mixup`: weight 0.10 / 0.20 / 0.30 / 0.40 of another room, label stays the base room
- `fisheye`: barrel distortion k = 0.5 / 1 / 2 / 4
- `grayscale`: level 100 only, used as a control

## Pipeline

```bash
python scripts/check_env.py                    # environment check
python scripts/prepare_indoor67.py             # after downloading the data, see Data
python scripts/build_splits.py                 # once, then commit splits/indoor67_seed0.json
python scripts/run_pilot.py                    # clean pilot on the 100 pilot images
python scripts/pilot_screen.py                 # corruption screening, pilot images only
python scripts/run_grid.py                     # calibration and test, clean only
python scripts/analyze.py                      # calibrate, report coverage, pass or fail
python scripts/run_grid.py --all               # every corruption condition on the test split
python scripts/sweep_alpha.py                  # does the finding survive other targets?
python scripts/robustness.py                   # how much depends on which photos were drawn?
```

- `sweep_alpha.py` and `robustness.py` read saved probabilities only, so they cost nothing and need no API key.
- Every model call is cached on disk in `results/raw/cache`, which is gitignored, so reruns cost nothing.

## Running another model

- Another model reuses the same manifest, corruptions and procedure. Only `--model` changes.

```bash
pip install -r requirements-clip.txt
python scripts/run_grid.py --model clip-vit-base-patch32          # clean only, as a smoke test
python scripts/run_grid.py --model clip-vit-base-patch32 --all
python scripts/analyze.py  --model clip-vit-base-patch32
```

- With two or more models scored, compare them on equal footing:

```bash
python scripts/compare_models.py            # each model at its own accuracy minus 5 points
python scripts/compare_models.py --fixed    # every model at the single target in the config
```

- The matched run is the fair comparison, because a single fixed target lands above some models' accuracy and below others', which changes how the sets behave for reasons that have nothing to do with robustness.
- The fixed run is what a practitioner would actually see.
- Both write a CSV and two figures.

## Setup, Windows and VS Code

- Needs Python 3.10 or newer.

```powershell
git clone https://github.com/Viren07/MLProject.git
cd MLProject
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your OPENAI_API_KEY in .env
python scripts/check_env.py
```

- Git Bash, the default terminal in many VS Code setups, needs different commands:

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env        # then put your OPENAI_API_KEY in .env
python scripts/check_env.py
```

- Check the venv is active. `which python` should point inside `.venv`, and your prompt should show `(.venv)`.
- If PowerShell blocks activation, run this once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
- In VS Code, install the recommended extensions when prompted, then press `Ctrl+Shift+P`, choose "Python: Select Interpreter", and pick `.venv`.

## Setup for each model type

- CLIP needs no API key and runs on a laptop CPU: `pip install -r requirements-clip.txt`
- Local VLMs, meaning Ministral, Qwen and Gemma: `pip install -r requirements-local-vlm.txt`, after installing a CUDA build of torch.
- On Windows the default torch from PyPI is CPU-only, so replace it:

```bash
pip uninstall -y torch
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.cuda.is_available())"
```

- Local VLMs were run in 4-bit on a laptop RTX 4070 with 8 GB of VRAM, about 6.4 GB of it free.
- 8B models did not fit in that memory. See Models we could not score.

## Data

- Task: 5-option room recognition on MIT Indoor67, from Quattoni and Torralba, CVPR 2009.
- The model sees one image and picks the true room from options A to E.
- The dataset page says only "The images provided here are for research purposes only." There is no formal licence.
- Never commit or redistribute the images or any corrupted copies. `data/` is gitignored. Only the manifest in `splits/` is committed.
- The download is about 2.6 GB. The MIT link is unreliable, so use the Hugging Face mirror, which has the same 15,620 images and 67 classes:

```bash
hf download Voxel51/IndoorSceneRecognition --repo-type dataset --local-dir data/indoor67_raw
python scripts/prepare_indoor67.py
```

- That builds `data/indoor67/Images/<class>/*.jpg`.
- Build the splits once with `python scripts/build_splits.py`, then commit the file.
- That creates `splits/indoor67_seed0.json` with 100 pilot, 500 calibration and 500 test images, all disjoint.
- The manifest is the source of truth for which images and options are used.
- Do not rebuild the manifest once results exist. Random streams can differ between numpy versions.
- The official Train and Test lists are not used, because calibration and test have to be exchangeable draws from one pool.
- Distractors are `confusable`, meaning up to 4 rooms from the same family, topped up from outside if the family is small.
- On the 100-image pilot GPT-4o scored 97% with mixed distractors and 96% with confusable ones, so difficulty barely moved. Confusable was kept because the errors are more informative.
- Run the tests with `python -m pytest`

## Models we could not score

- The method needs first-token probabilities over the answer letters, and not every model exposes them.
- GPT-6.2 and every Claude model do not return token log-probabilities.
- Gemini 3.x and later reject the log-probability parameter.
- Gemini 2.5 does return them, but was not available to the account used for this work, so no Gemini results exist. `src/gemini_scorer.py` and `scripts/check_gemini.py` are kept because the code works.
- Ministral 3 8B, Qwen3-VL 8B and Gemma 4 E4B did not fit in the available GPU memory.

## Adding a model

- Add a block under `models:` in `configs/experiment.yaml`, then run the same commands with `--model`.
- Every model sees the same frozen 12 conditions and the same manifest.
- Four providers are supported: `openai` and `gemini` read first-token logprobs over the answer letters, `local` reads the same quantity from a transformers forward pass, and `clip` takes a softmax over image-text similarity.
- A model that exposes no token probabilities cannot be scored by this method at all.

## Working agreement

- Work on a branch, open a pull request, and have the other person review it. Do not push to `main` directly.
- Settings live in `configs/experiment.yaml`. Do not hardcode them in the code.
- Never commit `.env` or API keys.
- The seed is fixed everywhere so results can be reproduced.

## Status

- All six models are scored on the clean baseline and all 12 corrupted conditions.
- Per-model results are committed for all six in `results/summary_<model>.csv`.
- The paper is written and cites this repository.
