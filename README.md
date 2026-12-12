# Road centrelines from satellite tiles

[![CI](https://github.com/shimasaid3689-dotcom/hotosm-road-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/shimasaid3689-dotcom/hotosm-road-segmentation/actions/workflows/ci.yml)

A U-Net with an ImageNet-pretrained ResNet-101 encoder predicts a road mask from
satellite tiles, and a vectoriser turns that mask into WKT `MultiLineString`
geometry. This is the entry for the
[HOTOSM African Highway Segmentation Challenge](https://zindi.world/competitions/hotosm-african-highway-segmentation),
run by the Humanitarian OpenStreetMap Team on Zindi, 17 November to 13 December 2026.

## The task

Given high-resolution satellite and aerial image tiles, predict the road network
as centreline geometry. Submissions are WKT `MultiLineString` per tile. The
leaderboard scores a weighted average of three centreline metrics (0 to 1,
higher is better) on imagery from regions and sources that are not in the
training data, so the model has to generalise across terrain, surface,
vegetation and image quality instead of memorising one city. External data and
pretrained weights are allowed if they are disclosed.

## Result

- **Best public score: 0.48283** (submission `BtuyLQr4`, 12 December 2026).
- Public leaderboard rank **346**, 18 of 80 allowed submissions used.
- Previous best on the same pipeline: 0.48225.
- Holdout mask F1 for the 0.48283 run was 0.3738, against 0.3762 for the run it
  beat. See the design notes for what that means.

## How it works

- **Model**: `segmentation_models_pytorch` U-Net, ResNet-101 encoder pretrained
  on ImageNet, 512x512 tiles, batch 4, 12 epochs, AdamW at 3e-4 with OneCycle,
  BCE plus Dice loss.
- **Targets**: the labelled WKT lines rasterised with a 5-pixel pen, then resized
  to the tile with nearest-neighbour sampling.
- **External data**: SpaceNet 3 road chips for Khartoum (openly licensed), each
  chip repeated three times per epoch as extra training tiles. Disclosed in the
  challenge chat, as the rules require.
- **Augmentation**: 90-degree rotations, horizontal flips, brightness and
  contrast jitter.
- **Validation**: a fixed 10 percent holdout of the labelled tiles, mask F1 swept
  over thresholds 0.2 to 0.6, and the better of the last and best checkpoints
  chosen on that sweep.
- **Inference**: 4-way test-time augmentation (identity, horizontal flip,
  90-degree rotation, both). The probability map is resized to the native tile
  size, thresholded, skeletonised with Zhang-Suen thinning, components under 12
  pixels dropped, the skeleton traced into polylines, simplified at 0.6 pixels,
  capped at 4096 vertices per tile, and written out as WKT.

## Repository layout

```
src/roads/
  config.py      training and vectoriser settings, with the submitted defaults
  data.py        CSV reading, the fixed validation split, rasterising, datasets
  model.py       the U-Net, the BCE plus Dice loss, the pretrained builder
  vectorize.py   thinning, skeleton tracing, WKT output, threshold sweep
  inference.py   4-way test-time augmentation
  train.py       training loop, checkpoint selection, metrics.json
  predict.py     submission CSV from one or more checkpoints
  __main__.py    `python -m roads train|predict`
tests/
  test_config.py, test_data.py, test_model.py, test_vectorize.py, test_cli.py
  test_pipeline_contract.py   vectoriser output against the original script
  test_end_to_end.py          a real train and predict run on synthetic tiles
  golden/                     golden vectoriser output, generated from the original script
tools/generate_golden.py      regenerates that golden file
train_unet_r101_seed42.py     the script that produced the 0.48283 submission, kept verbatim
train_unet_r101_seed7.py      the seed 7 twin, kept verbatim
Dockerfile, Makefile, .github/workflows/ci.yml
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision  # or the CUDA build
pip install -e ".[dev]"
```

`requirements.txt` lists the libraries without version pins because the runs
happened on Kaggle's image in December 2026 and pinning it after the fact would
claim a reproducibility I cannot check.

## Tests

```bash
make test        # pytest
make lint        # ruff
make coverage    # pytest with a coverage report
```

The suite needs no GPU, no network and no competition data. The parts that
matter most:

- `test_pipeline_contract.py` compares the packaged vectoriser against
  `tests/golden/vectorize_golden.json`, which `tools/generate_golden.py` produces
  by running the vectoriser from the original script. If the refactor ever
  changes the geometry that was submitted, this test fails.
- `test_end_to_end.py` trains for one epoch on four synthetic 64x64 tiles with a
  ResNet-18 encoder and no pretrained weights, then writes and validates a
  submission CSV.
- `test_vectorize.py` and `test_model.py` cover the thinning and tracing
  behaviour and the loss arithmetic directly.

## Train

```bash
python -m roads train \
  --data-dir /path/to/zindi \
  --external-dir /path/to/sn3 \
  --out-dir runs/seed42
```

`--data-dir` is the folder holding `Train.csv` and `SampleSubmission.csv`;
`--external-dir` is the folder holding the SpaceNet 3 chips with `images/` and
`masks/`. On Kaggle both are found automatically, so the flags can be left out.
The run writes `last.pt`, `best.pt` and `metrics.json` to the output folder.

Useful flags: `--epochs`, `--size`, `--batch-size`, `--encoder`,
`--encoder-weights none` (train from scratch, useful offline), `--no-external`,
`--limit-train` (smoke runs) and `--time-guard`, which stops training after
29000 seconds so a Kaggle kernel still has time to write a submission.

## Predict

```bash
python -m roads predict \
  --checkpoint runs/seed42/best.pt \
  --metrics runs/seed42/metrics.json \
  --out submission.csv
```

`--metrics` takes the threshold that was chosen on the holdout. Repeat
`--checkpoint` to average the probability maps of several models before the
vectoriser runs, which is the ensemble the two seeds were trained for:

```bash
python -m roads predict -c runs/seed42/best.pt -c runs/seed7/best.pt -m runs/seed42/metrics.json -o ensemble.csv
```

The command asserts that the tile IDs match `SampleSubmission.csv` in order and
that every geometry parses back as a valid `MultiLineString` before it writes.

## Running on Kaggle

Attach the competition data and the SpaceNet 3 chips as kernel datasets, then:

```bash
git clone https://github.com/shimasaid3689-dotcom/hotosm-road-segmentation.git
cd hotosm-road-segmentation
pip install -e .
python -m roads train --seed 42 --out-dir /kaggle/working/runs/seed42
python -m roads predict --checkpoint /kaggle/working/runs/seed42/best.pt \
  --metrics /kaggle/working/runs/seed42/metrics.json --out /kaggle/working/submission.csv
```

GPU T4 was used for the submitted runs. `train_unet_r101_seed7.py` is the same
recipe with seed 7, kept for the twin model.

## Docker

```bash
docker build -t hotosm-roads .
docker run --rm hotosm-roads --version
docker run --rm -v "$PWD:/data" hotosm-roads predict --data-dir /data --checkpoint /data/run/best.pt
docker build --target test -t hotosm-roads:test .   # lints and runs the suite inside the image
```

The image is CPU only and runs as a non-root user. It is for tests, the
vectoriser and small smoke runs. Training the competition model needs a GPU.

## Design notes

**The holdout is not a selector for runs.** The run that scored 0.48283 had a
worse holdout mask F1 (0.3738) than the run it beat (0.3762). A fresh encoder
trained for more epochs helped on unseen regions while hurting the in-region
holdout. After that, the holdout was used only to pick the threshold and the
checkpoint, and candidates were ranked by public score.

**Why the vectoriser is shaped like this.** The 5-pixel pen gives the loss enough
positives per tile at 512 pixels. The 12-pixel minimum component removes isolated
mask speckle that would otherwise become dozens of one-vertex lines. The 4096
vertex cap keeps a single tile from dominating the submission size. Simplifying
at 0.6 pixels keeps the centreline within half a pixel of the skeleton, which is
inside the tolerance the metrics use.

**External data.** SpaceNet 3 Khartoum chips, openly licensed, declared in the
challenge discussion before they were used. The K-12 rules that forbid uploading
competition data to hosted chat models were respected throughout; no tile was
sent to a chat service.

## Provenance

`train_unet_r101_seed42.py` and `train_unet_r101_seed7.py` are the exact scripts
that produced the submitted scores, kept unchanged. The `roads` package is a
refactor of the same pipeline: the vectoriser is checked against those scripts by
`tests/test_pipeline_contract.py`, and the training loop keeps the same order of
operations, the same seeds and the same checkpoint selection. Run
`make golden` to regenerate the golden file after a deliberate change to the
vectoriser.

The competition data is not in this repository. Download it from Zindi after
accepting the challenge rules.

## What I would do next

- Train at 1024 pixels or with overlapping tile inference, since thin roads at
  512 pixels lose a lot in the downsampling.
- Replace the 5-pixel pen rasterisation with a distance-transform target so the
  loss weights the centre of the road, not the edge.
- Keep the vectoriser but tune the minimum component length per region instead of
  using a single 12-pixel cut.
