# Road centrelines from satellite tiles (HOTOSM African Highway Segmentation, Zindi)

Competition: [HOTOSM African Highway Segmentation Challenge](https://zindi.world/competitions/hotosm-african-highway-segmentation), run by the Humanitarian OpenStreetMap Team on Zindi, 17 November to 13 December 2026.

## The task

Given high-resolution satellite and aerial image tiles, predict the road network as centreline geometry. Submissions are WKT `MultiLineString` per tile. The leaderboard scores a weighted average of three centreline metrics (0 to 1, higher is better), and it is computed on imagery from regions and sources that are not in the training data, so the model has to generalise across terrain, surface, vegetation and image quality rather than memorise one city. External data and pretrained weights are allowed if disclosed.

## What I built

A U-Net segmentation model, then vectorised the mask into lines.

- **Model**: `segmentation_models_pytorch` U-Net with an ImageNet-pretrained ResNet-101 encoder, 512x512 tiles, batch 4, 12 epochs, AdamW at 3e-4 with OneCycle, BCE + Dice loss.
- **Targets**: rasterised the labelled WKT lines with a 5-pixel pen, then resized to the tile.
- **External data**: SpaceNet 3 road chips for Khartoum (openly licensed), repeated three times per epoch as extra training tiles. This is disclosed in the challenge chat, as the rules require.
- **Augmentation**: 90-degree rotations, horizontal flips, brightness and contrast jitter.
- **Validation**: a fixed 10 percent holdout of the labelled tiles, mask F1 swept over thresholds 0.2 to 0.6, and the better of the last and best checkpoints chosen on that sweep.
- **Inference**: 4-way test-time augmentation (identity, horizontal flip, 90-degree rotation, both). The probability map is resized back to the original tile size, thresholded, skeletonised (Zhang-Suen thinning implemented with numpy), small connected components under 12 pixels dropped, remaining skeleton traced into polylines, simplified at 0.6 pixels, capped at 4096 vertices per tile, and written out as WKT.

## Result

- **Best public score: 0.48283** (submission `BtuyLQr4`, 12 December 2026).
- Public leaderboard rank: **346**. 18 of 80 allowed submissions used.
- Previous best on the same pipeline was 0.48225.

An honest note on validation: the holdout mask F1 was a poor guide to the leaderboard. The run that scored 0.48283 had a *worse* holdout score (0.3738) than the run it beat (0.3762), because a fresh encoder trained for more epochs helped on unseen regions while hurting the in-region holdout. After that I stopped treating the holdout as a selector and used it only to pick the threshold and checkpoint.

## The ensembling plan

A second run with the same recipe but seed 7 is trained as a twin of the model in this repo. Inference averages the TTA probability maps of both models before the skeletonising step, which should reduce the variance in thin-road predictions where a single model flickers between one and two lines. Both scripts are in this repo. The ensemble was still being scored when this was written, so no ensemble number is claimed here.

## Files

- `train_unet_r101_seed42.py` - the run that scored 0.48283 (seed 42).
- `train_unet_r101_seed7.py` - the seed 7 twin, identical except for the seed.
- `requirements.txt`

Both scripts were run as private Kaggle kernels (GPU T4) with the competition data and the SpaceNet chips attached as datasets. Paths at the top of each script point at `/kaggle/input`; change `find_data()` if you run them somewhere else.

## What I would do next

- Train at 1024 pixels or with overlapping tile inference, since thin roads at 512 pixels lose a lot in the downsampling.
- Replace the 5-pixel pen rasterisation with a distance-transform target so the loss weights the centre of the road, not the edge.
- Keep the vectoriser but tune the minimum component length per region instead of using a single 12-pixel cut.
