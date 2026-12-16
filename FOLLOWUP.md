# From memorization to a useful inspection test

We kept the original experiment intact and ran a second study. These results measure whether a synthetic mark is present, followed by an external check on the MVTec AD industrial tile test subset. There are still no labeled workshop defects in this dataset. We used the original 96 × 96 rendering grid rather than interpolating the 32 × 32 inputs to 224 pixels.

## Reproduce the follow-up

Use the environment in the README for CPU. For Colab, keep its CUDA-enabled JAX and Optax installation. Run the commands in the repository root. The results record which JAX version and device produced them. Keep local credentials outside the repository and do not publish the images.

```bash
make prepare
python -c 'from prepare import prepare; prepare(96)'
python resolution.py --overfit
for size in 32 96; do
  python resolution.py --size "$size" --seeds 11 23 47
  python resolution.py --size "$size" --seeds 11 23 47 --paired
done
python longer.py --out data/rerun --epochs 100 --seeds 11 23 47
```

The 32-example sanity check disables flipping. At 100 epochs the seed 11 model reached training AUROC 1.000 and validation AUROC 0.514. This verifies that the model can fit a tiny subset. It also illustrates why fitting the training set cannot settle the question.

## Study A · Resolution and paired examples

The convolutional model has five GELU blocks with 24, 32, 48, 64 and 64 channels, channel normalization and strides 2, 2, 2, 1, 1. A pointwise linear layer scores positions and a smooth maximum pools the scores. We used AdamW with a cosine schedule starting at 0.001, gradient clipping at 2, horizontal flips, batch size 32 and 100 epochs. We checked validation AUROC at epochs 1, 5 and every tenth epoch, retaining the best checkpoint. We selected the lowest validation threshold that keeps false alarms at or below 5%. A new test set may exceed this cap.

- Independent training uses 512 distinct backgrounds and one balanced version per background. It minimizes binary cross-entropy.
- Paired training uses both versions of 256 backgrounds. We shuffle complete pairs and apply the same flip within each pair. We add softplus(original logit − marked logit) to the mean classification loss. This rewards a larger score for a mark on the same pattern. At inference, the model receives a single image.
- Both use 512 labels. Pairing changes background diversity, batch construction and the loss together. We cannot attribute any improvement to a single change. Real paired acquisition can cost extra. The synthetic generator can also leave shortcuts.

## Study B · Longer pretraining

Each of nine compact objective implementations trains for 100 epochs of 67 batches of 32, shuffling 2,148 unlabeled training examples each epoch and dropping the final four. Each pass sees only training backgrounds. The 48-dimensional encoder gets a 12 × 12 grid of 8 × 8 RGB patches and a learned spatial 3 × 3 convolution before the global mixer. It differs from both the pilot and the supervised CNN. MAE masks 75% of positions and the other masked objectives hide half. See METHODS.md for method-specific simplifications. We use AdamW with five warm-up epochs and cosine decay. Loss histories record each epoch. We retain the final weights for scoring. The random baseline uses identical initial features without training.

We fit frozen probes with nested 32, 128 and 512-label budgets. Weighted cosine k-NN uses 20 neighbors and temperature 0.07. The held-out AUROC and AP measure single-image ranking. Validation features yield RankMe, alignment after a 15% gain on centered pixels, and log uniformity with coefficient 2. All settings are exploratory and share previously inspected splits. Repeated evaluations on the same small industrial sample cannot establish generalization to Fès.

The separate output directory forces fresh training. By default longer.py skips files with the requested epoch count. To regenerate the published tables from the committed records, run `make test report`. To summarize a fresh run, point the longer input directory in followup_summary.py at the rerun directory. See [the seed-level export](results/followup.csv). The 32-pixel CNN runs used CPU and the 96-pixel study used a Colab T4. All timings in longer records measure training including first-use compilation, excluding evaluation. Compilation can be reused between seeds. Do not interpret timings as comparable accelerator costs across methods.

## Decision

SimSiam led the nine trained recipes on mean validation AUROC at 512 labels (0.547). We fixed that choice for all budgets. Its simulated test AUROCs were 0.523, 0.527 and 0.541. The corresponding random-feature scores were 0.504, 0.506 and 0.523. The apparent match between SimSiam at 32 labels and random features at 512 does **not** justify claiming 480 saved labels. At 512 labels, SimSiam caught 7.3% of simulated marks and flagged 6.3% of sound examples. On 50 industrial tiles the probe ranked at 0.677 AUROC, an exploratory result on a small reused set.

The paired 96-pixel CNN caught 24.5% with 5.8% false alarms. No recipe met both target rates on average. We cannot estimate a break-even number of workshops without a measured reduction in expert time. A next study should time labeling and pair acquisition on real batches, lock the validation threshold and test on separate production days.
