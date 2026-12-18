# Width, patch size and the brightness shortcut

## Question

If a clean tile and its simulated damaged copy have the same global brightness, can a larger transformer or a finer patch grid find the mark on unseen designs? The original negative-mean-intensity rule won every matched pair on both datasets. The earlier ViT scored a shaded clean view above its original in 91.3% of grouped pairs. See [the control experiment](QUALITY.md).

## Results from the T4

All 12 runs completed in 77.7 measured minutes. The 8-pixel patch grid improved mean simulated test AUROC by **0.083 at width 192** and **0.093 at width 276**. Increasing width did not improve the mean at either patch size. The two interventions also change training time. All comparisons here concern training from scratch on simulated defects.

| Width | Patch | Encoder weights | Epochs per seed | Mean validation | Mean test ± SD | Recall | False alarms | Mean minutes |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 192 | 16 | 5,493,696 | 600 / 600 / 600 | .555 | .566 ± .011 | 9.0% | 5.2% | 2.2 |
| 276 | 16 | 11,235,684 | 400 / 400 / 540 | .542 | .542 ± .044 | 8.3% | 5.7% | 2.6 |
| 192 | 8 | 5,403,840 | 560 / 600 / 600 | .631 | .648 ± .080 | 22.4% | 5.2% | 8.4 |
| 276 | 8 | 11,106,516 | 600 / 600 / 580 | .617 | .635 ± .071 | 17.0% | 4.7% | 12.7 |

![Test rankings by patch size](results/vit_figures/test_auc.png)

The 95% group bootstrap intervals for the patch-size gains are [0.061, 0.104] and [0.064, 0.122]. For width 276 minus 192 at patch size 8 the difference was −0.014 [−0.034, 0.007]. These are conditional on the fitted seeds. At width 192, seed 23 actually scored lower with small patches. Only three seeds were run. We cannot infer a universally optimal width.

The validation-selected 192/8 configuration reached 0.648 test AUROC. Shading a clean image produced 0.500 AUROC and a mean absolute probability change of 0.00004. Marked images with their mean restored retained 0.648 AUROC. The global shading cue no longer separated the classes in this check. The selected model still missed about 178 of 229 simulated marks on average. The industrial check reached 35.3% recall at 11.1% false alarms. These findings do not justify automatic inspection or a claim of paid labels saved.

[Raw records](results/vit_grid/) · [Per-run scores](results/vit_grid_runs.csv) · [Means](results/vit_grid_means.csv) · [Paired contrasts](results/vit_grid_contrasts.csv) · [Validation histories](results/vit_grid_curves.csv) · [Input audit](results/vit_grid_data.csv) · [Learning curves](results/vit_figures/curves.pdf)

## Experimental design

- Cross widths 192 and 276 with 16- and 8-pixel patches on 96 × 96 images. Twelve transformer blocks, three heads and MLP expansion four stay fixed. Each encoder starts with random weights. Both widths use exactly the same class-token readout architecture with a single logit. Width 276 approximately matches ResNet-18 in encoder count. We did not run a new ResNet comparator.
- Use the perceptually grouped corpus from [FIELD.md](FIELD.md) with 1,074 training backgrounds, 230 validation backgrounds and 229 test backgrounds. Draw 512 distinct training surfaces per seed (11, 23 and 47), identically across configurations. Each surface generates a clean view and a freshly simulated marked view with common rotations, flips, gain, channel offsets and directional lighting. One rendered mark does not correspond to a paid expert judgment. The 50 reused industrial images supply a separate exploratory check.
- The corrected dataset is a deterministic input transform plus a seeded training renderer. Raw licensed files and older benchmarks remain unchanged. On **every** view, after augmentation, subtract each RGB channel's own spatial mean and divide by its spatial standard deviation with a floor of 1e-5. Apply the identical normalization to validation, test, transfer and brightness controls. This removes global positive affine shifts up to floating point error and the scale floor. It does not remove nonlinear shadows, clipping, local contrast differences or other renderer artifacts.
- Check mean brightness before and after the transform. We report continuous floating point residuals as well as the score rounded to four decimal places. Test matched shading and brightness restoration on model outputs. With nearly equal predictions, a tiny numerical perturbation can flip a paired win. Measure the mean absolute probability shift alongside the ranking.
- Each update contains 64 paired backgrounds and 128 images. A nominal epoch is 512 images or four updates. A complete traversal of all 512 background pairs takes two nominal epochs. This matches image counts across configurations. The paired sample count and update count differ from the previous 32-image training protocol.
- Minimize mean binary cross-entropy plus half the pairwise logistic loss. For clean and marked logits c and m, the pair term is softplus(c − m). This encourages higher scores on the marked counterpart while retaining an independent detection score at inference. AdamW uses gradient clipping at 1, weight decay 0.05 on eligible weights, 120 warmup updates to 0.0003, then cosine decay toward 0.000003 at update 2,400.
- Evaluate every 20 epochs. Train at least 400 and at most 600 epochs, stopping after 120 epochs without a strict validation AUROC improvement once eligible. Keep the earliest maximum. Report actual epochs, the checkpoint selected and elapsed time including compilation, evaluation and replay. Subsequent seeds can reuse a compiled step. Timings reflect this run order on the T4. The 8-pixel configuration has 145 tokens including the class token versus 37, so equal image budgets do not imply equal compute.

## Decision rule and uncertainty

Select a configuration by mean validation AUROC. Independently select each run's cutoff using the largest validation false-positive rate no greater than 5%, following the [published evaluator](v2/adapt.py). Preserve it on simulated and industrial test data. Report recall, false alarms, AUROC, average precision and standardized partial AUROC through 5% false positives. The inspection target is at least 90% recall and at most 5% false alarms.

For paired differences in simulated test AUROC, compare each marked score to every clean score with half credit for ties. Average comparison matrices over matched seeds. Resample whole test design groups 5,000 times with replacement (seed 42), weighting both matrix axes together. Report 2.5th and 97.5th percentiles. The intervals condition on these three trained seeds and exclude model-selection uncertainty. The four contrasts are exploratory. The old test data have already been examined.

## Reproduction

Use the [repository environment](README.md) and [field preparation steps](FIELD.md). The training code uses JAX and Optax. Colab needs a GPU-enabled JAX install. Commands run in the repository root.

~~~bash
# After generating data/field96.npz, check the corrected dataset on CPU
JAX_PLATFORMS=cpu python -m field.grid_data
# Train the grid in an empty output directory on the accelerator
JAX_PLATFORMS=cuda python -m field.width
# Rebuild results from the archived per-image scores, no GPU required
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m field.grid_report
JAX_PLATFORMS=cpu python -m field.grid_plot
make test
~~~

The trainer resumes from completed JSON records. Move existing results/vit_grid aside before an independent full replication. Each record includes the source hash, device, library versions, seed, learning curves, per-image scores and brightness controls. The best weights were retained in memory for scoring. The stored results allow score verification. Regenerating weights requires training.
