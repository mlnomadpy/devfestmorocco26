# Does the choice of pretraining task survive a change of backbone?

The [compact screen](V2.md) led to [a focused masked-color comparison](SCALE.md). This third experiment crosses all 25 training objectives with both unmodified full backbones. Its primary question is whether the **same labels** yield a better inspection decision after pretraining. A second question is how well the order of objectives transfers from convolution to attention.

## Design and training budget

- Train from random initialization on the same 2,148 images at 96 × 96. The renderer supplies simulated marks. We hide the labels during pretraining. Never treat these as verified cracks on handmade tiles. The folds, image preparation and limits on distribution are in [DATA.md](DATA.md).
- Cross 11,176,512-parameter ResNet-18 and 5,493,696-parameter ViT-Tiny/16 with the objectives below and seeds 11, 23 and 47. Counts exclude disposable heads. A seed pairs the initialization within each backbone, shuffle and subsets across methods.
- Use 200 independently shuffled epochs of 33 full batches of 64, dropping the random remainder of 36. This is 6,600 optimizer updates per encoder and 990,000 across 150 encoders. Match updates, not seconds or FLOPs. Different objectives require different numbers of views, teachers and passes. The elapsed trace includes compilation and any reclustering. Compare steady-state epoch times separately.
- JAX runs a compiled scan over each epoch. AdamW uses global gradient clipping at 1, weight decay 0.05 on eligible matrices and kernels, 10 epochs of warmup and cosine decay to 1% of peak. Peaks are 0.0006 for ResNet and 0.0003 for ViT. Use the **last student** for every objective. This differs from the focused study's pretraining checkpoint rule and head. Never pool those runs.
- On the same nested 32, 128 and 512 labels, fit a standardized frozen logistic probe with 1,000 gradient steps, then independently fine-tune the full network twice for 150 epochs with batches of 32. The primary comparison matches the scratch peak. The sensitivity analysis uses one third of that peak. This gives 450 probes and 900 supervised fits (945,000 supervised updates). Reuse the 18 matching scratch controls from [scale](results/scale/). No trial-specific hyperparameter search.
- Record validation AUROC every ten supervised epochs. Keep the earliest maximum. Evaluate the lowest validation threshold admitting at most 5% false alarms on 230 validation pairs. Apply that threshold unchanged to 229 unseen pairs and 50 MVTec AD industrial tiles. Validation labels are an additional shared cost. The test distribution has equal class counts by construction.
- Select by three-seed mean validation AUROC at 512 labels on the matched schedule within each backbone. Report that same method at every budget. Compare against scratch with 5,000 paired background bootstraps conditional on the trained seeds. Report seed SD separately. Spearman correlation measures agreement of the two 25-method test rankings. The test split has been used in earlier studies, so all comparisons are exploratory. The smallest tested budget meeting mean recall ≥90% and mean false alarms ≤5% is the decision endpoint. If either arm never qualifies, savings are undetermined.
- Inspect the final loss trajectory, frozen probe and [geometry diagnostics](v2/adapt.py) together. Effective rank uses the uncentered singular spectrum. Alignment uses horizontal flips. Uniformity uses all distinct validation pairs. A falling pretext loss or high rank alone cannot demonstrate label savings. The schedule is fixed and cannot establish convergence for every method.

## What the names mean

[The JAX losses](matrix/tasks.py) isolate training signals. They are adaptations, not reproductions of foundation-model pipelines. Local heads map the 3 × 3 ResNet grid into four sublocations per cell or use ViT's 6 × 6 patch grid directly. Both predict on 36 locations with 128 channels. Hidden pixels are zeroed before encoding. MAE therefore has no visible-token compute advantage here.

| Signal | Adaptation | Failure to watch |
|---|---|---|
| Generation | AE predicts RGB, GAN trains a discriminator against an MLP generator, DDPM predicts noise at a sampled time. MAE predicts standardized pixels on 27 hidden patches. | Background texture can dominate a thin mark. GAN loss can oscillate. |
| Discrete prediction | BEiT predicts one of 64 mean-color codes on half the grid. 4M predicts one of 16 texture bins. 4M-21 averages texture and color losses. | Coarse bins may erase defects. No independent modalities or learned tokenizer. |
| Latent prediction | I-JEPA predicts a hidden 3 × 3 region from teacher features. V-JEPA uses a shifted still as a synthetic next view. data2vec averages two photometric targets. | No video evidence. Invariance may remove narrow lines. |
| Instance discrimination | SimCLR contrasts batch views. MoCo uses a momentum teacher and a 1,024-entry queue. | Related motifs can become false negatives. |
| Negative-free learning | BYOL and SimSiam use asymmetric prediction with a momentum or stopped target. Barlow Twins targets cross-correlation. VICReg penalizes low variance and covariance. | Check for collapse, noisy batch statistics and nuisance features. |
| Grouping | DeepCluster refreshes 64 assignments every five epochs. SwAV exchanges balanced assignments. | Groups can encode glaze or palette. |
| Distillation | DINO matches teacher distributions. iBOT adds local predictions. DINOv2 adds feature spreading. DINOv3 adds a Gram constraint anchored halfway through training. | Teacher passes cost time. An anchor may preserve shortcuts. |
| Pair matching | CLIP and SigLIP match image-derived color histograms with softmax or sigmoid losses. ALIGN corrupts 20% of pairs in expectation. | No language was observed. Similar histograms make ambiguous pairs. |

## Reproduce from the repository root

Use the [scale environment](SCALE.md) with a CUDA build of JAX for training. The Makefile forces CPU for tests and analysis. Use a clean output directory for independent experiments.

```bash
make prepare
python -c 'from prepare import prepare; prepare(96)'
python -m matrix.run --methods MAE --seeds 11 --out data/trial --weights data/trial-weights
python -m matrix.run
python -m matrix.analyze --partial --check
python -m matrix.analyze --check
make test report
```

The full run skips completed folders. For interruption recovery keep both results/matrix and data/matrix. The runner restores a completed pretraining checkpoint after checking SHA-256 and reuses finished downstream records. Interrupted optimizer stages start over. To distribute independent jobs, partition by --arch, --methods or --seeds and merge disjoint directories. Never run two writers for one cell. Do not mix output from different protocols.

A completed folder holds pre.json with 200 loss and timing rows, frozen.json with three probes and diagnostics, six fine-tuning records with selection traces and scores, and done.json. Raw weights remain outside Git. Each prediction vector contains 460 validation, 458 simulated test and 50 external scores in that order. The partial check audits completed cells only. The strict analysis requires all 1,350 evaluations before writing matrix_runs.csv, matrix_means.csv and matrix_selection.json in results/.

### Ties at the operating point

A saturated sigmoid can assign the maximum probability to more than 5% of validation negatives. If no observed threshold qualifies, the only feasible ROC point flags nothing. We encode its infinite threshold as 2.0, above every possible probability, so JSON retains the same decision. We count the resulting zero recall even if ranking is good. We encountered this while saving a 32-label ResNet fit and restarted that fit from the saved I-JEPA encoder after adding this serialization rule.
