# Does teaching the model where to look help?

[Run records](results/patch/) · [Means](results/patch_means.csv) · [Paired AUROC differences](results/patch_auc.csv) · [Spatial differences](results/patch_contrasts.csv) · [Paper](report/report.pdf)

## Findings

Adding patch loss improved simulated AUROC from 0.755 to 0.847 on ResNet and 0.515 to 0.632 on ViT. Peak hits rose from 54% to 86% and from 13% to 61%. With patch loss, only 24% and 32% of peaks hit the same cells on clean counterfactuals. The fixed center guess hits 34%.

![Three seeds per recipe on unseen simulated test designs](results/patch_figures/source.png)

Repeating the 128 backgrounds raised ResNet AUROC to 0.894. Using all 1,074 training backgrounds reached 0.918, mixing flowers scored 0.919 and mixing industrial tiles scored 0.928. For ViT those numbers were 0.625, 0.605, 0.640 and 0.745. The flower mixture helped ViT relative to tiles alone, with a paired difference of +0.036 and a 95% interval of +0.014 to +0.059. For ResNet that interval includes zero. The flower comparison addresses one source at one mixing ratio.

Both architectures favored the industrial mixture on mean validation AUROC. On simulated test pairs ResNet caught 71.2% at 4.5% false alarms and ViT caught 23.4% at 4.8%. On the industrial sample, ResNet localized 88.2% and alerted on 86.3% of cracks at 6.1% false alarms. ViT localized 96.1% but alerted on just 35.3% at zero observed false alarms. Spatial average precision was 0.825 for ResNet and 0.661 for ViT. An accurate peak does not imply a reliable outline or cutoff.

A [three-seed ensemble](results/patch_ensemble.csv) averages image scores before recalibrating on validation. The industrial-mixture ResNet ensemble raised simulated recall to 76.4% at 6.1% false alarms and requires three forward passes. The [area analysis](results/patch_area.csv) splits at the median of 15 target cells. ResNet recall was 69.9% on smaller marks and 72.8% on larger ones. Size alone leaves many misses unexplained.

**Next experiment.** Compare sound workshop tiles against related textures such as plaster and stone at equal pool size and training steps. Keep a zellige-only baseline. Sample both suspected cracks and random passes for artisan review, use separate calibration and later test batches and log the minutes of review. These runs cannot price label savings.

## Run integrity

The 36 completed fits took 54.2 measured minutes including compilation and scoring. A failed ViT tile-only attempt at seed 47 produced nonfinite validation scores. That attempt is excluded. The rerun and remaining 13 fits used a finite-gradient guard. It skipped adaptation steps 600 and 770 in that rerun and step 367 in the repeat control at the same seed. The selected steps were 160 and 80 respectively. The first 22 successful records predate the guard. The released trainer enables it throughout. Numerical trajectories may differ.

## Design

A simulated scratch comes with its own location. How much does this information add beyond the clean/marked label? And with the same number of synthetic scratches, which backgrounds should we use? We ran 36 fits on a Colab T4 with random initialization, two architectures, six training recipes and seeds 11, 23 and 47. Each seed changes initialization and the sampled backgrounds. This is synthetic supervision. No off-the-shelf weights or human crack annotations enter the optimizer.

Each fit finishes with 800 updates on 128 distinct zellige backgrounds. Every 4 updates cover the subset once, with a fresh stroke on each visit. A pretraining stage adds 800 updates sampled with replacement and carries the encoder, head and normalization statistics into adaptation. AdamW restarts. Every update uses 32 clean and freshly marked pairs. Both members have the same rotation or reflection, lighting gradient, gain and channel offsets. Each view is standardized per channel after clipping. This controls the previously observed [brightness shortcut](VIT_GRID.md).

| Recipe | First 800 updates, if any | Adaptation loss |
|---|---|---|
| image | none | Image loss |
| local | none | Image and patch losses |
| repeat | Same 128 backgrounds | Both |
| tiles | Full pool of 1,074 training backgrounds, including the 128 | Both |
| mixed | 16 zellige draws and 16 draws from 3,670 flower photos per update | Both |
| material | 16 zellige draws and 16 draws from 230 normal MVTec industrial tile photos per update | Both |

All pretraining uses both losses. Compare local with image to isolate supervision, repeat with local for extra training and a schedule restart, tiles with repeat for diversity, and mixed or material with tiles for the source substitution. The first 16 zellige draws and the random transformations match across the last three recipes. Domain and source pool size vary together. Replacing half the zellige draws differs from expanding the total training budget. The material recipe sees the industrial domain during training, with separate image hashes from the industrial test. Other recipes have no industrial training images. We added material and repeat as exploratory controls during the study.

## From a pair to a location

The [JAX implementation](field/patch.py) computes 144 logits per 96 × 96 image. ViT-Tiny/8 uses 12 blocks, three heads and width 192. ResNet-18 concatenates feature maps at strides 8, 16 and 32 after nearest-neighbor expansion to stride 8. Each location gets the same two-layer head with 64 hidden units and GELU. Each output describes an 8 × 8 region. The receptive field may extend beyond it.

Pool logits with a smooth maximum, subtracting the scale contribution from 144 cells. For a clean and marked pair let the pooled logits be c and m. Define softplus as h.

~~~text
s(z) = (logsumexp(4z) − log(144)) / 4
Limage = mean_pairs[h(c) + h(−m) + h(c − m)] / 2
Lpatch = [mean_positive h(−z) + mean_negative h(z)] / 2
L = Limage + λ Lpatch
~~~

The weight λ is zero for image and two otherwise. A positive cell has at least one [renderer](field/augment.py) alpha value ≥ 0.15. All clean cells are negative. Each class gets half of the patch loss over the batch. Optimization uses gradient clipping at 1 and AdamW with weight decay 0.05, 80 warmup steps and cosine decay per stage. Peak learning rates are 0.0006 for ResNet and 0.0003 for ViT. The study fixes updates across architectures. A longer ViT schedule remains a separate question.

![First held-out simulated mark and two ResNet-18 score maps at seed 11](results/patch_figures/maps.png)

The figure uses the first held-out pair in file order. Brightness encodes the sigmoid of a cell logit. Class weighting means this value need not be a calibrated probability.

## What counts as success?

* **Detection** uses the [grouped split](FIELD.md). Choose the highest validation AUROC among ten adaptation checkpoints at 80-step intervals on 230 design pairs. Break ties at the first peak. Use the most permissive cutoff allowing at most 5% validation false alarms. Freeze it on 229 test pairs and 17 cracked plus 33 good industrial tiles. Judge inspection by recall ≥ 90% and false alarms ≤ 5%. See [per-run results](results/patch_runs.csv).
* **Localization** uses only positive images, including missed detections. Give the highest-scoring cell one point if it intersects the target grid, dividing credit across ties. Also compute average precision over the 144 cells of each image and then average over images. The industrial target is a BOX reduction of the original mask to 12 × 12, thresholded above zero. These coarse measures cannot establish pixel accuracy. [Per-image spatial scores](results/patch_spatial.csv) include area, a central four-cell guess and a control that scores the paired clean image against the absent mark's location.
* **Uncertainty** uses paired percentile intervals conditional on the three seeds. Resample whole test design groups with replacement, keeping clean and marked views together. Use 5,000 draws for AUROC and 10,000 for spatial differences. Resample individual positives for industrial localization. These exploratory intervals omit training and selection uncertainty. The same test sets have been examined repeatedly.
* **Pooling** compares the fixed smooth maximum to a maximum, the average of eight strongest logits and the strongest contiguous 2 × 2 mean. Refit only the cutoff on validation. The [sensitivity analysis](results/patch_pooling.csv) leaves the primary results unchanged.

## Reproduce

Run from the repository root with the [project dependencies](README.md). To verify saved scores, map hashes, checkpoint selection and thresholds and redraw the comparisons without training or downloading images, run the following.

~~~sh
make patch-report
make test
~~~

To regenerate the spatial labels, follow the [data preparation notes](FIELD.md) and observe the source licenses. The [flower archive](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) includes its own attribution file. The loader verifies its SHA-256 digest and center-crops the JPEGs in path order. Flower categories are unused. [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) has non-commercial terms. We publish predictions and derived metrics. Source images stay local.

~~~sh
python -c 'from prepare import prepare; prepare(96)'
JAX_PLATFORMS=cpu python -m field.prepare
python -m field.source
JAX_PLATFORMS=cpu python -m field.local_data
curl -fL https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz -o data/flowers.tgz
python -m field.local_data --flowers data/flowers.tgz

# Independent retraining requires a fresh output directory. Preserve existing records.
mv results/patch results/patch-archive
JAX_PLATFORMS=cuda python -m field.patch
JAX_PLATFORMS=cuda python -m field.patch --material
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m field.patch_report --masks
python -m field.patch_plot --example
make patch-report
~~~

The second training command runs both extra controls. The trainer resumes completed records. Each JSON includes learning curves, selected step, scores, device, versions and hashes. Each NPZ holds 968 raw score maps ordered by validation, simulated test and industrial test. The best weights were scored in memory and require retraining to regenerate. Regenerate the per-image mask audit with the masks option after any new fits. For the Colab run, CPU preparation preceded upload of the three arrays. The two extra controls ran in a separate copy of the training module on the same GPU.
