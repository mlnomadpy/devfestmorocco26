# Does the model need more surfaces, more pixels or more time?

The earlier [patch study](PATCH.md) used 96-pixel images. We now render one stroke on a 192-pixel image and downsample both members of the pair for lower-resolution runs. The paired comparison matters because the old 96-pixel renderer could put a sharp edge on an already resized pattern. All fits here use new simulated marks and a smaller batch. Compare recipes within this study.

## What we learned

All 36 fits finished without a skipped update. Timed training, compilation and evaluation totaled 110.4 minutes on one Colab L4. We used 4.96 compute units including setup, based on the balance change. See the [per-seed records](results/surface_runs.csv), [means](results/surface_means.csv) and [plots](results/surface_figures/study.pdf).

* **Input detail.** At the same 24 × 24 output grid, retaining 192 pixels per side raised mean simulated AUROC by 0.180 on ResNet and 0.149 on ViT. The paired 95% intervals were [0.155, 0.205] and [0.118, 0.179]. The high-resolution fits averaged 39 and 831 seconds, including compilation and evaluation.
* **Surface diversity.** At 96/8, replacing half the zellige draws with other textures changed ResNet AUROC by +0.011 and ViT by −0.057. The ResNet interval spans zero. We have not tested this substitution at 192/8.
* **Training duration.** ViT scored 0.661 on the original short schedule, 0.641 at the lower rate with longer warmup, and 0.671 after doubling the lower-rate schedule. The GPU also changed from float16 on the earlier T4 study to bfloat16 on L4.
* **Decisions.** Both models favored 192/8 on validation. ResNet reached 86.8% simulated recall at 6.0% false alarms. ViT reached 63.5% at 4.4%. On MVTec those rates were 94.1% at 5.05% and 100% at 14.1%. Recalibration by industrial cross-fitting changed them to 88.1% at 5.3% and 85.9% at 5.9%.

## What changed in each comparison?

* **Source.** At 96 pixels with 8-pixel cells, pretrain using 16 zellige draws per update, or replace the last eight with industrial tile photos or with textured surfaces. Reuse the first eight draws and the augmentation keys. Both replacement banks contain 224 inputs. The industrial bank is the first 224 normal MVTec tile training photographs in manifest order. The texture bank is seven nonoverlapping 320-pixel crops per 1K diffuse map from 32 [Poly Haven](https://polyhaven.com/license) CC0 assets, eight each for concrete, plaster, marble and ceramics. The [manifest](results/surface_sources.csv) identifies the source URLs, artists and digests. The crops share parent assets. A bank of 224 crops does not represent 224 independent scenes. Results concern this mixture only.
* **Grid.** Hold the industrial mixture and 96-pixel images fixed. In the fine recipe use 4-pixel cells instead of 8. ResNet adds stride-4 features to the previous feature pyramid. ViT uses 4-pixel patch embeddings. Both now predict 576 scores. The feature head or patch embedding changes with the grid.
* **Input.** Compare 96-pixel images with 4-pixel cells to 192-pixel images with 8-pixel cells. Each view has 576 scores and identical target cells. The 192-pixel view is resized from original files, including 256-pixel zellige designs. The 96-pixel view averages each 2 × 2 block of that view. The high-resolution setting uses the original three ResNet feature scales or 8-pixel ViT embeddings. The experiment changes model sampling as well as detail.
* **Optimization.** On ViT with the industrial mixture at 96/8, compare 800 steps per stage at 0.0003 with 80 warmup steps (short), 800 at 0.00015 with 160 warmup (slow), then 1,600 at 0.00015 with 320 warmup (normal). The first contrast changes learning rate and warmup together. The second stretches the schedule at fixed peak and warmup fraction. All other ViT runs use the longer schedule. ResNet uses 800 steps per stage at 0.0006 with 80 warmup. This compares practical recipes, with unequal compute between backbones.

## Controls and evaluation

We reuse the grouped split of 1,074 / 230 / 229 backgrounds. Training starts from random weights and uses the same [balanced patch and image loss](PATCH.md) throughout. Each step draws 16 clean and freshly marked pairs. After pretraining, AdamW restarts on the same seed-specific 128 adaptation backgrounds. One epoch there takes eight updates. Each pair shares square symmetries, gain, color shifts and a lighting gradient. We standardize every channel within each view. Training uses gradient clipping at one and skips updates with a nonfinite loss or gradient norm. We log skips and abort a fit if more than eight occur.

Each 192-pixel stroke uses doubled nominal width, edge offset and path perturbation relative to the old 96-pixel simulation. At either resolution its target derives from the same opacity field before downsampling. We score all positives, even misses, on a common 24 × 24 grid. Each coarse prediction is repeated across its four children, with fractional credit for tied peaks. Spatial average precision ranks 576 cells within each image. This common grid prevents wider cells from receiving more credit simply by covering a larger area.

For each fit select the highest validation AUROC of ten equally spaced adaptation checkpoints. Freeze the most permissive cutoff with validation false positive rate at most 5%. The recipe for each architecture is chosen by mean validation AUROC over seeds 11, 23 and 47. Our decision target remains at least 90% recall and at most 5% false alarms. Report averages of individual fits. The [contrast estimates](results/surface_contrasts.csv) use 5,000 paired resamples of whole test design groups and condition on these three seeds. They exclude selection and training variability. We have inspected the test sets repeatedly.

A separate threshold diagnostic uses 30 repetitions of stratified three-fold cross-fitting on the reused industrial sample. In each repetition each of 17 cracked and 33 good tiles is scored with a threshold chosen on the other two folds. The network is fixed. With only 22 good calibration pieces per fold, a single false alarm changes the rate by 4.5 points. This estimates sensitivity to local calibration with very limited data. It cannot certify deployment or serve as independent workshop evidence.

## Reproduction

From the repo root, follow [data preparation](FIELD.md) including field.source. Review the [source terms](DATA.md) before downloading. Run the following with a compatible JAX environment. Use a fresh output directory for independent training because the trainer resumes existing records.

~~~bash
JAX_PLATFORMS=cpu python -m field.surface_data
# Preserve the published run archive before starting independent fits
mv results/surface results/surface-archive
JAX_PLATFORMS=cuda python -m field.surface
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m field.surface_report --masks
make surface-report
make test
~~~

For CPU replay alone run the last two commands. Each [archived fit](results/surface/) stores raw score maps, a hash of the packed inputs, a hash of the maps, 968 individual scores, validation trajectories, selected step and device. The report checks the smooth maximum from every grid against saved scores and recomputes the operating point and metrics. Default replay reads previously derived [per-image localization scores](results/surface_spatial.csv). Use the masks flag after data preparation to recompute them from scratch. New seeds or fits require rebuilding those scores.

## Independent source checks

The [transfer script](field/transfer.py) uses two sources held outside training, model selection and threshold fitting. The [filter manifest](results/transfer_sources.csv) records image hashes and inclusion flags. We combined the study inputs and both sources, applied the same perceptual grouping rule, excluded groups with known study inputs or conflicting labels and kept one representative per remaining group. The heuristic can overmerge uniform surfaces and cannot guarantee distinct physical pieces.

* [Magnetic tiles](https://www.kaggle.com/datasets/alex000kim/magnetic-tile-surface-defects) use the Crack and Free categories. Of 57 and 952, 18 and 198 remained. Both selected seed-11 models caught one crack. ResNet flagged three controls and ViT four. This material differs from ceramic. The mirror lists its license as unknown. Review source terms before use.
* [Web tile collection](https://www.kaggle.com/datasets/tasin99/crack-tiles) uses noisy folder labels. Of 145 suspected cracks and 57 controls, 140 and 49 remained. ResNet flagged 77 and 28 respectively, ViT 35 and 25. The listing says Apache 2.0. Original image provenance is uncertain.

For the [external scores](results/transfer_scores.csv), use the seed-11 checkpoint of each mean-validation winner and freeze its simulation threshold. The 192-pixel candidates were downloaded before training finished. Their predictions were held for analysis until validation selection. The full CPU inference replay after selection reproduced the same file byte for byte. CPU float32 and L4 bfloat16 differ slightly. On the first 64 validation views no threshold decision changed in this check. The [counts](results/transfer_summary.csv) are single-seed diagnostics. Source photos are excluded from the repository.

~~~sh
# Optional, with original archives or network access and the saved seed-11 weights
python -m field.transfer prepare
JAX_PLATFORMS=cpu python -m field.transfer score
# Score replay requires neither images nor weights
python -m field.transfer summarize
~~~

## A prospective test in Fès

[Printable workshop sheet](report/capture.pdf)

Use the [capture manifest](field/capture.csv), one row per physical piece, with consented images. Store photos and labels privately under the ignored data directory. Fill every field. Use two views under opposing raking lights, consistent orientation, framing and scale. Give both reviewers the physical piece without a model score. Record their independent judgments, adjudication, actual review time, and confounders such as glaze crazing, seams and reflections. Send uncertain pieces for review. Record their count separately.

Use different batches, designs and physical pieces for validation and a later blind test. Collect a random stream including unflagged pieces for the test. Any enriched sampling belongs in validation and must be reported. Use the same two-view maximum at calibration and audit. Choose one model before collecting test judgments. With independent cases and zero mistakes, at least 72 sound and 36 cracked pieces are needed for the separate two-sided exact 95% bounds to clear the respective limits. Expect to need more when errors occur or pieces cluster by batch. Do not enrich the final stream just to meet those counts.

~~~bash
# With a seed-11 checkpoint from training and its matching JSON in results/surface
python -m field.workshop calibrate data/val.csv data/resnet18-native-11.npz data/lock.json
python -m field.workshop audit data/test.csv data/resnet18-native-11.npz data/lock.json
~~~

The tool locks model and record digests, threshold, piece IDs, batches, designs and photo digests. It rejects reuse across the two manifests and never overwrites an existing lock. The audit reports exact binomial intervals under an independent-piece assumption, counts of uncertain decisions, and review seconds. Check timestamps, physical identity and near-duplicates manually. Report clustered uncertainty by production batch when several batches are available. Use a separate capture sample to estimate the cost of finding rare cracks.
