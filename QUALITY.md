# Can a frozen encoder see a mark on a new design?

The workshop needs a detector that responds to damage even when the same piece turns under the camera. We use a controlled **simulated mark**, a 90° turn and a clean view of the same surface. These data cannot establish sensitivity to real zellige cracks.

## Four separate questions

1. **Is the feature space being used?** Center the validation feature matrix and take singular values $s_i$. Centered RankMe is $\\exp(-\\sum_i p_i\\log p_i)$ with $p_i=s_i/\\sum_j s_j$. Participation ratio is $(\\sum_i s_i^2)^2/\\sum_i s_i^4$. We return zero for a constant representation. The older matrix used uncentered singular values. The two definitions measure different properties.
2. **Does a change of camera view preserve geometry?** With centered matrices $X$ and $Y$ before and after a quarter turn, set $K=XX^T$ and $L=YY^T$. Linear CKA is $\\langle K,L\\rangle_F/(\\|K\\|_F\\|L\\|_F)$. High CKA can simply indicate that the model recognizes the design. A turn is only one nuisance transformation.
3. **Is the defect visible?** Let $u$ be the unit-normalized embedding. For each clean image $x$, measure $d_m=\\|u(x)-u(m(x))\\|_2$ and $d_r=\\|u(x)-u(r(x))\\|_2$ for its marked and rotated views. Report the 10th, 50th and 90th percentiles and the fraction with $d_m>d_r$. Direction matters too. A large response can encode a rendering artifact.
4. **Can a readout recover the mark?** Five-fold GroupKFold keeps each clean/marked pair and its entire perceptual group together. Within each fold subtract the fitting mean and unit-normalize. Fit dual ridge with labels ±1 and unit penalty. For query vector $q$ the score is $qX^T(XX^T+I)^{-1}y$. Also score the 10 nearest cosine neighbors, weighting by $\\exp(s/0.07)$. Pool out-of-fold scores for AUROC. For paired wins, count how often the ridge score for a mark beats the clean score on the same design, with half credit for a tie.

## What gets compared

- The original study has 25 adapted objectives, two backbones and three seeds. We verify all 150 checkpoint hashes against the run manifests and include six freshly initialized controls. CPU JAX extracts frozen pooled features in FP32. No fitting uses the original test rows in this diagnostic.
- Of the original 230 validation backgrounds, 22 share a perceptual group with training. Remove them before fitting or measuring. The remaining 208 pairs are in 208 separate design groups. This filter cannot undo overlap in the historical downstream experiment. The grouped protocol keeps all 230 validation backgrounds.
- Average each metric over the three seeds for each objective. Compute Spearman correlation across the 25 means with matched-rate simulated test AUROC, separately at 32, 128 and 512 training labels and for each backbone. Random controls stay out of the correlation. The leave-one-objective-out range measures sensitivity to a single method. It is not a confidence interval. These are exploratory comparisons against a previously inspected test set.
- Linear and neighbor probes use the validation labels for diagnosis. They are not zero-label selection rules. Account for validation and calibration effort when estimating workshop costs.

## What can we learn with 32 validation labels?

![Objective rankings under a limited review budget](results/matrix_screen.png)

We repeated the diagnostic with stricter budgets. At each draw we take one labeled view from 32 distinct designs or both views from 16 designs. Repeat with 128 views. All methods share the same 30 draws. Four balanced folds keep counterparts together. We train a weighted ten-neighbor readout on three folds and score the remaining fold in turn. Each draw uses 32 or 128 unique validation labels in total, even though they appear in multiple folds.

At 32 downstream labels and 32 separate diagnostic labels, the median correlation with downstream ranking rose from 0.13 to 0.41 on ResNet and 0.14 to 0.38 on ViT with paired sampling. The objective picked by the diagnostic ranked among the best five downstream methods in 23/30 vs 11/30 draws for ResNet and 17/30 vs 9/30 draws for ViT. The paired condition covers fewer distinct designs. These are overlapping draws, with balanced labels supplied by a renderer. Do not assume equal acquisition cost in a workshop.

The assay ranks pretrained encoders, so training or obtaining those encoders is still required. Use it to narrow which models to fine-tune. Do not count the same 32 labels as both training and independent validation. A small screen cannot certify 90% recall at 5% false alarms.

[18,000 individual measurements](results/matrix_screen.csv) · [Draw summaries](results/matrix_screen_summary.csv) · [Sampling code](matrix/screen.py)

## What survives fine-tuning?

![Rank associations across label budgets](results/matrix_quality.png)

The 416-view screen shows strong weighted k-NN agreement at 32 downstream labels (0.79 ResNet, 0.64 ViT). The association is weaker with 32 single-view diagnostic labels. Even that comparison changes fold count, sample coverage and pairing. At 512 downstream labels the correlation for rotation CKA is −0.04 on ResNet and 0.71 on ViT. A high rotation score alone is insufficient. Random ResNet features have mean CKA 0.99.

[Per-encoder metrics](results/matrix_quality.csv) · [Correlations](results/matrix_quality.json) · [Leave-one-out analysis](results/matrix_sensitivity.csv)

## Does the cutoff explain the failures?

The original test admits at most 11 false alarms and requires at least 207 detections. Count marked scores strictly above the twelfth-highest clean score. Even in hindsight the highest detection counts were 182 for ResNet and 83 for ViT. Conversely, detecting 207 required at least 22 and 124 false alarms. These are optimistic diagnostics over 1,350 fits. Use the frozen validation cutoffs for actual decisions.

The [operating report](results/matrix_operating.csv) also lists standardized partial AUROC to 5% false alarms and matched-pair win rate. The final columns project alerts and misses per 1,000 pieces at an illustrative 1% prevalence. A rate of 5% false alarms alone produces 49.5 unnecessary checks per 1,000. This scenario assumes the measured class-conditional rates transfer unchanged, which has not been established.

## Does alternating labels prevent design memorization?

The grouped scratch experiment uses the same background order, initialization, learning rates, redraw keys, geometric views, checkpoint selection and number of updates in each arm. In the control each surface stays either clean or marked. In the intervention each surface switches state every epoch. The clean source is always used for redrawing. Each mini-dataset stays balanced. The renderer supplies the labels, so 512 surfaces do not imply 512 paid inspections.

Cross 32, 128 and 512 backgrounds with both arms and three seeds. ResNet-18 gets 150 epochs and ViT-Tiny gets 300. Compare arms **within** architecture. Different training durations preclude an equal-compute architecture claim. The archived scores cover 460 validation images, 458 grouped test images and 50 reused industrial images.

Use validation AUROC for checkpoint selection. Calibrate one threshold for at most 5% validation false alarms. Report test recall and false alarms together, standardized partial AUROC up to 5% false alarms, full AUROC, average precision and within-pair wins. Bootstrap the alternating minus fixed difference in wins after averaging over paired seeds. Resample entire test design groups 10,000 times with seed 42. Intervals are conditional on these trained models. Secondary industrial results are exploratory.

## A negative control for paired wins

Mean darkness wins **every** clean/marked pair in both synthetic test sets. Its cross-design AUROC is 0.531 in the original split and 0.510 in the grouped split. A paired win rate can detect a systematic response without measuring crack recognition. The 32-label method-selection experiment uses pooled AUROC across designs. It does not rank methods by paired wins.

For each of the 36 grouped classifiers, compare clean images against three versions of the same background. Use the marked image, a clean image shaded to the mean intensity of the marked image, and a marked image restored to the clean mean. A single interpolation coefficient moves all channels toward black or white until the scalar mean matches. We retain floating-point values to avoid rounding away the intervention. This changes contrast slightly and cannot remove all rendering cues. We replay the original scores on the same device as a numerical check. No threshold is selected from these counterfactuals.

[Darkness baseline](results/darkness.csv) · [Intervention implementation](field/brightness.py)

## Reproduction

Run from the repository root in the environment described in the README. Data preparation follows [DATA.md](DATA.md) and [FIELD.md](FIELD.md). Keep raw data and weights local.

~~~bash
# Published outputs, no model weights required
python -m matrix.quality --summarize
python -m matrix.screen --summarize
python -m matrix.operating
python -m field.paired_report
python -m field.brightness --summarize
python -m matrix.quality_plot

# Re-extract from data/matrix/*.npz after training the original matrix
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m matrix.embeddings
OPENBLAS_NUM_THREADS=1 python -m matrix.quality
OPENBLAS_NUM_THREADS=1 python -m matrix.screen

# Run 36 new JAX fits on the grouped data
python -m field.paired
python -m field.paired_report
python -m field.brightness --darkness-only
python -m field.brightness

# Separate opt-in extended sweep
python -m matrix.run --field
python -m matrix.analyze --field --check
JAX_PLATFORMS=cpu python -m matrix.embeddings --field
python -m matrix.quality --field
~~~

The runner groups seeds by objective and backbone to reuse a compiled JAX step. The first seed can pay more compilation time. Sum elapsed time over the group for cost comparisons. A protocol manifest guards against resuming with a different dataset or epoch schedule.

The full grouped sweep requires its own checkpoints. Use --partial with matrix.analyze or matrix.quality for progress without publishing a complete ranking. The field analysis uses the fixed-label scratch results from field.paired and separate output paths. ViT uses 400 pretraining and 300 adaptation epochs in this protocol. The original comparison still uses 200 and 150 on both backbones.

## Sources

[RankMe](https://arxiv.org/abs/2210.02885) · [Centered kernel alignment](https://proceedings.mlr.press/v97/kornblith19a.html) · [Alignment and uniformity](https://proceedings.mlr.press/v119/wang20k.html) · [DINO weighted k-NN](https://arxiv.org/abs/2104.14294)

## What did the 36 new runs show?

![Training on fixed and alternating labels](results/paired_field.png)

At 512 grouped backgrounds, alternating raised mean ResNet test AUROC from 0.512 to 0.636. Recall was 13.7% at 5.5% false alarms. ViT moved from 0.500 to 0.514 and reached 5.4% recall at 4.9% false alarms. No tested configuration qualified. These data use a different split and renderer from the older matrix.

On the alternating ViT, the marked image beat its clean counterpart 93.6% of the time. Shading a clean tile to the same mean intensity produced **91.3%** wins without a mark. Restoring a marked tile to its original brightness reduced wins to **52.4%**. The ResNet comparison was 58.8% for shading alone and 88.5% after restoration. This suggests strong sensitivity to overall brightness in the ViT. It cannot establish that brightness is the only signal. Original-view replay changed a probability by at most 0.00084, consistent with small numerical differences when changing batching. Each intervention is compared to its own replay.

[Training scores](results/paired_field/) · [Summary](results/paired_field.csv) · [Paired win differences and intervals](results/paired_field.json) · [Brightness controls](results/brightness.csv) · [Control scores](results/brightness/)

## Is ViT-Tiny too small?

The existing comparison does not match encoder size. ResNet-18 has 11,176,512 parameters and ViT-Tiny has 5,493,696. The transformer uses 12 layers, width 192, three heads and a 6 × 6 spatial grid at 96 pixels. Its 16 × 16 projection must encode 768 input values into 192 features.

At 512 grouped backgrounds, the mean final training loss over three seeds was 0.027 for fixed labels but 0.693 for alternating labels. The fixed-label model can fit the training examples. The alternating model struggles to learn the shared signal. Possible causes include optimization, effective resolution, synthetic artifacts and capacity. This comparison cannot isolate them.

The next controlled study should cross widths 192 and 276 with patch sizes 16 and 8, keeping 12 layers and three heads. Width 276 gives 11,235,684 parameters at patch 16 and 11,106,516 at patch 8. These are proposed sizes. The four runs per seed would separate changing capacity from moving to a 12 × 12 grid. Report time, memory and steps because attention now processes 145 tokens including the class token, up from 37. Freeze the validation protocol before testing. Include illumination-matched negatives and a new blind batch. The wider models have not been trained.
