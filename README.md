# DevFest Morocco 26 · Zellige benchmark

[Follow-up on crack width, design leakage, augmentation and ViT training time](FIELD.md) · [Workshop capture template](field/capture.csv) · [LaTeX diagrams](diagrams/)

## Which detail is worth paying for?

[Resolution and surface study](SURFACES.md) · [36 runs](results/surface_runs.csv) · [Transfer audit](results/transfer_summary.csv) · [Paper, section 14](report/report.pdf) · [Workshop sheet](report/capture.pdf)

Keeping the same 24 × 24 grid and increasing source detail from 96 to 192 pixels raised simulated AUROC from 0.791 to 0.971 on ResNet-18 and 0.753 to 0.902 on ViT-Tiny. Both missed the combined inspection target. In a separate magnetic tile test, the selected seed-11 models each detected just one of 18 cracks. No verified workshop savings can be claimed. Run `make surface-report` to reproduce the comparisons from archived scores.

![One checkpoint per architecture across four image sources](results/surface_figures/shift.png)

## Does it help to show the model where the crack is?

[36 Colab fits and protocol](PATCH.md) · [Per-seed results](results/patch_runs.csv) · [Study plots](results/patch_figures/study.pdf) · [Paper, section 13](report/report.pdf)

Using the simulator's patch masks raised the share of top-scoring cells on the simulated mark from 54% to 86% for ResNet-18 and from 13% to 61% for ViT-Tiny/8. Both models favored a mixture of zellige and sound industrial tiles on validation. ResNet caught 71.2% of held-out simulated marks at 4.5% false alarms, short of the 90% recall target. Run `make patch-report` to check the saved predictions.

## Does a wider transformer help?

[12 Colab runs and protocol](VIT_GRID.md) · [Training curves](results/vit_figures/curves.pdf) · [Paper, section 12](report/report.pdf)

Shrinking patches from 16 to 8 pixels improved average simulated test AUROC at both widths. Doubling the parameter count did not improve average ranking. The validation-selected ViT reached 0.648 AUROC after brightness normalization, but recall was only 22.4% at 5.2% false alarms. Run `make vit-report` to audit the saved scores and reproduce these charts.

## Which embedding is worth fine-tuning?

[Experiment design and math](QUALITY.md) · [Full paper](report/report.pdf) · [Per-encoder diagnostics](results/matrix_quality.csv) · [Small validation panels](results/matrix_screen_summary.csv)

We evaluated all 150 frozen encoders and six random controls. With 32 diagnostic images and 32 downstream training labels, the weighted k-NN screen selected a top-five ResNet objective in 23 of 30 draws with matched pairs and 11 of 30 with single views. For ViT the counts were 17 and 9. The screen uses simulated marks. Real pair acquisition costs are unknown.

![How should we spend 32 validation labels?](results/matrix_screen.png)

## What changes when the same tile appears in both conditions?

In [36 grouped training runs](results/paired_field.csv), alternating clean and marked views raised ResNet AUROC from 0.512 to 0.636 at 512 backgrounds. ViT reached 0.514. Its paired win rate fell from 93.6% to 52.4% after correcting mean brightness. [Controls and interpretation](QUALITY.md) · [Score replay](results/brightness.csv)

![Paired training comparison](results/paired_field.png)

Run `make quality` to reproduce these evaluation summaries from the committed scores and feature statistics. No GPU or raw image download is required for this step.

## Full comparison · 25 objectives × two backbones

[Protocol and reproduction](MATRIX.md) · [JAX training](matrix/run.py) · [Objectives](matrix/tasks.py) · [Scoring](matrix/analyze.py) · [Run records](results/matrix/)

Section 7 of the [paper](report/report.pdf) covers 25 objectives on both backbones with 3 seeds per combination (150 encoders and 1,350 evaluations). At 512 labels, 0 of 50 matched-rate configurations reached both inspection limits on the simulated test set. [Per-run data](results/matrix_runs.csv) · [Means](results/matrix_means.csv) · [Selection and intervals](results/matrix_selection.json).
| Validation choice at 512 labels | Scratch AUROC | Pretrained AUROC | Paired change (95% interval) | Recall | False alarms |
|---|---:|---:|---:|---:|---:|
| ResNet-18 · DDPM-style noise prediction | 0.824 | 0.955 | +0.131 [0.113, 0.150] | 83.1% | 6.6% |
| ViT-Tiny/16 · 4M-21 color and texture proxy | 0.604 | 0.713 | +0.109 [0.085, 0.133] | 27.9% | 8.3% |

At matched rates 18 of 25 objectives beat scratch on ResNet and 12 did on ViT. Cross-backbone Spearman rank correlation was 0.076 at matched learning rates (compared with 0.318 for frozen probes and 0.352 at lower fine-tuning rates). Frozen probes and effective rank poorly predicted fine-tuned ResNet quality ($\rho=0.508$ and $-0.171$; DDPM rose from 0.550 frozen AUROC and effective rank 6.3 to 0.955 after adaptation, whereas 4M led frozen probes at 0.722). The selected ResNet improved by only 0.003 and 0.006 at 32 and 128 labels, with both paired intervals crossing zero. **No tested budget or single-seed evaluation (0 of 1,350) establishes an expert-label saving.** These are simulated marks and adapted objectives. Pretraining took 10.74 T4 hours in the retained runs, excluding downstream work and interruptions.

## Earlier focused study · Masked color prediction

**[Read the comparative paper](report/report.pdf)** · [LaTeX](report/report.tex) · [Reproduction guide](SCALE.md) · [JAX code](scale/) · [All runs](results/scale_runs.csv) · [Paired intervals](results/scale_delta.csv)

We carried the validation-selected masked color objective from the compact screen into two full architectures. Six encoders ran for 200 pretraining epochs. We trained 54 downstream classifiers for 150 epochs each and evaluated 36 frozen probes. Every comparison uses the same nested labeled examples, three seeds and a common split. No external model weights enter training.

| Architecture and initialization | 32 labels | 128 labels | 512 labels | Industrial at 512 |
|---|---:|---:|---:|---:|
| ResNet-18, scratch | 0.547 | 0.581 | 0.824 | 0.651 |
| ResNet-18, masked, same LR | 0.572 | 0.667 | **0.881** | 0.764 |
| ResNet-18, masked, lower LR | 0.560 | 0.655 | 0.836 | 0.783 |
| ViT-Tiny/16, scratch | 0.510 | 0.545 | 0.604 | 0.523 |
| ViT-Tiny/16, masked, same LR | 0.558 | 0.587 | **0.677** | 0.545 |
| ViT-Tiny/16, masked, lower LR | 0.544 | 0.586 | 0.672 | 0.462 |

The first three numeric columns report mean simulated test AUROC. The last uses 17 cracked and 33 sound industrial tiles from MVTec AD. **We have no verified labels for defects on handmade zellige.** Matched-rate pretraining improved simulated rankings for both architectures at every budget. The strongest ResNet caught 59.7% of simulated marks at 6.0% false alarms. Neither backbone reached the target of 90% recall with at most 5% false alarms. We cannot claim a reduction in expert labeling costs.

## Earlier compact comparison · 25 objectives and five controls

**[Earlier ten-page report](report/legacy.pdf)** · [Method map and rerun guide](V2.md) · [Mean results](results/v2_means.csv) · [720 evaluations](results/v2_scores.csv) · [Paired intervals](results/v2_selection.json) · [JAX code](v2/)

We trained 75 encoders from scratch on a Colab T4. Each uses 1,091,840 parameters and combines local convolutions with attention. Three seeds, three training budgets and a common split let us compare frozen features, a six-second pretraining cap and full fine-tuning. These are compact objective-level adaptations. In particular, image-derived proxies cannot establish performance on language, video or real multimodal tasks.

| Mean simulated test AUROC | 32 images | 128 images | 512 images | Industrial at 512 |
|---|---:|---:|---:|---:|
| Scratch | 0.524 | 0.586 | 0.722 | 0.559 |
| FixMatch | 0.522 | 0.577 | 0.723 | 0.554 |
| BEiT-style color target, fine-tuned | 0.569 | 0.625 | 0.784 | 0.528 |
| Paired, extra supervision | 0.618 | 0.724 | 0.809 | 0.560 |
| Dense mask, extra supervision | 0.657 | 0.725 | 0.758 | 0.505 |

**The selected pretrained model improved ranking but missed the workshop target.** A BEiT-style fixed color target led on validation after fine-tuning at 512 images. Its simulated AUROC gain over scratch was 0.061 before rounding (paired 95% bootstrap interval 0.043–0.080). At its locked threshold it caught 26.5% of simulated marks with 4.7% false alarms and missed all 17 industrial cracks in every run. No new recipe reached 90% recall while holding false alarms at or below 5%.

When frozen, the two-target 4M-21 proxy led on validation. It scored 0.615 simulated AUROC against 0.564 for random features. With the six-second cap it scored 0.611. See pages 8–10 of the earlier report for the full comparison and [V2.md](V2.md) for caveats. These reused splits contain no verified workshop cracks. We cannot quantify how many expert labels the maâlem can save.

## Earlier experiments

**[Synthetic localization study](LOCAL.md)** · 0.974 simulated AUROC and 0.882 industrial AUROC. The locked threshold caught only 2 or 3 of 17 industrial cracks per seed. [Raw results](results/local)

**[100-epoch follow-up](FOLLOWUP.md)** · [Per-seed metrics](results/followup.csv) · [JAX training code](longer.py)

At 512 labels, a paired CNN reached 0.760 AUROC on simulated marks but only 0.547 on industrial tiles. It caught 24.5% of simulated marks while flagging 5.8% of sound pieces. We found no evidence that a workshop could safely buy fewer labels.

## Original CPU pilot

Can pretraining reduce the number of expert labels needed to flag cracks in handmade tiles? This CPU pilot uses **JAX and Optax**, with no pretrained weights. It compares 25 small pretraining entries with random features, supervised training and FixMatch. Three seeds and three nested label budgets give 252 evaluations per domain.

**[Read the benchmark PDF](report/report.pdf)** · [LaTeX](report/report.tex) · [CPU pilot results](results/summary.csv) · [Methods and papers](METHODS.md) · [Data and licenses](DATA.md)

## What we learned

The [Moroccan Zellige archive](https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige) has no documented crack labels. We used 1,533 filtered backgrounds, drew synthetic marks and held out entire background pairs. We then tested transfer to 17 cracked and 33 good industrial tiles from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad). **There is no measured performance on real Fès zellige defects.**

| Mean AUROC at 512 training labels | Simulated marks | Industrial transfer |
|---|---:|---:|
| Random encoder + probe | 0.520 | 0.497 |
| Supervised from scratch | 0.516 | 0.523 |
| FixMatch | 0.516 | 0.523 |
| Masked texture prediction (4M surrogate selected on validation) | 0.518 | 0.499 |

The selected recipe ranked the marked copy above its own original 60.6% of the time, compared with 58.8% for supervised training. The paired 95% bootstrap interval for the improvement spans −2.6 to +6.0 percentage points. We cannot claim a reduction in expert labeling cost. At 512 labels, FixMatch accepted under 0.1% of its unlabeled examples on average.

These runs compare training objectives under severe constraints. The 4M variants use RGB-derived targets. Video and language experiments use shifted images and color IDs. CLIP and ALIGN intentionally share one objective. Full-scale models could behave very differently. See [METHODS.md](METHODS.md) before interpreting the rows.

## Reproduce

Use Linux x86-64, Python 3.12, curl and GNU Make. For the PDF install latexmk, pdfLaTeX, Latin Modern and the recommended LaTeX packages. We ran on an AMD EPYC 9V74 CPU with a four-core quota. The original pilot and report rebuild require no GPU or API credentials.

```bash
git clone https://github.com/mlnomadpy/devfestmorocco26.git
cd devfestmorocco26
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test          # check committed manifests, indices and per-example scores
make report        # rebuild tables, plot and PDF without downloading images
```

To rerun training, first read [DATA.md](DATA.md). MVTec AD is licensed for noncommercial use. Source images stay in the ignored data directory.

```bash
make prepare       # download, verify hashes, split backgrounds and generate labels
make smoke         # optional two-step check of every entry, writes to data/smoke
make run           # replaces results/runs with fresh scores and timings
make test
make report
```

For a separate experiment that preserves the published results:

```bash
JAX_PLATFORMS=cpu python benchmark.py --methods Supervised MAE BYOL --seeds 11 --steps 120 --out data/trial
```

### Audit trail

1. [prepare.py](prepare.py) records retained backgrounds and external image hashes. The split seed is 2026. Original and altered views never cross partitions.
2. [benchmark.py](benchmark.py) samples nested 32, 128 and 512 label sets for seeds 11, 23 and 47. [objectives.py](objectives.py) implements the JAX losses. NumPy handles input sampling and scikit-learn handles k-means assignments and evaluation.
3. [results/runs](results/runs) stores exact training subset indices, CSV metrics and compressed NPZ probabilities. Keys such as `512_test` use the manifest order within each split. Even indices are untouched and odd indices have added marks. Industrial labels follow [external.csv](results/external.csv).
4. Each threshold maximizes validation recall minus false positive rate, taking the first maximum in descending threshold order. One threshold is reused unchanged on both test sets. The selected pretraining entry maximizes mean validation AUROC at 512 labels. Other rows are exploratory.
5. [summarize.py](summarize.py) calculates mean AUROC, sample SD, average precision, recall, false positive rate, timing medians and a paired background bootstrap. The timing columns are repeated across domains. Count pretraining once per method and seed, and adaptation once per budget. Compilation and machine load affect times.
6. [Tests](tests/test_results.py) verify background separation under the chosen hash rule, balanced label subsets, industrial data integrity and saved metrics. We independently reran seed 11 for supervised and masked texture training and reproduced all score arrays within absolute tolerance 1e-6.

The next useful dataset is a consented collection of real workshop pieces with inspector decisions, kiln batches and repeated views. [The collection plan](DATA.md#next-study-in-fès) specifies how to evaluate cost at a fixed operating target.
