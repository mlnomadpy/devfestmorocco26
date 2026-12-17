# How much of a crack does the model actually see?

This follow-up changes the split and the rendering process. Keep it separate from the [25-task benchmark](MATRIX.md). We did not collect any new photographs in Fès. Industrial test data have already been inspected in earlier experiments. Those estimates are exploratory. [Results by seed](results/field_summary.csv) · [Scores and histories](results/field_trial) · [Width sensitivity](results/field_diagnostics.json)

## Is the simulated line giving away the answer?

We restored three full classifiers from the masked color study (ResNet-18, 512 labels, matched rate). We checked the SHA-256 of each checkpoint and kept its original validation cutoff. These are separate from the 25-task denoising winner. CPU and accelerator predictions can differ slightly. The diagnostic script prints the maximum discrepancy per seed against the 50 archived industrial predictions.

For each of 229 held-out patterns, pair a distinct MVTec **training** texture and use the same path, orientation, opacity and branch draw on both backgrounds. Change just the stroke widths from 2–4 pixels (branch 2) to 1 (branch 1). Average decisions across seeds within each pair, then bootstrap 229 pairs with replacement 10,000 times, random seed 42. Intervals describe background sampling conditional on the trained seeds. Similar designs can still be correlated.

* Pattern backgrounds dropped from 58.8% recall to 8.0%. The change was −50.8 percentage points (95% interval −56.0 to −45.7).
* Industrial backgrounds dropped from 98.8% to 25.9%. The change was −72.9 points (−77.3 to −68.4).
* Unmarked control alert rates were 6.0% and 0.6%. The same classifiers averaged 21.6% recall on 17 actual industrial cracks with zero alerts on the 33 good examples.

This tests apparent thickness and marked area together. It does not prove that physical crack width caused all missed detections. Glare, scale, path texture, resolution and calibration can all change. The diagnostic masks listed in [the input manifest](results/field_inputs.csv) never enter training, calibration or rendering. The classifier receives only images.

## What was changed for training?

1. Compute a 63-bit perceptual hash from low-frequency DCT coefficients under all eight square symmetries. Connect images when any orientation pair has Hamming distance at most six. Take transitive components. The heuristic found 1,398 groups from 1,533 backgrounds. 47 groups crossed old partitions. Similar designs can be unrelated and true duplicates can escape. [Group manifest](results/field_groups.csv).
2. Allocate whole groups to train, validation and test (1,074 / 230 / 229 backgrounds). Generate a fixed marked copy for every surface. The new generator uses an arbitrary angle, a tapered main stroke of nominal diameter 0.55–3 pixels, correlated path perturbations, an optional branch, varying opacity and a light edge. This is a synthetic stress test. Each image depicts a pattern, with no expert guarantee about its physical condition.
3. Keep 512 distinct training backgrounds per seed, half positive, using the original sampler. The ResNet-18 trial crosses fixed versus redrawn marks with baseline versus extended views. Baseline uses flips, gain and channel offsets. Extended views sample all rotations in 90-degree steps and their reflections via a transpose and flips, plus a directional light gradient. These transforms preserve the full square. A crop could erase evidence. Redraw starts from the clean image at each step. Two views share the same underlying fracture. Evaluation never redraws.
4. Fit from random weights for 150 epochs, batch 32, three seeds (11, 23, 47). Choose the validation AUROC maximum at 10-epoch intervals. Pick the lowest validation cutoff satisfying at most 5% false alarms. Apply it without modification to both test domains. Simulated AUROC averaged 0.512 (fixed), 0.515 (extended views), 0.514 (redraw), and 0.518 (both). Under both interventions mean simulated recall was 6.3% and false alarms 5.7%. A nearly random ranking offers little value. A label still belongs to one specific training background. A useful next control would give each surface both labels in alternating views.
5. Run ViT-Tiny/16 with both interventions for 150 and 300 epochs. The cosine schedule stretches to the full horizon. The longer run includes more validation opportunities. Each arm uses the same seeds and labeled pieces. The comparison measures a schedule change, not a pure continuation at a constant rate.
   Mean simulated AUROC moved from 0.499 to 0.500. Industrial AUROC moved from 0.491 to 0.582. Mean industrial recall at 300 epochs was only 9.8% at a 9.1% false alarm rate.

## Reproduction

Use the environment in [SCALE.md](SCALE.md) and NumPy 2 or later. Read [DATA.md](DATA.md) first. MVTec is for noncommercial use. This repository contains no workshop photos or raw MVTec assets.

From a fresh checkout, reproduce the reported metrics and figures without GPU access or source images.

```bash
python -m field.analyze
python -m field.plot
make test
cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

To train, work from the repository root in an independent checkout. Preserve the archived scores first. Existing paired checkpoints and records are reused. The first preparation downloads original data. Generate field96.npz once on CPU and share that file across accelerators.

```bash
python -c 'from prepare import prepare; prepare(96)'
JAX_PLATFORMS=cpu python -m field.prepare
python -m field.trial
python -m field.vit
python -m field.analyze
python -m field.plot
```

For the width intervention, use the original matching weights in data/scale or reproduce the focused study and use its corresponding score records. We distribute [per-image decisions and scores](results/field_controls.csv) so that recomputing the intervals requires no original weights.

```bash
python -m field.source
JAX_PLATFORMS=cpu python -m field.diagnose
python -m field.analyze
```

The opt-in extended benchmark uses **200 pretraining / 150 adaptation epochs on ResNet-18** and **400 / 300 on ViT-Tiny**. This is a proposed unequal-compute schedule. We did not rerun all 150 encoders. Charge the additional updates when comparing costs. DeepCluster refreshes assignments on fixed images and frozen probes use the fixed bank. The optimizer views use the new renderer. Without the flag the published benchmark keeps its original durations and outputs.

```bash
python -m matrix.run --field --arch vit_tiny --methods MAE --seeds 11
```

The field flag selects data/field96.npz, results/field_matrix and data/field_matrix. Never pool these outputs with the original matrix. JAX shape tracing exercises every objective on both backbones with and without the flag.

## A workshop study worth paying for

Use [one record per piece](field/capture.csv). Assign globally unique batch and piece IDs, and a consistent design-family code. Photograph after cutting and before assembly under two opposed lights with a scale reference. Sample randomly before sorting for prevalence. Record enriched rejects separately. Include sound examples with glare, pigment edges, glaze crazing, chips and intended seams. Two artisans independently classify each piece as crack, sound or uncertain. Resolve disagreements by physical review and retain both original answers. Exclude uncertain labels from binary training, count referrals and time them. Enter none for absent confounders.

Reserve a later batch with unseen designs for the blind test. Keep all views of a piece together. Check data with `python -m field.capture path/to/manifest.csv`. The validator checks IDs, file references for reuse, positive scale and time, label vocabulary, group separation and test sampling. Inspect image content, capture dates and physical provenance manually. Use consented images only and keep identifiers pseudonymous.

Agree with the maâlem on the maximum missed-crack rate, false alarms per hundred sound pieces and available cycle time. Log p95 inference and handling latency, inspection minutes, damage, rework and DH per accepted panel. Audit a random fraction of passes to catch misses. During shadow testing, leave all routing decisions to the workshop. A model trained on proxies cannot authorize automatic rejection.
