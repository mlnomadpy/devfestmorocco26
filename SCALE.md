# ResNet-18 and ViT-Tiny/16 comparison

This is the architecture experiment described in [the paper](report/report.pdf). We followed up the validation-selected masked color task from [the 25-objective study](V2.md). The **same-rate** comparison holds the supervised schedule fixed within each architecture. The **lower-rate** comparison changes the schedule as well as initialization. The models have different inductive biases and per-step costs. A contrast between architectures therefore measures whole recipes.

## Reproduce the study

Use the data and licensing instructions in [DATA.md](DATA.md). Prepare the original 96-pixel grid. Run from the repository root. The accelerator study used a CUDA-enabled Colab JAX installation. Keep that installation on Colab. The pinned CPU environment is intended for analysis and tests. Numeric results can vary across runtimes.

```bash
make prepare
python -c 'from prepare import prepare; prepare(96)'
python -m scale.train --arch resnet18
python -m scale.train --arch vit_tiny
python -m scale.matched
JAX_PLATFORMS=cpu python -m scale.probe
python -m scale.analyze
python -m scale.frozen
make test report
```

The training commands write to results/scale and data/scale. To keep the committed scores intact on a rerun, pass `--out data/new-results --weights data/new-weights` to both training modules. The analysis module reads the published results/scale path. Only the final validation-selected parameters are saved. The scripts skip a completed run if both JSON and NPZ exist. They do not resume optimizer steps. For a small reproduction, add `--seeds 11` to one scale.train command. The matched control and complete analysis require all six pretraining jobs.

## Exact comparison

- The 1,533 filtered backgrounds and 50 MVTec AD images are unchanged. All images are 96×96 RGB. Training targets are balanced nested prefixes of 32, 128 and 512 distinct backgrounds. No supervised examples from the paired twin enter the labeled subset. All 2,148 training images may appear without defect labels during pretraining.
- The ResNet model has a 7×7 stride-2 stem, 3×3 stride-2 max pool, four two-block stages with widths 64/128/256/512, projection shortcuts, batch normalization, global average pooling and one new logit. The ViT model has a 16×16 patch embedding, learned positions, a class token, 12 pre-norm transformer blocks, width 192, three heads, MLP ratio four and a final layer norm. Both use the native grid. No downloaded weights enter the experiment.
- Apply a random flip along each axis, scalar gain between 0.8 and 1.2, independent RGB shifts between −0.1 and 0.1 and clipping to [−1,1]. The input is scaled to [−1,1] before photometric changes. During masked training hide 18 of 36 cells, and predict a 64-way code of the original cell's mean augmented color. ResNet predicts four cells per final feature and ViT predicts one per patch. This is a fixed-code proxy inspired by BEiT, with no external tokenizer. We use minimum masked validation loss at 10-epoch intervals and select the earlier checkpoint if tied.
- Pretrain 200 epochs of 33 full batches of 64. For adaptation use 150 epochs of batches of 32. At each seed and budget all three arms share binary head initialization, batch order, augmentations and validation frequency. The pretrained arms reset optimizer state and transfer all encoder parameters, including ResNet running moments. Batch norm is updated downstream. The scratch and matched learning rate peaks are 0.0006 for ResNet and 0.0003 for ViT. The tuned peaks are one third of those values. Adam moments, global norm clipping at one, decoupled weight decay of 0.05 on weight tensors, 10 warmup epochs and cosine decay to 1% of peak are common.
- For binary classification select the greatest validation AUROC every ten epochs. Choose the lowest observed validation threshold with FPR at most 5%, then freeze it for both test domains. The held-out scores are ordered as 460 validation, 458 simulated test and 50 industrial test. The simulated sets alternate original then marked. See [industrial labels](results/external.csv) for external order. All seed-level selection, ranking, AP, recall and FPR measurements are recomputed in tests/test_scale.py.
- Training history rows contain epoch, mean training loss over the preceding ten epochs, validation metric, and cumulative wall seconds. The validation metric is masked cross-entropy in pretraining and AUROC downstream. Timing includes synchronization, evaluation and any first-use compilation, excluding setup, test scoring and serialization. It is unsuitable for precise speed comparisons.
- The 5,000 bootstrap replicates preserve the 229 background pairs. We use the same sampled indices across all methods and seeds. They measure conditional test-set variation. They do not create additional workshops, account for pretraining selection or estimate population-wide uncertainty from three seeds.

## Files

[Run records](results/scale/) contain the full validation curves, model hashes, parameters, selected epochs, runtime versions and per-image scores. [Run table](results/scale_runs.csv), [means](results/scale_means.csv) and [AUROC contrasts](results/scale_delta.csv) regenerate from those records with no GPU or private images. The local NPZ archive stores the 60 selected models outside Git. Use a matching parameter tree when reading the flat, pickle-free arrays.

```python
from scale.models import init, head, predict
from scale.train import restore

arch, seed = "resnet18", 11
p, stats = init(arch, seed)
like = ((p, head(arch, False, seed)), stats)
params, state = restore("data/scale/resnet18-11-matched-512.npz", like)
# images must be NHWC float32 arrays scaled to [-1, 1]
# logits, _ = predict(arch, params, state, images, False, False)
```

The original ten-page [supplement](report/legacy.pdf) preserves the CPU pilot, the compact GPU follow-up, localization controls and the original objective screen. No result here estimates performance on verified Moroccan workshop defects.

## Additional checks

Run `python -m scale.verify` after training to verify the 60 parameter digests and test every array for finite values. Exact file digests identify one saved run, not a promise of bitwise-identical weights from another machine.

The 36 frozen linear probes are additional FP32 CPU evaluations of random and pretrained feature vectors. For these diagnostics we use the original validation subset, with the stored network normalization state held fixed. See [frozen scores](results/scale_probes.csv) and [the probe implementation](scale/probe.py). The JAX versions for the CPU and CUDA paths may differ. All raw JSON records retain their version strings.

## Runtime accounting

A Colab runtime ended before all ViT histories were recovered. We reran ViT from initialization with the original seeds, masks, training schedules and split. The retained ViT scores and histories come from that complete run. The ResNet histories come from the earlier full run, and its three recorded pretraining checkpoints were restored for the matched learning-rate arm. The rerun is not a new replicate. The paper counts the updates in the retained models, excluding work lost to the interruption. The elapsed times are local runtime measurements and must not be interpreted as metered charges. No Pallas or multi-GPU acceleration was used.
