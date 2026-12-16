# How much does knowing the crack location help?

A paired image classifier reached 0.760 simulated AUROC. For this control we exploited information the simulator provides automatically. We subtracted each original from its marked twin **at training time only** and used the changed pixels as a target. The detector scores one image at a time. This is a supervised synthetic localization experiment. It does not measure a gain from self-supervised pretraining.

| Training images | Simulated AUROC | Recall | False alarms | Industrial AUROC | Recall | False alarms |
|---:|---:|---:|---:|---:|---:|---:|
|32|0.684|11.5%|7.3%|0.521|11.8%|6.1%|
|128|0.862|38.6%|5.7%|0.699|19.6%|12.1%|
|512|0.974|86.8%|5.1%|0.882|13.7%|0.0%|

Each number averages seeds 11, 23 and 47. At 512 images we used the same 256 training backgrounds as the paired CNN. The encoder, loss, augmentation and pooling changed together. We cannot assign the gain to one component. The simulator supplies targets for free once implemented. The budget counts rendered images, not hours of expert work.

## The threshold is part of the model

Every ten epochs we check validation AUROC. We choose its highest checkpoint, breaking ties in favor of the earliest. On the 230 validation pairs we choose the lowest threshold with at most 5% false alarms. We apply it unchanged to 229 held-out pairs and to the 17 cracked and 33 sound MVTec AD tiles. On industrial images it caught only **2, 3 and 2 cracks** across the three runs despite strong ranking. These are repeated evaluations on the same small set. Zero observed false alarms on 33 sound tiles is weak evidence about production risk.

The 90% recall and 5% false-alarm targets remain unmet. Collect independently adjudicated Fès examples for calibration and a separate blind test by production day. Do not tune on these test scores.

## Reproduce

Follow the data instructions in FOLLOWUP.md, then run `python local_detector.py` and `make test`. The detector overwrites its nine output records by default. Use `--out data/new-local` to keep a separate run. Each JSON in results/local contains training background indices, checkpoint history (epoch, loss, validation AUROC, training seconds), scores and threshold.

A 4×4 stride-four convolution maps the 96×96 RGB grid to 24×24 features with 64 channels. Three residual blocks each contain two 3×3 convolutions with per-position channel normalization and GELU. A 1×1 head predicts the fraction of changed pixels in each cell using weighted binary cross-entropy (positive weight 8). At inference the score is the mean of the 16 highest sigmoid probabilities. We trained from scratch for 100 epochs with 16 pairs per batch, shared horizontal and vertical flips, and AdamW with cosine decay from 0.001 to 0.00005. The compiled JAX loop processes ten epochs per dispatch. Training timings include compilation in the first block and exclude validation.

## Training throughput

Run `python speed.py` with the 96-pixel data to benchmark ten SimSiam epochs (670 updates). The [T4 measurements](results/speed.json) compare the original epoch loop with the grouped JAX scan. Both include schedule construction. We warmed each path, alternated order over six repeats and synchronized at the end. Median elapsed time fell from 0.993 to 0.965 seconds, about 2.9% more images per second. The maximum absolute differences in losses and final model weights were zero in this check. This is one shape, objective and GPU. It excludes compilation and evaluation. No Pallas kernel was used. A custom kernel would need a device profile showing a bottleneck and a forward, gradient and end-to-end speed comparison.
