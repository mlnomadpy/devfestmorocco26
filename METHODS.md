# What each run measures

The names below identify an objective or a family of objectives. Each link gives the full source recipe. All 25 pretraining entries share a tiny encoder. CLIP and ALIGN deliberately have identical controls, so there are fewer distinct learning rules than rows. No pretrained weights, language models, generated captions or manual crack annotations enter training.

| Entry | Actual training signal | What is missing or could fail |
|---|---|---|
| Random | Fixed random features and a logistic probe | Measures encoder bias without training. |
| Supervised | End-to-end cross-entropy on the labeled subset | May overfit motifs. |
| [FixMatch](https://arxiv.org/abs/2001.07685) | Supervised loss plus hard labels from weak views with confidence at least 0.95 on flipped noisy views | Weak extra augmentation, equal batch sizes. Confident errors propagate. CSV gives the accepted fraction. |
| [AE](https://www.cs.toronto.edu/~hinton/absps/science.pdf) | Full patch reconstruction with squared error | Texture can dominate a small defect. |
| [GAN](https://arxiv.org/abs/1406.2661) | Non-saturating logistic game, simultaneous updates with stopped gradients, probe discriminator | Tiny generator, no realism claim. |
| [DDPM](https://arxiv.org/abs/2006.11239) | Predict Gaussian noise at one of 100 cosine mixing angles | Only denoising is trained. No reverse sampler. |
| [MAE](https://arxiv.org/abs/2111.06377) | Squared error on 12 hidden patches out of 16 | Dense masked encoder with linear decoder. No token dropping speedup. |
| [BEiT](https://arxiv.org/abs/2106.08254) | Predict hidden 3-bit mean RGB codes | Fixed codes replace the learned tokenizer. |
| [I-JEPA](https://arxiv.org/abs/2301.08243) | Smooth L1 on hidden teacher features | Random masks replace spatial target blocks. |
| [data2vec](https://arxiv.org/abs/2202.03555) | Smooth L1 on average of two normalized teacher states | Only RGB. |
| [V-JEPA](https://arxiv.org/abs/2404.08471) surrogate | L1 regression on teacher features shifted cyclically one patch | No video. This tests spatial prediction under a synthetic shift and cannot measure temporal learning. |
| [SimCLR](https://arxiv.org/abs/2002.05709) | Symmetric NT-Xent, temperature 0.2, 62 rivals | Same motif may be a false negative. |
| [MoCo](https://arxiv.org/abs/1911.05722) | EMA keys, in-batch keys plus up to 256 previous keys, temperature 0.2 | Hybrid queue. Older keys can be stale. |
| [BYOL](https://arxiv.org/abs/2006.07733) | Symmetric normalized prediction with moving target | Linear predictor and small batches. |
| [SimSiam](https://arxiv.org/abs/2011.10566) | Symmetric negative cosine with stop-gradient | No moving teacher. Collapse remains possible. |
| [Barlow Twins](https://arxiv.org/abs/2103.03230) | Match diagonal, penalize off-diagonal cross-correlation at 0.005 | Small batches produce noisy correlations. |
| [VICReg](https://arxiv.org/abs/2105.04906) | Agreement, variance floor and off-diagonal covariance with weights 25, 25, 1 | Feature statistics depend on batch size. |
| [DeepCluster](https://arxiv.org/abs/1807.05520) | Refit 16-way k-means every 40 steps on normalized embeddings, classify assignments | Extra full passes. Cluster IDs may follow glaze. |
| [SwAV](https://arxiv.org/abs/2006.09882) | Cross-view prediction with four balancing iterations | No queue or multiple crops. |
| [DINO](https://arxiv.org/abs/2104.14294) | Centered teacher over 16 logits, teacher/student temperatures 0.07/0.15 | Single direction, no multi-crop. |
| [iBOT](https://arxiv.org/abs/2111.07832) | Image loss plus cross-entropy on masked positions | Teacher may overlook local defects. |
| [DINOv2](https://arxiv.org/abs/2304.07193) variant | Add nearest-neighbor log-distance regularization | No curated large-scale training. |
| [DINOv3](https://arxiv.org/abs/2508.10104) variant | Add patch Gram matching to a midpoint EMA snapshot in second half | Small frozen anchor lacks a strong teacher. |
| [CLIP](https://arxiv.org/abs/2103.00020) / [ALIGN](https://arxiv.org/abs/2102.05918) surrogates | Same symmetric image-tag softmax, temperature 0.1 | Eight color IDs replace text. Identical runs are a control, and cannot compare the two publications. |
| [SigLIP](https://arxiv.org/abs/2303.15343) surrogate | Pairwise sigmoid with learned bias initialized at −3 | Repeated tags become false negatives. |
| [4M](https://arxiv.org/abs/2312.06647) surrogate | Masked prediction of eight within-patch texture bins | One RGB-derived channel replaces other modalities. |
| [4M-21](https://arxiv.org/abs/2406.09406) surrogate | Average masked color and texture cross-entropies | Two derived targets, no independent sensors or 21-modality training. |

## Shared recipe

The 32 × 32 RGB input is scaled to [−1, 1] then rearranged into 16 non-overlapping 8 × 8 patches. A 192-to-48 projection, GELU and learned position vectors form the first state. A residual block mixes each normalized local state with a projected spatial mean. Per-token normalization and mean pooling produce 48 features. There is no attention. Pretraining heads are discarded.

Two augmented views independently sample gain from 0.8 to 1.2 and pixel noise with standard deviation 0.04, then clip. FixMatch adds a horizontal flip. Masked methods hide eight patches unless specified. All EMA coefficients are 0.96. Projected views use batch standardization for the contrastive, prediction and correlation losses. The JAX source in [objectives.py](objectives.py) defines all transformations and losses.

Each learned encoder uses 120 updates with batches of 32, AdamW at 0.001, default Optax weight decay 0.0001 and global gradient clipping at 2. Supervised and FixMatch restart for every label budget. Frozen probes standardize features using the labeled training subset alone and run 200 full-batch gradient steps at 0.05 with a 0.01 squared-weight penalty, excluding the bias. The budget counts unique training targets, not the number of encoder updates. Pretraining sees all training images without labels. FixMatch samples an additional 32 unlabeled images per step.

Equal steps do not equalize FLOPs. A teacher, a second view or a clustering pass adds work. Timings include dispatch and first-use JIT compilation where applicable. We ran the methods sequentially by seed in one CPU process. Use these timings to audit this pilot only. No GPU scaling or distributed speedup was measured.
