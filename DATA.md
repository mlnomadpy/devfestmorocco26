# Data provenance and workshop collection plan

## Inputs and use conditions

1. [Moroccan Zellige v1, Anass Iguedmi](https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige). Kaggle lists “Database: Open Database, Contents: Database Contents” ([ODbL](https://opendatacommons.org/licenses/odbl/1-0/), [DbCL](https://opendatacommons.org/licenses/dbcl/1-0/)). The description does not establish image-level provenance, Fès workshop origin or a defect ontology. Review rights before reuse. We do not distribute the photos. Both true and false folders contain decorative imagery. The source split has 1,102 train, 229 validation and 229 test files. We ignore those labels and splits because this is a different task.
2. [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), Bergmann et al., CVPR 2019. Downloaded from the [Voxel51 mirror](https://huggingface.co/datasets/Voxel51/mvtec-ad), CC BY-NC-SA 4.0, noncommercial research only. The 50 industrial tile test images comprise 17 crack and 33 good images. Other defects and all industrial training images are excluded. Check the [license](https://creativecommons.org/licenses/by-nc-sa/4.0/) before running. The mirror paths and hashes are in [external.csv](results/external.csv).

## Data flow

- Run `python prepare.py`. The script uses curl, checks SHA-256 of the Kaggle archive and the mirror metadata, and records per-file hashes. Committed manifests allow comparing any new download. No external image goes into pretraining, normalization, model selection or threshold calibration.
- Sort paths lexicographically. Apply EXIF orientation and resize to 96 × 96 RGB. Compute a 63-bit perceptual signature from the 8 × 8 low-frequency DCT block of a 32 × 32 gray image excluding DC. Keep the first item and discard each later candidate within six Hamming bits of any retained item. This removed 27 images. Rotations, crops and other relatives can survive. There are no reliable physical-piece IDs.
- NumPy generator seed 2026 partitions 1,533 backgrounds into 1,074 training, 230 validation and 229 test images. Each becomes a pair. Index 2i is unchanged and 2i+1 has a dark, semi-transparent, sometimes branching polyline. The stroke has 12 segments and width 2–4 pixels at 96 px. Downsample both with Lanczos and rotate by the same random multiple of 90 degrees. This creates 2,148 / 460 / 458 examples. An unchanged image could already contain damage. The task is detection of an added mark.
- For each seed, permute training backgrounds. Use one version per selected background with one positive and one negative per two consecutive backgrounds. Budget prefixes have exactly 32, 128 and 512 labels. The other version may be seen in self-supervision. Validation and test relatives stay out of training. The budget excludes all evaluation labels. Balanced simulated selection does not price the search for rare real positives.
- Industrial transfer uses the same 32 × 32 RGB transform without synthetic marks or test-time adaptation. The extra set checks domain shift and cannot establish safety for handcrafted tile inspection.

## Next study in Fès

Ask the workshop for consent, reuse terms and a clear definition of a rejectable crack. Capture the same face at two angles with a scale marker and keep uncertain glazing separate. Store piece ID, kiln batch, workshop, lighting session, inspector decisions and adjudication. Have two inspectors label a sample independently. Split by batch and keep all views of a piece together. Reserve a later firing as a temporal test.

Freeze the target before training, for example at least 90% crack recall with at most 5% false alarms. Record review time, rejected photos, labeling disagreements, compute and number of downstream tasks. Count labels required to *reach* the target with uncertainty. An AUROC difference on simulated scratches cannot establish savings in dirhams.
