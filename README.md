# KBR logo classifier

Transfer-learning CNN for classifying a cropped image as `kbr` or `not_kbr`.
It uses ImageNet-pretrained torchvision ResNet18 and tunes learning rate and
whether to fine-tune the final residual block against validation AUC. It selects
a decision threshold using validation F1, then evaluates the test set once and
saves a PyTorch checkpoint, model card, metrics, trial table, and training logs.

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create the small starter dataset with:

```bash
python collect_dataset.py
```

Then run the trainer:

```bash
python train.py --epochs 6 --batch-size 32
```

Training outputs go to ignored `artifacts/` and `logs/` directories. The current
checkpoint is also at `kbr_logo_classifier.pt`, tracked with Git LFS. Training downloads
the pretrained ImageNet weights on first run. The model accepts RGB 224x224 crops
with the ResNet18 preprocessing convention.

For Fabric Lakehouse files, use [fabric_lakehouse_logo_replacement.ipynb](fabric_lakehouse_logo_replacement.ipynb).
It validates the OOXML package contents, reads images from DOCX/XLSX ZIP parts,
replaces KBR predictions with the Trinzic image, and writes new files under a
separate Lakehouse folder without editing the input files.

## Evaluation notes

`artifacts/metrics.json` reports accuracy, KBR precision/recall/F1, ROC AUC,
confusion matrix, and classification report. Inspect per-source errors and class
balance before deployment. A random image-level split can leak repeated logos and
produce inflated scores. The bundled starter data puts augmented variants of
each logo source in every split, so the reported 100% test scores only confirm
that the training/evaluation pipeline ran; they do not estimate unseen-document
performance. Split by source document and preferably by organization/domain for
a valid benchmark. Refer to `DATASET.md` for collection and licensing guidance.

## GitHub artifacts

Training images and raw third-party assets remain ignored. The checkpoint uses
Git LFS; the repository will need Git LFS enabled before pushing it. Check that
the intended model distribution is permitted by the source terms.
