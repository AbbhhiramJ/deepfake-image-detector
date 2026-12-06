---
title: AI-Generated Image Detector
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
---

# AI-Generated Image Detector

A Streamlit research prototype for classifying uploaded images with a pretrained Hugging Face vision model.

This app is intended for demonstration only. It is not forensic proof and may misclassify images, especially unseen generators or compressed/edited images.

See `PRESENTATION_BRIEF.md` for the project objective, architecture, evaluation plan, research papers, and future methodology.

## Evaluation

Prepare a held-out CSV manifest with columns `path,label` and paths relative to the manifest. Labels must be `artificial` or `human`. Use legally obtained images with verified provenance and document dataset sources, splits and generator coverage. Avoid train/test overlap; exact duplicate image bytes in the manifest are rejected, but this does not prove independence from training data.

```bash
python -m pip install -r requirements.txt
python evaluate.py heldout.csv --revision MODEL_COMMIT_SHA --output evaluation.json
```

Replace MODEL_COMMIT_SHA with the full model commit SHA from Hugging Face. The report includes sample count, confusion matrix, accuracy, precision, recall, F1, specificity, and mean CPU inference time (including preprocessing, excluding model loading and file reading). No accuracy claim is made until a suitable dataset is evaluated. Record dependency versions and hardware separately for meaningful timing comparisons.

Run lightweight regression tests without downloading model weights:

```bash
python -m unittest discover -s tests -v
```

## Release gate: baseline evaluation, 2026-12-06

The legacy model achieved 76/140 correct (54.29% accuracy), 5/58 AI images detected (8.62% recall), 31.25% precision and 13.51% F1 on the public `ash12321/ai-detector-benchmark-test-data` test split. [Evidence](https://github.com/AbbhhiramJ/deepfake-image-detector/actions/runs/47620888378). This is not a validated detector for decisions about authenticity; keep the application in research-only status. The comparative benchmark screens replacement candidates; choosing a model using this split requires a separate independent evaluation before release. The dataset's training overlap is not independently established.
