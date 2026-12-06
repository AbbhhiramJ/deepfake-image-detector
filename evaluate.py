"""Evaluate the pretrained detector against a labeled, held-out CSV manifest."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from labels import classify_label


def metrics(tp, tn, fp, fn):
    def ratio(n, d):
        return n / d if d else None
    return {
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "precision_artificial": ratio(tp, tp + fp),
        "recall_artificial": ratio(tp, tp + fn),
        "f1_artificial": ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": ratio(tn, tn + fp),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with path,label columns")
    parser.add_argument("--model", default="umm-maybe/AI-image-detector")
    parser.add_argument("--revision", required=True, help="Full Hugging Face model commit SHA")
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision.lower()):
        parser.error("--revision must be a full 40-character commit SHA")

    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    raw_manifest = args.manifest.read_bytes()
    with args.manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or set(row.get("label") for row in rows) != {"artificial", "human"}:
        parser.error("manifest must contain both artificial and human labels")
    processor = AutoImageProcessor.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageClassification.from_pretrained(args.model, revision=args.revision)
    model.eval()
    label_map = {int(k): classify_label(str(v)) for k, v in model.config.id2label.items()}
    if len(label_map) != 2 or set(label_map.values()) != {"artificial", "human"}:
        parser.error("model must expose exactly two mapped class labels")

    counts = dict(tp=0, tn=0, fp=0, fn=0)
    seen = set()
    times = []
    for row in rows:
        path = args.manifest.parent / row["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate image bytes: {path}")
        seen.add(digest)
        with Image.open(path) as source:
            image = source.convert("RGB")
        start = perf_counter()
        with torch.inference_mode():
            logits = model(**processor(images=image, return_tensors="pt")).logits
            label = label_map[int(logits.argmax(dim=-1).item())]
        times.append(perf_counter() - start)
        actual = row["label"]
        key = ("tp" if actual == "artificial" else "fp") if label == "artificial" else ("fn" if actual == "artificial" else "tn")
        counts[key] += 1
    report = {
        "model": args.model, "revision": args.revision,
        "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "samples": len(rows), "device": "cpu",
        "confusion_counts": counts, "metrics": metrics(**counts),
        "mean_inference_seconds": sum(times) / len(times),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
