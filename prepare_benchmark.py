"""Download the public benchmark test split only and record its resolved revision."""
import csv
import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET = "ash12321/ai-detector-benchmark-test-data"
MODEL = "umm-maybe/AI-image-detector"
api = HfApi()
dataset_sha = api.dataset_info(DATASET).sha
model_sha = api.model_info(MODEL).sha
root = Path("benchmark-data")
root.mkdir(exist_ok=True)
rows = []
seen = set()
for i, sample in enumerate(load_dataset(DATASET, split="test", revision=dataset_sha, streaming=True)):
    if i >= 140:
        raise ValueError("Unexpected dataset size")
    label = {"ai": "artificial", "real": "human"}[sample["label"]]
    path = root / f"{i:04d}.png"
    sample["image"].convert("RGB").save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest in seen:
        raise ValueError("Duplicate benchmark image")
    seen.add(digest)
    rows.append({"path":path.name, "label":label})
if len(rows) != 140 or set(r["label"] for r in rows) != {"artificial", "human"}:
    raise ValueError("Unexpected test split or labels")
with (root/"heldout.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["path","label"])
    writer.writeheader()
    writer.writerows(rows)
Path("benchmark-provenance.json").write_text(json.dumps({"dataset":DATASET,"dataset_revision":dataset_sha,"split":"test","samples":len(rows),"model":MODEL,"model_revision":model_sha,"training_overlap":"not independently established"}, indent=2))
Path("model-revision.txt").write_text(model_sha)
