"""Compare CPU-compatible, permissively licensed replacement models on the same split."""
import json
from pathlib import Path
import subprocess
import sys
from huggingface_hub import HfApi

MODELS = {
    "legacy": "umm-maybe/AI-image-detector",
    "guard-tiny": "Tamarillo/ai-image-forensics-guard-tiny",
    "guard-base": "Tamarillo/ai-image-forensics-guard-base",
}
api = HfApi()
report = {}
for key, model in MODELS.items():
    revision = api.model_info(model).sha
    output = Path(f"evaluation-{key}.json")
    subprocess.run([sys.executable, "evaluate.py", "benchmark-data/heldout.csv", "--model", model, "--revision", revision, "--output", str(output)], check=True, timeout=480)
    report[key] = json.loads(output.read_text())
Path("comparison.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k:v["metrics"] for k,v in report.items()}, indent=2))
