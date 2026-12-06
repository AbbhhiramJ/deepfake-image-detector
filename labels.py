"""Conservative mapping of model-provided class names."""

import re

_ARTIFICIAL = {"artificial", "ai", "ai generated", "generated", "synthetic", "fake"}
_HUMAN = {"human", "real", "natural", "authentic", "camera captured"}


def classify_label(label: str) -> str | None:
    value = re.sub(r"[\s_-]+", " ", label.strip().casefold())
    if value in _ARTIFICIAL:
        return "artificial"
    if value in _HUMAN:
        return "human"
    return None


def interpret_label(label: str) -> str:
    category = classify_label(label)
    if category == "artificial":
        return "Likely AI-generated"
    if category == "human":
        return "Likely real / camera-captured"
    return f"Model class: {label} (unmapped)"
