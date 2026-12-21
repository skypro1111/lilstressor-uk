"""lilstressor-uk: Pure-neural Ukrainian word stress model (PyTorch + zero-PyTorch ONNX Runtime)."""
from __future__ import annotations

from .onnx_infer import OnnxStressor, WordStressDetail
from .vocab import ACUTE, TokenSpan, insert_stress_marks, strip_stress_marks, tokenize_text

__version__ = "1.0.0"
__all__ = [
    "ACUTE",
    "OnnxStressor",
    "Stressor",
    "TokenSpan",
    "WordStressDetail",
    "insert_stress_marks",
    "strip_stress_marks",
    "tokenize_text",
]


def __getattr__(name: str):
    if name in ("Stressor", "StressorConfig", "UkrainianStressor"):
        from .infer import Stressor
        from .model import StressorConfig, UkrainianStressor

        return {"Stressor": Stressor, "StressorConfig": StressorConfig, "UkrainianStressor": UkrainianStressor}[name]
    raise AttributeError(f"module 'lilstressor' has no attribute {name!r}")
