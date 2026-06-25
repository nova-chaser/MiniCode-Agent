"""Export bge-small-zh-v1.5 to ONNX format (one-time setup).

Usage:
    pip install optimum[onnxruntime] transformers torch
    py scripts/export_bge_onnx.py

After export, the runtime only needs onnxruntime + tokenizers (no torch).
"""

from __future__ import annotations

from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "bge-small-zh-v1.5"


def main() -> None:
    if (MODEL_DIR / "model.onnx").exists():
        print("model.onnx already exists, skipping export. Delete it first to re-export.")
        return

    print(f"Exporting from: {MODEL_DIR}")
    try:
        from optimum.onnxruntime import ORTModelForFeatureExtraction
    except ImportError:
        print("ERROR: optimum.onnxruntime not found.")
        print("Install with: pip install optimum[onnxruntime] transformers torch")
        raise

    model = ORTModelForFeatureExtraction.from_pretrained(str(MODEL_DIR), export=True)
    model.save_pretrained(str(MODEL_DIR))
    print(f"Done -> {MODEL_DIR / 'model.onnx'}")


if __name__ == "__main__":
    main()
