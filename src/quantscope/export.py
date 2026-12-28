"""Export a pretrained torchvision model to FP32 ONNX and check the result."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchvision

INPUT_SHAPE = (1, 3, 224, 224)


def export_fp32(model_name: str, out_dir: str | Path = "models") -> Path:
    """Export a torchvision model to <out_dir>/<model_name>_fp32.onnx."""
    # eval() switches off dropout and makes batch norm use its stored statistics.
    model = torchvision.models.get_model(model_name, weights="DEFAULT").eval()

    out_path = Path(out_dir) / f"{model_name}_fp32.onnx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    x = torch.randn(INPUT_SHAPE)
    torch.onnx.export(
        model,
        (x,),
        out_path,
        input_names=["x"],
        output_names=["logits"],
        dynamo=True,
        external_data=False,  # keep the weights inside the .onnx file
    )

    check_export(model, out_path)
    return out_path


def check_export(model: torch.nn.Module, onnx_path: Path, atol: float = 1e-3) -> float:
    """Return the largest PyTorch/ONNX output difference; raise if above atol."""
    # A different input from the export one, so baked-in values would be caught.
    torch.manual_seed(1)
    x = torch.randn(INPUT_SHAPE)
    with torch.inference_mode():
        expected = model(x).numpy()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"x": x.numpy()})[0]

    if actual.shape != expected.shape:
        raise ValueError(f"{onnx_path}: shape {actual.shape}, expected {expected.shape}")
    max_diff = float(np.abs(expected - actual).max())
    if not max_diff <= atol:  # written this way so that NaN also fails
        raise ValueError(f"{onnx_path}: outputs differ by {max_diff:.2e} (limit {atol:.0e})")
    print(f"{onnx_path}: max output difference {max_diff:.2e}")
    return max_diff


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="torchvision model name, e.g. resnet18")
    parser.add_argument("--out-dir", default="models")
    args = parser.parse_args()
    export_fp32(args.model, args.out_dir)
