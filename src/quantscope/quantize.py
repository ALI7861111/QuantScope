"""Quantize an FP32 ONNX model to INT8 (static quantization, QDQ format)."""

import argparse
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process


class BatchReader(CalibrationDataReader):
    """Hand calibration batches to ONNX Runtime one at a time."""

    def __init__(self, input_name: str, batches: Iterable[np.ndarray]):
        self.input_name = input_name
        self.batches = iter(batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self.batches, None)  # None tells ONNX Runtime to stop
        return None if batch is None else {self.input_name: batch}


def random_batches(shape: tuple[int, ...], count: int, seed: int = 0) -> Iterator[np.ndarray]:
    """Random inputs: enough to study the graph, useless for judging accuracy."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield rng.standard_normal(shape, dtype=np.float32)


def to_int8(
    fp32_path: str | Path,
    int8_path: str | Path | None = None,
    batches: Iterable[np.ndarray] | None = None,
    per_channel: bool = False,
    reduce_range: bool = False,
    nodes_to_exclude: list[str] | None = None,
    activation_type: QuantType = QuantType.QUInt8,
) -> Path:
    """Quantize fp32_path and return the path of the INT8 model.

    batches: calibration inputs, already preprocessed; random if omitted.
    per_channel: one weight scale per output channel instead of one per tensor.
    reduce_range: 7-bit weights, which avoids overflow on CPUs without VNNI.
    nodes_to_exclude: names of nodes to keep in float.
    activation_type: keep QUInt8 on x86 CPUs. With QInt8, ONNX Runtime 1.32
        fuses far fewer operators (ResNet-18 keeps 74 conversions, not 4).
    """
    fp32_path = Path(fp32_path)
    if int8_path is None:
        int8_path = fp32_path.with_name(fp32_path.stem.removesuffix("_fp32") + "_int8.onnx")
    int8_path = Path(int8_path)

    model_input = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"]).get_inputs()[0]
    if batches is None:
        batches = random_batches(tuple(model_input.shape), count=8)

    with tempfile.TemporaryDirectory() as tmp:
        # Infer tensor shapes and tidy the graph first, as ONNX Runtime recommends.
        prepared = Path(tmp) / "prepared.onnx"
        # Symbolic inference is only needed for dynamic shapes; ours are fixed.
        quant_pre_process(fp32_path, prepared, skip_symbolic_shape=True)
        quantize_static(
            prepared,
            int8_path,
            BatchReader(model_input.name, batches),
            quant_format=QuantFormat.QDQ,
            activation_type=activation_type,
            weight_type=QuantType.QInt8,
            per_channel=per_channel,
            reduce_range=reduce_range,
            nodes_to_exclude=nodes_to_exclude,
        )
    return int8_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="e.g. models/resnet18_fp32.onnx")
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--reduce-range", action="store_true")
    args = parser.parse_args()

    out = to_int8(args.model, per_channel=args.per_channel, reduce_range=args.reduce_range)
    before, after = (p.stat().st_size / 1e6 for p in (args.model, out))
    print(f"{out}: {before:.1f} MB -> {after:.1f} MB ({before / after:.1f}x smaller)")
    print("Calibrated on random inputs: do not use this file to measure accuracy.")
