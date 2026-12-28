# QuantScope

People Assume 8-bit is always faster but that is always not the case.
Some operators, such as Hard Sigmoid have no 8-bit kernel.

## can you predict, before quantizing a model, whether 8-bit (INT8) will make it faster on a given device, and if not, which layers are to blame?

The whole idea in five steps:

1. A CPU register has a fixed size, so it fits 4× more 8-bit numbers than 32-bit ones.

2. An 8-bit kernel is the code that uses this to run one operator faster.

3. Some operators, such as HardSigmoid, have no 8-bit kernel.

4. Data must then change to float and back, which costs time and does no useful maths.

5. With many conversions and little heavy work, 8-bit can end up slower.
QuantScope’s question: 

can we count those conversions first, and know the answer before quantizing?

## Project structure

Only `export.py` and `quantize.py` are written so far; the other files are planned.

```
QuantScope/
├── pyproject.toml          makes `quantscope` a command
├── src/quantscope/
│   ├── __init__.py
│   ├── export.py           PyTorch model → FP32 ONNX
│   ├── quantize.py         FP32 ONNX → INT8 ONNX
│   ├── explain.py          count conversions, name the blockers
│   ├── bench.py            time FP32 against INT8
│   ├── profile.py          time per operator
│   ├── data.py             calibration and test images
│   └── cli.py              run / explain / profile commands
├── tests/
├── scripts/plot.py         draws the final figure
├── models/                 exported ONNX files
├── results/results.csv     measurements
└── LITERATURE.md           prior work
```
