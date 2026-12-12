"""RF-DETR Nano ONNX の FP16 / INT8(動的量子化) 版を作る（2026-12-12 作成）。

実行: python tools/quantize_onnx.py
出力: models/rfdetr-nano-fp16.onnx, models/rfdetr-nano-int8.onnx
"""
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers.float16 import convert_float_to_float16

SRC = "models/rfdetr-nano.onnx"

# FP16: 入出力は FP32 のまま（keep_io_types）にして前後処理を共通化
model = onnx.load(SRC)
fp16 = convert_float_to_float16(model, keep_io_types=True)
onnx.save(fp16, "models/rfdetr-nano-fp16.onnx")
print("saved models/rfdetr-nano-fp16.onnx")

# INT8: MatMul/Gemm の重みを動的量子化
quantize_dynamic(SRC, "models/rfdetr-nano-int8.onnx", weight_type=QuantType.QInt8)
print("saved models/rfdetr-nano-int8.onnx")

for p in sorted(Path("models").glob("*.onnx")):
    print(f"  {p}  {p.stat().st_size / 1e6:.1f} MB")
