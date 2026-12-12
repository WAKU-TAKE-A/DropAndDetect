"""RF-DETR Nano を ONNX へ書き出す（2026-12-12 作成）。

実行: python tools/export_onnx.py
出力: models/rfdetr-nano.onnx（初回は重みを自動ダウンロード）
"""
import shutil
import time
from pathlib import Path

t0 = time.perf_counter()
from rfdetr import RFDETRNano

model = RFDETRNano()
print(f"model load: {time.perf_counter() - t0:.1f}s")

t0 = time.perf_counter()
ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
out = model.export(output_dir=str(MODELS), format="onnx")
print(f"export: {time.perf_counter() - t0:.1f}s -> {out}")

target = MODELS / "rfdetr-nano.onnx"
out_path = Path(out) if out else None
if out_path and out_path.is_file() and out_path.resolve() != target.resolve():
    shutil.copyfile(out_path, target)
    print(f"copied -> {target}")
for p in sorted(MODELS.rglob("*")):
    if p.is_file():
        print(f"  {p}  {p.stat().st_size / 1e6:.1f} MB")
