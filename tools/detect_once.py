"""RF-DETR Nano ONNX 一回起動型検出（2026-12-12 作成）。

DOSコマンド連携の想定形: 画像パスを受け取り、結果JSONをファイルへ書く。
実行: python tools/detect_once.py sample.jpg result.json [threads] [onnx_path]
内訳（import/モデル読み込み/推論）を標準出力へ出す。
"""
import json
import sys
import time

t_start = time.perf_counter()
import numpy as np
import onnxruntime as ort
from PIL import Image

t_import = time.perf_counter()

image_path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
out_path = sys.argv[2] if len(sys.argv) > 2 else "result.json"
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 2
model_path = sys.argv[4] if len(sys.argv) > 4 else "models/rfdetr-nano.onnx"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
COCO = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
        6: "bus", 7: "train", 8: "truck"}

opts = ort.SessionOptions()
opts.intra_op_num_threads = threads
opts.inter_op_num_threads = 1
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
t_load = time.perf_counter()

img = Image.open(image_path).convert("RGB")
orig_w, orig_h = img.size
img = img.resize((384, 384), Image.BILINEAR)
arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
tensor = ((arr - MEAN) / STD)[None].copy()
t_pre = time.perf_counter()

dets, labels = sess.run(None, {sess.get_inputs()[0].name: tensor})
t_run = time.perf_counter()

scores = 1.0 / (1.0 + np.exp(-labels[0]))
flat = scores.ravel()
top = np.argpartition(-flat, 300)[:300]
top = top[np.argsort(-flat[top])]
results = []
for idx in top:
    score = float(flat[idx])
    if score <= 0.5:
        break
    q, cls = divmod(int(idx), scores.shape[1])
    cx, cy, w, h = [float(v) for v in dets[0, q]]
    results.append({
        "class_id": cls,
        "class_name": COCO.get(cls, f"class{cls}"),
        "confidence": round(score, 4),
        "box_xyxy": [round((cx - w / 2) * orig_w), round((cy - h / 2) * orig_h),
                     round((cx + w / 2) * orig_w), round((cy + h / 2) * orig_h)],
    })

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
t_end = time.perf_counter()

print(f"detections={len(results)} -> {out_path}")
print(f"import={1000*(t_import-t_start):.0f}ms load={1000*(t_load-t_import):.0f}ms "
      f"preprocess={1000*(t_pre-t_load):.0f}ms run={1000*(t_run-t_pre):.0f}ms "
      f"post+write={1000*(t_end-t_run):.0f}ms total_in_process={1000*(t_end-t_start):.0f}ms")
