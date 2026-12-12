"""RF-DETR Nano ONNX / ONNX Runtime CPU ベンチ（2026-12-12 作成）。

実行: python tools/bench_onnx.py [onnx_path] [runs] [image]
- スレッド数 1/2/4 で、モデル実行のみ／前処理+後処理込み を分けて中央値を出す
- 前処理: 384x384 へ stretch リサイズ + ImageNet mean/std 正規化（rfdetr predict と同じ）
- 後処理: sigmoid -> top-300 -> 閾値0.5、cxcywh(正規化) -> xyxy(元画像px)
"""
import os
import statistics
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/rfdetr-nano.onnx"
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
IMAGE = sys.argv[3] if len(sys.argv) > 3 else "sample.jpg"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
COCO = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
        6: "bus", 7: "train", 8: "truck"}


def preprocess(path):
    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    img = img.resize((384, 384), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - MEAN) / STD
    return arr[None].copy(), orig_w, orig_h


def decode(dets, labels, orig_w, orig_h, threshold=0.5):
    scores = 1.0 / (1.0 + np.exp(-labels[0]))          # (300, 91)
    flat = scores.ravel()
    top = np.argpartition(-flat, 300)[:300]
    top = top[np.argsort(-flat[top])]
    out = []
    for idx in top:
        score = float(flat[idx])
        if score <= threshold:
            break
        q, cls = divmod(int(idx), scores.shape[1])
        cx, cy, w, h = [float(v) for v in dets[0, q]]
        box = [(cx - w / 2) * orig_w, (cy - h / 2) * orig_h,
               (cx + w / 2) * orig_w, (cy + h / 2) * orig_h]
        out.append((COCO.get(cls, f"class{cls}"), cls, score,
                    [round(v) for v in box]))
    return out


def make_session(threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(MODEL, opts, providers=["CPUExecutionProvider"])


def bench(fn, runs):
    fn()  # warmup x3
    fn()
    fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), min(times), statistics.mean(times)


def main():
    m = onnx.load(MODEL, load_external_data=False)
    opsets = [(o.domain or "ai.onnx", o.version) for o in m.opset_import]
    print(f"model={MODEL} opsets={opsets} ir_version={m.ir_version}")
    print(f"onnxruntime={ort.__version__} providers={ort.get_available_providers()}")

    tensor, orig_w, orig_h = preprocess(IMAGE)
    print(f"image={IMAGE} orig={orig_w}x{orig_h} input={tensor.shape}")

    thread_list = [int(t) for t in os.environ.get("THREADS", "1,2,4").split(",")]
    for threads in thread_list:
        t0 = time.perf_counter()
        sess = make_session(threads)
        load_ms = (time.perf_counter() - t0) * 1000
        in_name = sess.get_inputs()[0].name
        if threads == 1:
            print(f"inputs={[(i.name, i.shape, i.type) for i in sess.get_inputs()]}")
            print(f"outputs={[(o.name, o.shape, o.type) for o in sess.get_outputs()]}")

        def run_model():
            return sess.run(None, {in_name: tensor})

        def run_e2e():
            t, w, h = preprocess(IMAGE)
            dets, labels = sess.run(None, {in_name: t})
            return decode(dets, labels, w, h)

        med, mn, mean = bench(run_model, RUNS)
        med_e, mn_e, mean_e = bench(run_e2e, RUNS)
        print(f"threads={threads} session_load={load_ms:.0f}ms "
              f"model_only median={med:.1f}ms min={mn:.1f} mean={mean:.1f} | "
              f"e2e(pre+model+post) median={med_e:.1f}ms min={mn_e:.1f} mean={mean_e:.1f}")

        if threads == thread_list[-1]:
            dets, labels = run_model()
            print("detections (threshold=0.5):")
            for name, cls, score, box in decode(dets, labels, orig_w, orig_h):
                print(f"  {name} (id={cls}): conf={score:.3f} box={box}")


if __name__ == "__main__":
    main()
