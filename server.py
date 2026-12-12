"""DropAndDetect: RF-DETR 常駐検出サーバー。

設計: 画像ファイル保存がトリガー。inbox フォルダを監視し、対象拡張子の
ファイルが現れたら（= 一時名から本名へのリネーム完了）FIFO キューで
順次推論し、結果をメモリ上の dict にファイル名キーで保持する。
結果取得は localhost TCP の JSON Lines プロトコル（get / ping / status）。
get は2形式: name 指定はそのファイルの結果（冪等、TTL内再取得可）、
name 省略は処理完了順の未取得キューの先頭を消費して返す（複数ファイル対応）。

実行:
  python server.py [--inbox DIR] [--port 8765]
      [--model models/rfdetr-nano.onnx] [--threshold 0.5]
      [--threads 2] [--ttl 600] [--max-results 1000] [--poll-ms 5]

前提: 保存側は一時名（例 frame001.jpg.tmp）へ書き、本名（frame001.jpg）へ
リネームすること。.tmp 等の対象外拡張子は無視されるので、書き込み途中の
ファイルを読む事故が起きない。ファイル名は一意にすること（連番・日時）。
"""
import argparse
import collections
import json
import os
import queue
import socketserver
import sys
import threading
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_EXTS = {".bmp", ".jpg", ".jpeg", ".png"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
# bench_onnx.py と同じ対応表（labels の次元は COCO カテゴリID 0..90）
COCO = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
        6: "bus", 7: "train", 8: "truck"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def preprocess(path):
    """bench_onnx.py と同一: 384x384 stretch リサイズ + ImageNet 正規化。"""
    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    img = img.resize((384, 384), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - MEAN) / STD
    return arr[None].copy(), orig_w, orig_h


def decode(dets, labels, orig_w, orig_h, threshold):
    """bench_onnx.py と同一: sigmoid -> top300 -> 閾値、cxcywh -> xyxy(px)。"""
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
        out.append({
            "class_id": cls,
            "class_name": COCO.get(cls, f"class{cls}"),
            "confidence": round(score, 4),
            "box_xyxy": [round((cx - w / 2) * orig_w), round((cy - h / 2) * orig_h),
                         round((cx + w / 2) * orig_w), round((cy + h / 2) * orig_h)],
        })
    return out


class Detector:
    """ONNX Runtime セッション + 結果ストア + ワーカー/監視スレッド。"""

    def __init__(self, args):
        self.args = args
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            args.model, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.results = {}            # name -> entry dict
        self.unretrieved = collections.deque()  # 完了順の未取得キュー（name）
        self.seen = {}               # name -> (mtime_ns, size) 検知済み署名
        self.cond = threading.Condition()
        self.work_q = queue.Queue()  # FIFO: (name, path)
        self.processed = 0
        self.started_at = time.time()

    def warmup(self, runs=2):
        dummy = np.zeros((1, 3, 384, 384), dtype=np.float32)
        for _ in range(runs):
            self.sess.run(None, {self.input_name: dummy})

    # ---- 結果ストア ----
    def _discard_locked(self, name):
        """結果ストアと未取得キューの両方から除去する。"""
        self.results.pop(name, None)
        try:
            self.unretrieved.remove(name)
        except ValueError:
            pass

    def _prune_locked(self):
        """TTL 超過と最大保持件数超過分を、完了済みの古いものから破棄。
        未取得キューからも同時に除去する。"""
        now = time.time()
        expired = [n for n, e in self.results.items()
                   if e["status"] in ("done", "error")
                   and now - e["timing"]["detected_at"] > self.args.ttl]
        for n in expired:
            self._discard_locked(n)
        while len(self.results) > self.args.max_results:
            done = [(e["timing"]["detected_at"], n)
                    for n, e in self.results.items()
                    if e["status"] in ("done", "error")]
            if not done:
                break
            self._discard_locked(min(done)[1])

    def _complete_locked(self, name, entry):
        """完了（done/error）を未取得キューの末尾へ完了順に積む。
        同名上書きで旧 entry になった場合は積まない。"""
        if self.results.get(name) is entry and name not in self.unretrieved:
            self.unretrieved.append(name)

    def register(self, name, path):
        entry = {
            "name": name,
            "status": "pending",
            "detections": [],
            "error": None,
            "image_size": None,
            "timing": {"detected_at": time.time(), "started_at": None,
                       "finished_at": None, "queue_wait_ms": None,
                       "preprocess_ms": None, "inference_ms": None,
                       "postprocess_ms": None, "server_total_ms": None},
        }
        with self.cond:
            # 同名再投入: 旧結果が未取得キューに残っていれば取り除く
            try:
                self.unretrieved.remove(name)
            except ValueError:
                pass
            self.results[name] = entry
            self._prune_locked()
            self.cond.notify_all()
        self.work_q.put((name, path))
        log(f"detected {name} (queue={self.work_q.qsize()})")

    # ---- 推論ワーカー（単一スレッド、FIFO）----
    def worker(self):
        while True:
            name, path = self.work_q.get()
            with self.cond:
                entry = self.results.get(name)
                if entry is None:
                    continue
                entry["status"] = "running"
                entry["timing"]["started_at"] = time.time()
                entry["timing"]["queue_wait_ms"] = round(
                    1000 * (entry["timing"]["started_at"]
                            - entry["timing"]["detected_at"]), 1)
                self.cond.notify_all()
            t0 = time.perf_counter()
            try:
                tensor, w, h = preprocess(path)
                t1 = time.perf_counter()
                dets, labels = self.sess.run(None, {self.input_name: tensor})
                t2 = time.perf_counter()
                detections = decode(dets, labels, w, h, self.args.threshold)
                t3 = time.perf_counter()
                with self.cond:
                    entry["status"] = "done"
                    entry["detections"] = detections
                    entry["image_size"] = [w, h]
                    tm = entry["timing"]
                    tm["finished_at"] = time.time()
                    tm["preprocess_ms"] = round(1000 * (t1 - t0), 1)
                    tm["inference_ms"] = round(1000 * (t2 - t1), 1)
                    tm["postprocess_ms"] = round(1000 * (t3 - t2), 1)
                    tm["server_total_ms"] = round(
                        1000 * (tm["finished_at"] - tm["detected_at"]), 1)
                    self.processed += 1
                    self._complete_locked(name, entry)
                    self._prune_locked()
                    self.cond.notify_all()
                log(f"done {name}: {len(detections)} detections, "
                    f"inference={entry['timing']['inference_ms']}ms")
            except Exception as exc:  # 画像破損など。常駐は落とさない
                with self.cond:
                    entry["status"] = "error"
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                    entry["timing"]["finished_at"] = time.time()
                    self._complete_locked(name, entry)
                    self._prune_locked()
                    self.cond.notify_all()
                log(f"error {name}: {entry['error']}")

    # ---- inbox 監視（ポーリング。追加依存なし）----
    def watcher(self):
        poll_s = self.args.poll_ms / 1000.0
        while True:
            try:
                names = os.listdir(self.args.inbox)
            except FileNotFoundError:
                os.makedirs(self.args.inbox, exist_ok=True)
                names = []
            present = set()
            new_files = []
            for name in names:
                if os.path.splitext(name)[1].lower() not in TARGET_EXTS:
                    continue
                path = os.path.join(self.args.inbox, name)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                if not os.path.isfile(path):
                    continue
                present.add(name)
                sig = (st.st_mtime_ns, st.st_size)
                if self.seen.get(name) != sig:
                    # 新規、または同名で上書きされた（再検出対象）
                    self.seen[name] = sig
                    new_files.append((st.st_mtime_ns, name, path))
            # 同一ポーリングで複数検知したら更新時刻順（≒保存順）に登録し、
            # 処理順＝引数なし get の返却順を保存順に一致させる
            for _, name, path in sorted(new_files):
                self.register(name, path)
            # 消えたファイルの署名は忘れる（同名再投入を新規として扱う）
            for name in list(self.seen):
                if name not in present:
                    del self.seen[name]
            time.sleep(poll_s)

    # ---- プロトコル処理 ----
    def handle(self, req):
        cmd = req.get("cmd")
        if cmd == "ping":
            return {"status": "ok", "cmd": "ping", "time": time.time()}
        if cmd == "status":
            with self.cond:
                stored = len(self.results)
                unretrieved = len(self.unretrieved)
                waiting = sum(1 for e in self.results.values()
                              if e["status"] in ("pending", "running"))
            return {"status": "ok", "cmd": "status",
                    "model": os.path.basename(self.args.model),
                    "threshold": self.args.threshold,
                    "processed": self.processed,
                    "queue_length": self.work_q.qsize(),
                    "waiting": waiting,
                    "unretrieved": unretrieved,
                    "stored_results": stored,
                    "uptime_s": round(time.time() - self.started_at, 1),
                    "inbox": os.path.abspath(self.args.inbox)}
        if cmd == "get":
            return self.handle_get(req)
        return {"status": "error", "error": f"unknown cmd: {cmd!r}"}

    def handle_get(self, req):
        """結果が出るまでブロックする get。2形式:

        - name 指定: そのファイルの結果を待つ。未登録名も timeout まで待つ
          （保存直後に get が先行し、監視がまだ検知していない競合に対応）。
          取得できたら未取得キューから除去する（二重配送防止）が、結果
          ストアには TTL 内残るため再取得は冪等に可能。
        - name 省略/null/空: 処理完了順の未取得キューの先頭を消費して返す。
          並行する複数の引数なし get には、ロック下で取り出すため別々の
          結果が渡る。タイムアウト時は消費しない。
        """
        raw_name = req.get("name")
        name = os.path.basename(str(raw_name)) if raw_name else None
        timeout_ms = float(req.get("timeout_ms", 5000))
        deadline = time.time() + timeout_ms / 1000.0
        with self.cond:
            while True:
                if name is None:
                    # 引数なし: 未取得キューの先頭を消費
                    while self.unretrieved:
                        cand = self.unretrieved.popleft()
                        entry = self.results.get(cand)
                        if entry is not None and entry["status"] in (
                                "done", "error"):
                            return json.loads(json.dumps(entry))
                        # 破棄済み等は読み飛ばす
                else:
                    entry = self.results.get(name)
                    if entry is not None and entry["status"] in (
                            "done", "error"):
                        try:
                            self.unretrieved.remove(name)
                        except ValueError:
                            pass
                        return json.loads(json.dumps(entry))
                remaining = deadline - time.time()
                if remaining <= 0:
                    if name is None:
                        return {"name": None, "status": "timeout",
                                "detections": []}
                    entry = self.results.get(name)
                    if entry is None:
                        return {"name": name, "status": "not_found",
                                "detections": []}
                    return {"name": name, "status": "timeout",
                            "entry_status": entry["status"], "detections": []}
                self.cond.wait(timeout=min(remaining, 0.05))


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        line = self.rfile.readline(65536)
        if not line:
            return
        try:
            req = json.loads(line.decode("utf-8"))
            resp = self.server.detector.handle(req)
        except Exception as exc:
            resp = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        self.wfile.write((json.dumps(resp, ensure_ascii=False) + "\n")
                         .encode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description="RF-DETR 常駐検出サーバー（試作）")
    ap.add_argument("--inbox", default=os.path.join(SCRIPT_DIR, "inbox"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model",
                    default=os.path.join(SCRIPT_DIR, "models",
                                         "rfdetr-nano.onnx"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ttl", type=float, default=600,
                    help="結果保持秒数（既定600）")
    ap.add_argument("--max-results", type=int, default=1000)
    ap.add_argument("--poll-ms", type=float, default=5,
                    help="inbox監視ポーリング間隔ms（既定5）")
    args = ap.parse_args()

    os.makedirs(args.inbox, exist_ok=True)
    t0 = time.perf_counter()
    detector = Detector(args)
    detector.warmup()
    log(f"model={args.model} load+warmup={1000*(time.perf_counter()-t0):.0f}ms")
    threading.Thread(target=detector.worker, daemon=True).start()
    threading.Thread(target=detector.watcher, daemon=True).start()

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer((args.host, args.port), Handler) as srv:
        srv.detector = detector
        log(f"inbox={os.path.abspath(args.inbox)} poll={args.poll_ms}ms "
            f"threshold={args.threshold} ttl={args.ttl}s")
        print(f"READY host={args.host} port={args.port}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            log("stopped")


if __name__ == "__main__":
    main()
