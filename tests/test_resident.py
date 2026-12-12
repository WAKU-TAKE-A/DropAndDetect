"""DropAndDetect 常駐＋get の自動検証。

実行: python tests/test_resident.py
モデルとサンプル画像は環境変数 DROPANDDETECT_MODEL /
DROPANDDETECT_SAMPLE で差し替え可能（既定: models/rfdetr-nano.onnx と
tests/sample.jpg。どちらもリポジトリには含めない）。
サンプルはバスと歩行者が写り、閾値0.5で5件検出される画像を想定。
サーバー起動 -> READY待ち -> sample.jpg を一時名でコピーして本名へ
リネーム -> 直後に get -> 結果確認、を2枚分。加えて複数ファイル対応
（引数なし get の処理順消費、ファイル名指定での飛ばし・冪等再取得、
結果なし状態でのブロック待ち、並行引数なし get）、not_found、
ping/status、get クライアント起動＋往復オーバーヘッドを計測する。
終了時にサーバーを確実に停止する。失敗時は非ゼロ終了。
"""
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAMPLE = os.environ.get("DROPANDDETECT_SAMPLE",
                        os.path.join(HERE, "sample.jpg"))
MODEL = os.environ.get("DROPANDDETECT_MODEL",
                       os.path.join(ROOT, "models", "rfdetr-nano.onnx"))
PY = sys.executable


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_get(port, *args):
    t0 = time.perf_counter()
    proc = subprocess.run([PY, os.path.join(ROOT, "get.py"), *args,
                           "--port", str(port)],
                          capture_output=True, text=True, timeout=30)
    return proc, (time.perf_counter() - t0) * 1000


def check(cond, label):
    print(f"  {'PASS' if cond else 'FAIL'}: {label}")
    if not cond:
        raise AssertionError(label)


def main():
    port = free_port()
    workdir = tempfile.mkdtemp(prefix="dropanddetect_test_")
    inbox = os.path.join(workdir, "inbox")
    os.makedirs(inbox)
    server = subprocess.Popen(
        [PY, os.path.join(ROOT, "server.py"), "--inbox", inbox,
         "--port", str(port), "--model", MODEL],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    summary = {}
    try:
        # READY 待ち（タイムアウト30秒）
        ready = {}

        def read_ready():
            for line in server.stdout:
                print(f"  [server] {line.rstrip()}")
                if line.startswith("READY"):
                    ready["ok"] = True
                    return
        th = threading.Thread(target=read_ready, daemon=True)
        t0 = time.perf_counter()
        th.start()
        th.join(timeout=30)
        check(ready.get("ok", False), "サーバー READY")
        summary["server_start_s"] = round(time.perf_counter() - t0, 2)
        print(f"サーバー起動（モデル読み込み＋ウォームアップ込み）: "
              f"{summary['server_start_s']}s")

        # 画像2枚: 一時名コピー -> リネーム -> 直後に get
        for i in (1, 2):
            name = f"frame{i:03d}.jpg"
            tmp_path = os.path.join(inbox, name + ".tmp")
            shutil.copyfile(SAMPLE, tmp_path)
            out_path = os.path.join(workdir, f"result{i}.json")
            t_rename = time.perf_counter()
            os.rename(tmp_path, os.path.join(inbox, name))
            proc, get_ms = run_get(port, name, "--timeout", "10000",
                                   "--out", out_path)
            total_ms = (time.perf_counter() - t_rename) * 1000
            check(proc.returncode == 0,
                  f"{name} get 終了コード0 (got {proc.returncode}: "
                  f"{proc.stderr.strip()})")
            with open(out_path, encoding="utf-8") as f:
                result = json.load(f)
            dets = result["detections"]
            classes = sorted(d["class_name"] for d in dets)
            tm = result["timing"]
            check(result["status"] == "done", f"{name} status=done")
            check(len(dets) == 5 and classes.count("bus") == 1
                  and classes.count("person") == 4,
                  f"{name} 検出5件 bus1+person4 (got {classes})")
            print(f"{name}: リネーム〜get完了 {total_ms:.0f}ms "
                  f"(getプロセス {get_ms:.0f}ms) / "
                  f"サーバー内訳 queue_wait={tm['queue_wait_ms']}ms "
                  f"pre={tm['preprocess_ms']}ms "
                  f"inference={tm['inference_ms']}ms "
                  f"post={tm['postprocess_ms']}ms "
                  f"server_total={tm['server_total_ms']}ms")
            for d in dets:
                print(f"    {d['class_name']} conf={d['confidence']} "
                      f"box={d['box_xyxy']}")
            summary[name] = {"total_ms": round(total_ms),
                             "inference_ms": tm["inference_ms"],
                             "server_total_ms": tm["server_total_ms"],
                             "detections": len(dets)}

        # 存在しないファイル名: 短い timeout で not_found（終了コード3）
        proc, ms = run_get(port, "no_such.jpg", "--timeout", "300")
        check(proc.returncode in (2, 3),
              f"not_found 終了コード2/3 (got {proc.returncode})")
        resp = json.loads(proc.stdout)
        check(resp["status"] == "not_found", "not_found status")
        print(f"no_such.jpg: {ms:.0f}ms で not_found（timeout 300ms 指定）")
        summary["not_found_ms"] = round(ms)

        # ping / status
        proc, _ = run_get(port, "ping")
        check(proc.returncode == 0
              and json.loads(proc.stdout)["status"] == "ok", "ping ok")
        proc, _ = run_get(port, "status")
        st = json.loads(proc.stdout)
        check(proc.returncode == 0 and st["processed"] == 2
              and st["stored_results"] == 2 and st["unretrieved"] == 0,
              f"status processed=2 unretrieved=0 ({st})")
        print(f"status: {st}")

        # ---- 複数ファイル対応（引数なし get = 処理順消費）----
        def drop(name):
            tmp_path = os.path.join(inbox, name + ".tmp")
            shutil.copyfile(SAMPLE, tmp_path)
            os.rename(tmp_path, os.path.join(inbox, name))

        def raw_status():
            with socket.create_connection(("127.0.0.1", port),
                                          timeout=5) as s:
                s.sendall(b'{"cmd":"status"}\n')
                return json.loads(s.recv(65536).decode("utf-8"))

        def wait_processed(n, timeout_s=30):
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                if raw_status()["processed"] >= n:
                    return
                time.sleep(0.05)
            raise AssertionError(f"processed が {n} に到達しない")

        def get_next(timeout_ms=10000):
            proc, ms = run_get(port, "--timeout", str(timeout_ms))
            return proc, ms, json.loads(proc.stdout)

        processed = raw_status()["processed"]

        # (1) 3ファイル投入 -> 完了後、引数なし get で処理順に返る
        seq1 = ["seq1_a.jpg", "seq1_b.jpg", "seq1_c.jpg"]
        for nm in seq1:
            drop(nm)
        wait_processed(processed + 3)
        processed += 3
        check(raw_status()["unretrieved"] == 3, "未取得3件")
        got = []
        for _ in seq1:
            proc, ms, resp = get_next()
            check(proc.returncode == 0 and resp["status"] == "done"
                  and len(resp["detections"]) == 5,
                  f"引数なし get done ({resp.get('name')})")
            got.append(resp["name"])
        check(got == seq1, f"処理順に返る {got} == {seq1}")
        # 空になったら引数なし get はタイムアウト（終了コード2、消費なし）
        proc, ms, resp = get_next(timeout_ms=300)
        check(proc.returncode == 2 and resp["status"] == "timeout",
              f"空で引数なし get は timeout/2 (got {proc.returncode})")
        print(f"(1) 処理順消費: {got}、空getは{ms:.0f}msでtimeout")
        summary["seq_order"] = got

        # (2) 途中をファイル名指定で取得したら引数なし get では飛ばされる
        seq2 = ["seq2_a.jpg", "seq2_b.jpg", "seq2_c.jpg"]
        for nm in seq2:
            drop(nm)
        wait_processed(processed + 3)
        processed += 3
        proc, _, resp = get_next()
        check(resp["name"] == seq2[0], f"get -> a ({resp.get('name')})")
        proc, _ = run_get(port, seq2[2], "--timeout", "10000")
        resp_c = json.loads(proc.stdout)
        check(proc.returncode == 0 and resp_c["name"] == seq2[2],
              "ファイル名指定 get -> c")
        proc, _, resp = get_next()
        check(resp["name"] == seq2[1],
              f"c取得後は get -> b（cは飛ばす）({resp.get('name')})")
        proc, ms, resp = get_next(timeout_ms=300)
        check(proc.returncode == 2 and resp["status"] == "timeout",
              "全部取得後は引数なし get timeout")
        print("(2) 飛ばし: get=a, get seq2_c, get=b, 次はtimeout")
        summary["skip_order"] = [seq2[0], seq2[2], seq2[1]]

        # (3) ファイル名指定の再取得（冪等）。引数なしで消費済みでも可
        for nm in (seq2[2], seq2[0]):
            proc, _ = run_get(port, nm, "--timeout", "10000")
            resp = json.loads(proc.stdout)
            check(proc.returncode == 0 and resp["name"] == nm
                  and resp["status"] == "done"
                  and len(resp["detections"]) == 5,
                  f"冪等再取得 {nm}")
        print("(3) 冪等再取得: seq2_c / seq2_a とも再取得可")

        # (4) 結果が無い状態で引数なし get を先に呼び、投入後に返る
        waiter = subprocess.Popen(
            [PY, os.path.join(ROOT, "get.py"), "--timeout", "15000",
             "--port", str(port)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(0.5)
        check(waiter.poll() is None, "引数なし get がブロック中")
        t_drop = time.perf_counter()
        drop("seq3_a.jpg")
        out, err = waiter.communicate(timeout=30)
        block_ms = (time.perf_counter() - t_drop) * 1000
        resp = json.loads(out)
        check(waiter.returncode == 0 and resp["name"] == "seq3_a.jpg"
              and resp["status"] == "done",
              f"ブロック待ち get が投入後に返る ({resp.get('name')})")
        processed += 1
        print(f"(4) ブロック待ち: 投入〜get完了 {block_ms:.0f}ms")
        summary["blocking_get_ms"] = round(block_ms)

        # (5) 並行する引数なし get には別々の結果が渡る
        seq4 = ["seq4_a.jpg", "seq4_b.jpg"]
        waiters = [subprocess.Popen(
            [PY, os.path.join(ROOT, "get.py"), "--timeout", "15000",
             "--port", str(port)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for _ in seq4]
        time.sleep(0.3)
        for nm in seq4:
            drop(nm)
        names = []
        for w in waiters:
            out, err = w.communicate(timeout=30)
            check(w.returncode == 0, f"並行 get 終了コード0 ({err})")
            names.append(json.loads(out)["name"])
        check(sorted(names) == seq4,
              f"並行引数なし get は別々の結果 {names}")
        processed += 2
        print(f"(5) 並行 get: {names}（重複なし）")
        summary["concurrent_get"] = names

        st = raw_status()
        check(st["processed"] == processed and st["unretrieved"] == 0
              and st["waiting"] == 0, f"最終 status ({st})")
        print(f"最終 status: processed={st['processed']} "
              f"unretrieved={st['unretrieved']} waiting={st['waiting']}")

        # get クライアント起動＋往復オーバーヘッド（ping 7回、中央値）
        ping_times = []
        for _ in range(7):
            proc, ms = run_get(port, "ping")
            check(proc.returncode == 0, "ping overhead run")
            ping_times.append(ms)
        med = statistics.median(ping_times)
        print(f"get.py ping 壁時計: 中央値 {med:.0f}ms "
              f"(min {min(ping_times):.0f} / max {max(ping_times):.0f}, "
              f"n=7) ※Python起動込み")
        summary["get_ping_median_ms"] = round(med)

        # 参考: 生ソケット ping 往復（クライアント起動を除くプロトコル分）
        raw_times = []
        for _ in range(7):
            t0 = time.perf_counter()
            with socket.create_connection(("127.0.0.1", port),
                                          timeout=5) as s:
                s.sendall(b'{"cmd":"ping"}\n')
                s.recv(65536)
            raw_times.append((time.perf_counter() - t0) * 1000)
        raw_med = statistics.median(raw_times)
        print(f"生ソケット ping 往復: 中央値 {raw_med:.2f}ms (n=7)")
        summary["raw_ping_median_ms"] = round(raw_med, 2)

        # 接続失敗の終了コード4
        proc, _ = run_get(free_port(), "ping")
        check(proc.returncode == 4,
              f"接続失敗 終了コード4 (got {proc.returncode})")

        print("\nSUMMARY " + json.dumps(summary, ensure_ascii=False))
        print("ALL TESTS PASSED")
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
        print(f"サーバー停止 (returncode={server.returncode})")
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
