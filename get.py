"""RF-DETR 常駐サーバー用 get クライアント（試作、2026-12-13 作成）。

使い方:
  get.py              [--timeout ms] [--out 結果JSONパス] [--port 8765]
                      引数なし: 処理完了順に、未取得の次の結果を消費して返す
  get.py <ファイル名> [--timeout ms] [--out 結果JSONパス]
                      [--host 127.0.0.1] [--port 8765]
                      ファイル名指定: そのファイルの結果（冪等、再取得可）
  get.py ping   [--port N]
  get.py status [--port N]

結果が出るまでサーバー側でブロックして待つ。結果JSONは --out ファイルへ
書く（省略時は標準出力）。HALCON の system_call は標準出力を捕まえられない
ため、実運用では --out を使う想定。

終了コード: 0=成功(done/ok) 2=タイムアウト 3=not_found/推論エラー
            4=接続失敗 64=引数エラー
標準ライブラリのみ使用（起動を軽くするため。本番は C#/C++ exe 化を想定）。
"""
import json
import socket
import sys

EXIT = {"done": 0, "ok": 0, "timeout": 2, "not_found": 3, "error": 3}


def parse_args(argv):
    opts = {"host": "127.0.0.1", "port": 8765, "timeout": 5000, "out": None}
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--host", "--port", "--timeout", "--out"):
            if i + 1 >= len(argv):
                raise ValueError(f"{a} には値が必要です")
            v = argv[i + 1]
            i += 2
            if a == "--host":
                opts["host"] = v
            elif a == "--port":
                opts["port"] = int(v)
            elif a == "--timeout":
                opts["timeout"] = int(v)
            else:
                opts["out"] = v
        elif a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        elif a.startswith("--"):
            raise ValueError(f"不明なオプション: {a}")
        else:
            pos.append(a)
            i += 1
    if len(pos) > 1:
        raise ValueError("ファイル名（または ping / status）は最大1つまでです")
    return (pos[0] if pos else None), opts


def request(opts, payload, wait_ms):
    with socket.create_connection((opts["host"], opts["port"]),
                                  timeout=5) as sock:
        sock.settimeout(wait_ms / 1000.0 + 5)
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.decode("utf-8"))


def main(argv):
    try:
        target, opts = parse_args(argv)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(__doc__, file=sys.stderr)
        return 64

    if target in ("ping", "status"):
        payload, wait_ms = {"cmd": target}, 5000
    elif target is None:
        # 引数なし: 処理順の次の未取得結果（name を送らない）
        payload = {"cmd": "get", "timeout_ms": opts["timeout"]}
        wait_ms = opts["timeout"]
    else:
        payload = {"cmd": "get", "name": target,
                   "timeout_ms": opts["timeout"]}
        wait_ms = opts["timeout"]

    try:
        resp = request(opts, payload, wait_ms)
    except OSError as exc:
        print(f"error: 接続失敗 {opts['host']}:{opts['port']} ({exc})",
              file=sys.stderr)
        return 4

    text = json.dumps(resp, ensure_ascii=False, indent=1)
    if opts["out"]:
        with open(opts["out"], "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return EXIT.get(resp.get("status"), 3)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
