# DropAndDetect

画像ファイルを置くと検出され、`get` コマンドで結果を取得できる、RF-DETR の常駐検出サーバーです。

モデルを読み込んだまま常駐するので、コマンドを呼ぶたびにプロセス起動とモデル読み込みを行う一回起動型に比べて、1枚あたりの待ち時間を大幅に短くできます。HALCON の `system_call` など、DOSコマンド経由でしか連携できないシステムへの組み込みを想定しています。

## 仕組み

```
[呼び出し側: HALCON等]                 [常駐サーバー server.py]
  画像を一時名で保存                       inboxフォルダを監視
  本名へリネーム  ───────────────────▶    リネームを検知して推論
                                          結果をメモリに保持
  get コマンド実行 ───────────────────▶    結果を返す（出るまで待つ）
  結果JSONを読む  ◀───────────────────
```

- 保存側は一時名（例 `frame001.jpg.tmp`）へ書き、本名（`frame001.jpg`）へリネームします。サーバーは対象拡張子（.bmp/.jpg/.jpeg/.png）のファイル出現をトリガーにするため、書き込み途中の画像を読む事故が起きません。
- ファイル名は連番や日時で一意にしてください。同名の再投入は旧結果を置き換えます。
- 結果はメモリ上に保持され、TTL（既定600秒）と最大件数（既定1000件）で破棄されます。

### get の2方式（複数ファイル対応）

- `get`（引数なし）: 処理完了順に、未取得の結果を1件取り出して返します。取り出した結果は消費済みになり、次回は次の結果が返ります。
- `get <ファイル名>`: そのファイルの結果を返します。未取得キューに残っていればそこから除去されるため、引数なしgetで二重に返ることはありません。TTL内なら再取得可能（冪等）です。

どちらも結果が出るまでブロックして待ちます（タイムアウト付き）。タイムアウト時は結果を消費しません。

### 処理後ファイルの扱い

処理が終わった画像ファイルは、画像フォルダ（inbox）の中の `done/`（推論エラー時は `error/`）へ移動します。inbox 直下に残し続けると監視（ポーリング）が重くなり、サーバー再起動時に残っていた全ファイルが再処理されてしまうためです。結果JSONの `stored_path` に移動先パスが入ります。`done/` に同名ファイルがある場合は `frame001_1.jpg` のように連番サフィックスを付けて上書きしません。移動先は `--done-dir` / `--error-dir` で変更できます。

移動後の保持は `--done-policy` の3設定から選びます。

- `--done-policy max`（既定）: `done/` へ移動し、最新 `--done-max` 件（既定1000）だけ残して、古いものから削除します。`error/` も同じ上限で整理されます。起動時にも上限超過分を整理します。
- `--done-policy keep`: `done/` へ移動して全部残します。掃除は運用側で行ってください。
- `--done-policy delete`: 移動せず、処理後すぐに削除します（`stored_path` は null）。ただしエラー画像はデバッグ証跡として、delete でも `error/` へ移動して残します。

処理中に同名ファイルが再投入された場合は、新しい版を誤って移動しないよう署名照合で保護し、新しい版は通常どおり再検出されます。

起動時に inbox 直下に残っているファイルは、未処理として処理します（クラッシュ復旧のため）。旧バージョンで inbox に処理済みファイルが溜まっている場合は、起動前に退避してください。そのまま起動すると全件再処理されます。

## クイックスタート

### 1. 環境構築

Windows:

```
setup_venv.bat
```

Linux / macOS:

```
./setup_venv.sh
```

### 2. ONNXモデルの用意

モデルファイル（重み）はリポジトリに含めていません。書き出し用依存を入れて、RF-DETR Nano を ONNX 化します（初回は重みを自動ダウンロードします）。

```
venv\Scripts\python -m pip install -r requirements-export.txt
venv\Scripts\python tools\export_onnx.py
```

`models/rfdetr-nano.onnx` が生成されます。既に ONNX ファイルがある場合は `models/` に置くか、サーバー起動時に `--model` で指定してください。

### 3. サーバー起動

```
venv\Scripts\python server.py
```

`READY` と表示されれば受付開始です。主なオプション: `--inbox DIR`（既定 `./inbox`）、`--port 8765`、`--model PATH`、`--threshold 0.5`、`--threads 2`、`--ttl 600`、`--max-results 1000`、`--poll-ms 5`、`--done-policy keep|max|delete`（既定 `max`）、`--done-max 1000`、`--done-dir DIR`（既定 `inbox/done`）、`--error-dir DIR`（既定 `inbox/error`）。

### 4. 画像投入と結果取得

画像を `inbox/` に一時名で保存して本名へリネームした後:

```
venv\Scripts\python get.py frame001.jpg --timeout 800 --out frame001.json
```

引数なしなら処理順の次の結果が返ります。

```
venv\Scripts\python get.py --timeout 800 --out result.json
```

`--out` を省略すると標準出力へ JSON を出します。`ping` / `status` サブコマンドもあります。

### 結果JSON

```json
{
  "name": "frame001.jpg",
  "status": "done",
  "detections": [
    {"label": "person", "score": 0.948, "box": [x1, y1, x2, y2]}
  ],
  "timing": {"queue_wait_ms": 0.5, "preprocess_ms": 40.0,
             "inference_ms": 300.0, "postprocess_ms": 1.0}
}
```

`box` は元画像のピクセル座標（xyxy）です。クラス名は COCO の主要カテゴリのみ対応表に入れてあり、未知のIDは数値のまま返ります。自前学習モデルを使う場合は `server.py` の対応表を差し替えてください。

## HALCON 連携の手順

1. `write_image` で一時名（例 `inbox/frame001.jpg.tmp`）へ保存する。
2. 本名（`inbox/frame001.jpg`）へリネームする。これが検出のトリガーになります。
3. `system_call` で get を実行する。例: `get.exe frame001.jpg --timeout 800 --out frame001.json`
4. 終了コードを確認し、結果JSONを読む。

HALCON の `system_call` は標準出力を捕まえられないため、結果は `--out` でファイルへ書く形にしています。

## ネイティブ get（`native/`）

`get.py` と同一の引数仕様・終了コードの C++ 版です（単一ファイル、外部ライブラリなし、POSIX / Winsock 両対応）。Python 起動コストが消えるため、本番ではこちらを推奨します。

Windows（Developer Command Prompt for VS から）:

```
native\build_get.bat
```

`native\get.exe` が生成されます。使い方は `get.py` と同じです。

```
native\get.exe frame001.jpg --timeout 800 --out frame001.json
```

非ASCIIのファイル名は Windows のコードページ依存になるため、ASCII 名前提で使うのが安全です。

## プロトコルと終了コード

サーバーとは localhost TCP の JSON Lines で通信します（既定ポート8765）。

- `{"cmd":"get","name":"frame001.jpg","timeout_ms":800}` … 指定ファイルの結果
- `{"cmd":"get","timeout_ms":800}` … 処理順の次の結果
- `{"cmd":"ping"}` / `{"cmd":"status"}` … 死活確認 / 状態（処理件数、未取得件数、推論待ち件数など）

get の終了コード: 0=成功、2=タイムアウト、3=not_found／推論エラー、4=接続失敗、64=引数エラー。

## 実測値

開発用VM（CPUのみ、共有1.5コア相当の遅い環境）での実測です。実機の絶対値ではありません。

- 推論: 約0.3〜0.8秒/枚（負荷状況で変動）。一回起動型はプロセス起動＋モデル読み込みだけで約1.3秒かかり、総時間は中央値2.27秒でした。常駐化の効果はここにあります。
- TCP往復: 1ms未満。プロトコル自体は無視できます。
- `get.py` の Python 起動込み ping 往復: 中央値44.7ms（50回）。ネイティブ版（`native/get.cpp`）は中央値2.6msで約17倍速く、100ms予算のうち get 側は数msに収まります。GPU推論が10ms級になると Python 起動が支配項になるため、本番はネイティブ版を使ってください。
- 前処理（JPEGデコード＋リサイズ＋正規化）: 37〜162ms。画像形式と解像度の選定で効きます。

## ツール

- `tools/export_onnx.py` … RF-DETR Nano を `models/rfdetr-nano.onnx` へ書き出し
- `tools/detect_once.py` … 一回起動型の検出（比較・動作確認用）
- `tools/bench_onnx.py` … ONNX Runtime 推論速度の計測
- `tools/quantize_onnx.py` … FP16 / INT8動的量子化版の生成（CPUではINT8で約27%短縮を実測。精度影響は要確認）

## テスト

```
python tests/test_resident.py
```

モデルとサンプル画像はリポジトリに含めていないため、環境変数 `DROPANDDETECT_MODEL` / `DROPANDDETECT_SAMPLE` で差し替えてください（既定は `models/rfdetr-nano.onnx` と `tests/sample.jpg`）。サンプルはバスと歩行者が写り、閾値0.5で5件検出される画像を想定しています。処理順消費、ファイル名指定での飛ばし、冪等再取得、ブロック待ち、並行get、処理後ファイルの移動（inbox内done/error、同名再投入、再起動で再処理されないこと、`--done-policy keep/max/delete`）、not_found、ping/status を検証します。

## ライセンス

- 本リポジトリのコードは MIT ライセンスです（[LICENSE](LICENSE)）。
- RF-DETR の Nano / Small / Medium / Large（検出モデル）は Apache License 2.0 で、契約なしに商用利用できます。一方 Atto / Femto / Pico / XL / 2XL などは Roboflow Platform Model License 1.0 の対象で、自前環境での商用組み込みは契約が正常に続く間だけ有効です。本リポジトリでは Apache 2.0 範囲のサイズのみを想定しています。
- モデルの重みはリポジトリに含めていません。

## 未検証事項

- GPU（ONNX Runtime CUDA EP / TensorRT）での実測
- Windows実機での速度と常駐運用（自動起動・監視・ログ）。ネイティブ get の MSVC ビルド（`native/build_get.bat`）と実機速度も未検証です（Linux ではコンパイルと全経路の動作確認済み）
- HALCON `system_call` 経由のオーバーヘッド
- BMP/PNG入力時の前処理時間
- 投入が推論を上回る場合のキュー破棄方針（現状はFIFOで溜まります）
