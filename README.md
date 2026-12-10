# asr-speaker-adapt

自分の声・話し方・マイクに合わせて、ローカルで動く日本語音声認識（ASR）モデルを少量データで個人適応（ファインチューニング）するためのコードです。

現在は [`third-intelligence/Haas-ja-v1.0`](https://huggingface.co/third-intelligence/Haas-ja-v1.0) 向けのレシピを収録しています。新しいモデルが出たら `recipes/` に追加していく想定です。

## 構成

```
common/
  prepare_data.py       録音セット → 学習・評価用 manifest（データ拡張、アンカー音声の混合、語彙・リークチェック）
  evaluate_sherpa.py    sherpa-onnx モデルの CPU 評価（CER・読み CER・完全一致・遅延、複数モデル比較）
recipes/haas-ja/
  train.py              NeMo での学習・評価・重み平均（WiSE-FT / model soup）
  export_sherpa_onnx.py .nemo → sherpa-onnx FP32 → 4-bit/int8 量子化（約459 MB）→ 検証
  colab_train.ipynb     Colab GPU で学習から評価まで
  colab_export_onnx.ipynb  Colab CPU で ONNX 変換・量子化
```

## 流れ

### 1. 録音を用意する

利用シーンと同じマイク・話し方で、読み上げ文を録音します。録音セットごとに次の形で置きます。

```
my_normal/metadata.csv     # "id|text" ヘッダ付きのパイプ区切り（category 列などがあっても可）
my_normal/wavs/<id>.wav
```

学習用とは別に、評価専用のセットも必ず録っておきます。

### 2. manifest を作る（ローカル）

```bash
pip install numpy scipy soundfile   # ffmpeg も必要
python common/prepare_data.py \
  --train normal=rec/normal_train --train whisper=rec/whisper_train \
  --eval normal=rec/normal_test   --eval whisper=rec/whisper_test \
  --anchor-manifest anchor/train.jsonl --anchor-count 400 --anchor-path-prefix /content/data/anchor \
  --tokens path/to/haas-ja-v1.0-q/tokens.txt \
  --text-map text_map.tsv \
  --out data --path-prefix /content/data
tar -cf data.tar data   # アンカー音声の wav も同じ tar の data/anchor/ に入れておく
```

- **データ拡張**：`--augment 3`（既定）で、原音に話速 0.93 倍・1.07 倍の版を加えて 3 倍にします。音量の揺らぎと弱いノイズも付けます。
- **アンカー音声**：`--anchor-manifest` に、同じ話者の普段の発話（別マイクでも可）を数百文ほど混ぜます。ターゲット音声が数分〜数十分しかないと、これがないと学習が崩れます。
- **語彙チェック**：ベースモデルの `tokens.txt` にない文字が残ると止まります。英単語などは `--text-map` の TSV（例：[`common/text_map.example.tsv`](common/text_map.example.tsv)）で読みに置き換えます。Haas-ja の語彙には英大文字がないため、小文字に揃えます。
- **リークチェック**：評価セットと同じ文が学習データにあると止まります。

### 3. 学習する（Colab GPU）

`data.tar` と `recipes/haas-ja/train.py` を Google Drive に置き、`colab_train.ipynb` を GPU ランタイムで上から実行します。コマンドで直接動かす場合は次のとおりです。

```bash
python recipes/haas-ja/train.py --mode encoder_only --encoder-top-k 0 \
  --base-nemo Haas-ja-v1.0.nemo --train-manifest data/manifests/train.jsonl \
  --val-manifest data/manifests/eval_normal.jsonl --test-manifest data/manifests/eval_normal.jsonl \
  --out-dir runs/ft --lr 1e-5 --epochs 10 --batch-size 4 --grad-accum 4 --fused-batch-size 4
```

Haas-ja は KDA（flash-linear-attention / Triton）と NeMo の TDT 損失（numba.cuda）を使うため、CUDA GPU が必要です（Mac の MPS や TPU では動きません）。損失は元モデルと同じ TDT 損失で、追加の損失や正則化はありません。

| `--mode` | 内容 |
| :--- | :--- |
| `encoder_only` | 言語側（Prediction / Joint Network）と BatchNorm を凍結し、Encoder の上位 `--encoder-top-k` 層（0 なら全24層）だけを更新 |
| `full` | 全パラメータを更新（比較用。少量データだと崩れやすい） |
| `wise_ft` | `w = w_base + α(w_ft − w_base)` の重み平均。`--alphas` を検証データで探索し、最良の `.nemo` を保存 |
| `eval_only` / `smoke` | 評価のみ / 3 ステップの動作確認 |

### 4. ONNX に変換して使う（Colab CPU）

`colab_export_onnx.ipynb`（GPU 不要）で FP32 ONNX と量子化 ONNX（4-bit MatMul + int8 pointwise Conv、約459 MB）を作ります。出力の `encoder.quantized.onnx` / `encoder.data` / `decoder.onnx` / `joiner.onnx` / `tokens.txt` は、そのまま sherpa-onnx の `nemo_transducer` として読み込めます。

### 5. 評価する（ローカル CPU）

```bash
pip install sherpa-onnx pykakasi soundfile numpy
python common/evaluate_sherpa.py \
  --model base=models/haas-ja-v1.0-q --model tuned=models/tuned-q \
  --manifest normal=data/manifests/eval_normal.jsonl --manifest whisper=data/manifests/eval_whisper.jsonl \
  --app-preprocess --out results.json
```

Haas 以外の sherpa-onnx transducer も評価できます。たとえば Kanaria なら `--model-type ""` を付けます。`--app-preprocess` を付けると、Push-to-Talk アプリ相当の前処理（小さい入力の増幅、無音トリム、端のパディング）をかけてから認識します。

## 試して分かったこと（Haas-ja-v1.0）

ターゲット音声は、普段の小声の音声入力とささやき声（ウィスパー）の2種類で、録音は合計約20分（3倍に拡張）です。これに同一話者の普段の発話を約47分（400音声）混ぜて学習し、量子化 ONNX のまま未見のテスト文で評価しました。

| モデル | 通常音声 test 30文<br>読み CER / 完全一致 | ウィスパー音声 test 50文<br>読み CER / 完全一致 |
| :--- | :---: | :---: |
| ベース（Haas-ja-v1.0） | 4.37% / 12 | 11.09% / 14 |
| 通常音声のみで学習（上位12層＋WiSE-FT α=0.85） | 1.29% / 17 | 8.26% / 20 |
| 通常音声＋ウィスパー音声で学習（全24層、LR 1e-5、10 エポック） | **1.19% / 19** | **4.37% / 29** |

- アンカー音声だけ、あるいはターゲット音声だけでは改善しませんでした。少量のターゲット音声に数百文のアンカーを混ぜて初めて安定しました。
- 通常の小声なら、言語側を凍結して Encoder の上位12層だけを更新し、ベースと重み平均するのが最も良い結果でした。
- ささやき声は入口の音響から違うため、Encoder を全24層まで開放すると大きく改善しました。データ拡張を 6 倍まで増やすと過学習しました。
- 量子化（約2.5 GB → 459 MB）による劣化は CER で 0.2〜0.3 pt 程度でした。
- 1 回の学習は Colab T4 で約15〜40分（約1,500音声）です。

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)）。ベースモデルとその学習データ、および ONNX 変換で使う `fla_cpu_shim.py`（[`oboroge0/Haas-ja-v1.0-onnx-quantized`](https://huggingface.co/oboroge0/Haas-ja-v1.0-onnx-quantized)）には、それぞれのライセンスと利用条件があります。
