# 再構築と検査

配布物はリリースで管理し、ソースと同じバージョンのデータを使います。通常の利用では `.blend` だけで動作します。

## 再構築

リポジトリの v1.0.0 を開き、[形状データ](https://github.com/kotaroyamame/wakyu-blender/releases/download/v1.0.0/wakyu-data.npz) をリポジトリ直下に配置します。[SHA256SUMS.txt](https://github.com/kotaroyamame/wakyu-blender/releases/download/v1.0.0/SHA256SUMS.txt) に配布物のチェックサムがあります。`build.py` も入力の SHA-256 を検査します。

Blender 5.1.2 のコマンドラインから、空のバックグラウンドプロセスで実行します。出力ファイルには未使用の名前を指定します。Blenderに付属するNumPyと標準ライブラリで構築できます。

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python build.py -- wakyu-data.npz sample.blend
blender --background --factory-startup --disable-autoexec sample.blend --python-exit-code 1 --python tests/check_blender.py -- wakyu-data.npz verification.json
```

検査はシーン内の全頂点と3つの空オブジェクトの位置を照合します。さらに、空のシーンに3本の弓を読み込み、1本だけを50フレーム動かして独立性を確認します。検査用のシーンは保存しません。

## Pythonから輪郭を取得する

Python 3.11とNumPyで確認しています。Python側の長さの単位は **mm** です。Blenderのオブジェクトに格納する頂点はメートル、操作するカスタムプロパティの値はセンチメートルです。

```python
from wakyu import Wakyu

bow = Wakyu("kyudo233")
start = bow.pull(30.0)  # 張り顔から30 mm引く
pose = bow.evaluate(530.0)  # 引き尺を530 mmにする
print(start.draw, pose.nock, pose.cords)
print(pose.arc.shape, pose.mesh.shape)
```

`mesh` は弓身721断面×24頂点と弦31断面×12頂点、`arc` は弓身の中心線です。`top` と `bottom` は弦の取付点、`nock` は筈です。別の場所に入力ファイルを置く場合は `Wakyu(data=path)` で指定します。

```sh
python3 -m unittest discover -s tests -v
python3 docs/diagram.py preview.svg
```

## 形の決め方

1. 元の作画見本3点を引き尺に応じて補間します。全長233 cm版では握りから上下の弭までを別々にたどり、弧長の比を合わせて接線の角度を取り出します。
2. 打起しの初期形から引き尺53 cmの見本へなめらかに移ります。弓身を720区間に分け、各区間の長さを変えずに接線を積分します。上下の弦がそれぞれ所定の長さになるよう、握りより先で角度の補正量を数値的に解きます。
3. 張り顔から3 cmまでの区間は、弦の上下の取付点を結ぶ線を鉛直に保ちます。以後は見本に従って握りと両端が傾きます。矢筈は弦の同じ位置にあり、引くほど上下の弦のなす角が小さくなります。
4. Blender用には1 mm刻みで計算した全頂点の変位を少数のシェイプキーに分解します。位置と重みは標準ドライバーの曲線で補間します。引き尺が同じなら、アニメーションの時刻や速度によらず同じ弓の形になります。

### v1.0.0 の検査

| 検査内容 | 結果 |
| --- | --- |
| 233 cm版、0.5 mm刻みの1,587点 | Python版との頂点差は最大0.001 mm未満 |
| 223 cm V22版、425点 | Python版との頂点差は最大0.001 mm未満 |
| 233 cm版の弓身と上下の弦 | 長さのずれはそれぞれ0.001 mm未満 |
| 保存後の再読み込みと別シーンへのアペンド | 同じ種類の弓を複数配置して独立に操作可能 |

数値はプログラムと配布ファイルの一致度を示します。実物の和弓との測定誤差を示すものではありません。
