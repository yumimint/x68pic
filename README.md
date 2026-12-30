# x68pic

x68pic は、シャープのレトロパソコン X68000 シリーズの標準画像フォーマット（.PIC）を Python で扱うためのライブラリです。

## 特徴

- 全機種対応:

    PICの仕様にある全機種(X68000, PC-88VA, FM-TOWNS, MAC, 汎用)をサポートしています。

    ※当モジュールでエンコードしたPICを本家`pic.r`、`apicg.r`、[OPTPiX Snap](https://www.webtech.co.jp/products/old_products.html)にて確認しました。
    X68以外の機種については「 *OPTPiXで読めたのだからたぶん大丈夫* 」 に依拠しております。(^^;)

- 高品質なエンコード:

    24bit カラーなどの高色階調画像を 16/15/12/8bit へ変換する際、
    ディザリング（Dithering） を適用して階調を維持したまま変換可能です。

- エコシステム連携: numpy 配列を介して Pillow 等の主要ライブラリとシームレスに連携します。

## インストール

```sh
git clone https://github.com/yumimint/x68pic.git
cd x68pic
pip install .
```

または

```sh
pip install git+https://github.com/yumimint/x68pic.git
```

※ 依存ライブラリ: numpy, pillow（x68pic-lightning を使う場合のみ glfw / PyOpenGL も必要です）

## 使い方

### PIC ファイルを読み込む (Decode)

```Python
import x68pic

with open("input.pic", "rb") as f:
    img = x68pic.decode(f)
img.save("output.png")
```

### PICファイルを生成する (Encode)

```Python
import x68pic
from PIL import Image

img = Image.open("photo.jpg")

with open("output.pic", "wb") as f:
    # 15bit(32768色)モードでエンコード
    x68pic.encode(f, img, bpp=15)
```

NumPy配列を渡す場合は、デフォルトでBGR順（OpenCV互換）として扱います。
RGB順の配列なら `order="rgb"` を指定してください。
グレースケールやRGBA等のPillow画像は、内部でRGBへ変換してからエンコードします。

#### x68pic-lightning コマンド

`usage: x68pic-lightning [-h] [--step STEP] [--pause [SEC]] [--windowed] [--monitor N] [--square] [--shuffle] [--linear] [path ...]`

簡易PICビューアです。名前の通り稲妻が走ります。
GLFW + OpenGL でフルスクリーン表示し、アスペクト補正して最大サイズで表示します。
`path`で指定したファイルを表示します。
ディレクトリを指定すると配下の*.picを探し出して表示します。

![x68pic-lightning](https://raw.githubusercontent.com/yumimint/x68pic/refs/heads/develop/pic-lightning.jpg) [元画像](https://copilot.microsoft.com/imagine/UHQKECaEAQNBAnSGFjeRG)

キー操作:

| キー | 動作 |
| ---- | ---- |
| Esc / Q | 終了 |
| Space / Enter / → / クリック | 展開中は展開だけスキップして完成画像を表示、表示後は次の画像へ |
| P | 一時停止 / 再開 |
| A | アスペクト補正の切り替え（実機表示比率 ⇔ 正方形ピクセル） |
| F | フルスクリーン / ウィンドウ切り替え |
| L | 補間の切り替え（ニアレスト ⇔ リニア） |
| M | マーク（--pause 中にパスを標準出力） |

アスペクト補正は実機の表示比率に寄せます。判定は `x68pic.ut` が行い、
[PIC拡張ヘッダ](http://retropc.net/x68000/software/graphics/pic/picheader.htm)の
XS（768x512正方形モード）/XF（15kHz）や、GP形式の aw/ah（ドット比）を読みます。
拡張ヘッダが無ければ、512x512以下はドット比1.44（31kHz）、
16色と横512超は768x512モード（ドット比0.96）と推定します。
表示順をランダムにしたい場合は `--shuffle`、
正方形ピクセルで起動したい場合は `--square`、ウィンドウ表示は `--windowed`、
表示モニタは `--monitor N` で指定できます。

--pauseオプションのポーズ中に*mキー*を押すとそのファイルのパスを標準出力します。
以下のような活用が可能です。

```sh
# コレクションの中から選んだ画像をカレントディレクトリへコピーする
x68pic-lightning /path/to/collection --pause | xargs cp -pv --target-directory=.
```

遅すぎて焦れったいときは--stepを大きくするとよいです。

デコーダ・エンコーダが本体なので、表示まわりの依存は任意依存です。
lightning オプション付きでインストールしてください。

```shell
pip install 'x68pic[lightning]'
# ソースから使う場合
uv run --extra lightning x68pic-lightning /path/to/collection
```

### x68pic コマンド

`usage: x68pic [-h] [--version] [-o OUT] [-b BPP] [-t TYPE] [-m MODE] [-c COMMENT] [--reform ORDER] [--dither N] [--show] [--force] input [output]`

Pillowがサポートしている各種画像形式とPICを相互に変換できます。

- `input`がPICならデコード、そうでなければエンコードします。（拡張子で判定）
- `output`は省略できます。
    その場合、`input`の拡張子を`.pic`あるいは`.png`としたファイル名を用います。以下の例ではカレントディレクトリに`hoge.png`が生成されます。

    ```sh
    x68pic dennouclub/garou/hoge.pic
    ```

- `input`に`-`を指定するとクリップボードを読み込みます。
    ファイル名は`clipboard_#`となります。(#はタイムスタンプ)

#### 一括変換

`input`にZIPファイルかディレクトリを指定すると、中の`.pic`（大文字含む）を
まとめてPNGへ変換します。フォルダ構造は保たれます。

```sh
x68pic pic.zip -o png      # pic.zip 内のPICを png/ 以下へ
x68pic pics/ png           # ディレクトリでも可。出力先の既定は ./png
```

- 壊れたPICは名前を出して飛ばし、最後に成功/失敗/スキップの件数を表示します。
  1件でも失敗したら終了コードは1です。
- 先頭に `0xE5` が付いたPICや、途中で切れているPICは読めたところまで救済します。
  ExLZ圧縮されたPIC（Final Max-Speedなど）も自動で展開します。
- 既存のPNGはスキップします。上書きするには `--force` を付けます。
- `ART.PIC` と `art.pic` のような同名衝突は `art_2.png` のように分けて保存します。
- `--sheet` を付けると、出力先の `_contact/` にサムネイル一覧（コンタクトシート）も作ります。
  既定は8列×8行で1枚64点、`--sheet-cols` / `--sheet-rows` で変更できます。
  壊れたPICは赤いNGセルとして表示されます。

  ```sh
  x68pic pic.zip -o png --sheet
  ```

- `--aspect` でアスペクト比（ドット比）を反映できます。判定は `x68pic.ut` によります
  （拡張ヘッダのXS/XF、GP形式のaw/ah、それ以外は推定）。

  ```sh
  x68pic pic.zip -o png --aspect resize    # 正方ドットになるよう横幅をリサイズ
  x68pic pic.zip -o png --aspect metadata  # ピクセルそのまま、PNGのpHYsにドット比を記録
  ```

  `--sheet` のサムネイルも、指定時は表示比率で描かれます。

#### オプション

##### --reform ORDER

画像編集ツールを立ち上げるまでもない、ちょっとした簡単な加工ができます。
クリップボード入力と組み合わせると便利かもしれません。

以下のディレクティブを指定できます。カンマ区切りで複数指定可。

| 機能 | ディレクティブ | 例 | 説明 |
| ---- | ---- | ---- | ---- |
| 余白追加 | 横:縦#色 | `3:2#fff` | 比率が横:縦になるよう余白を追加します。 |
| リサイズ | 横x縦 | `320x240` | 指定サイズへリサイズします。 |
| 長辺サイズ制限 | L長さ | `L256` | 大きい画像を指定サイズへ収めます。(縦横比維持) |

#### コマンド使用例

##### png -> pic (エンコード)

```sh
x68pic input.png output.pic
```

##### pic -> png (デコード)

```sh
x68pic input.pic output.png
```

##### PIC画像を表示 (--show)

```sh
x68pic --show input.pic
```

エンコードするときに --show するとエンコード結果を表示します。

##### PC-88VAの4096色モード

```sh
x68pic -t1 -b12 foobar.bmp
```

##### PC-88VAの特殊256色モードでエンコード

一見16bitカラーだが実は8bitカラーという形式です。
`-m2`でモード2を指定します。

```sh
x68pic -t1 -b8 -m2 foobar.bmp
```

##### 正方(1:1)でエンコード

```sh
x68pic -t15 foobar.bmp
```

以下のタイプは正方(1:1)となります。

| Type | option |
| ---- | ---- |
| 汎用 | `-t15` |
| FM-TOWNS | `-t2` |
| MAC | `-t3` |

[PIC 拡張ヘッダ](http://retropc.net/x68000/software/graphics/pic/picheader.htm)を使って正方にする方法もあります。ただしOPTPiXは非対応のようです。（OPTPiX Snap 4.03.00-MP）

```sh
x68pic -c /MM/XSS: foobar.bmp
```

##### クリップボードからX68000用フルスクリーン画像を生成する (--reform)

入力画像の縦横比を4:3に余白を追加して512x512へリサイズします。

```sh
x68pic --reform 4:3,512x512 -
```

## 開発

コミット時に Ruff のチェックとフォーマットを自動実行するには、クローンごとに一度だけ pre-commit フックを登録してください。

```sh
uv run pre-commit install
```

テストは pytest で実行できます。

```sh
uv run pytest
```

`tests/test_known_issues.py` には、既知の不具合を `xfail` として記録してあります。
修正したら該当テストが XPASS で落ちるので、その時点で `xfail` を外してください。

## 謝辞

開発には以下の資料を参考にさせて頂きました。この場を借りて深く感謝申し上げます。

- [PICフォーマット仕様書](https://www.vector.co.jp/soft/data/art/se003198.html)

    いわずもがな

- [GORRY's Homepage - X68Index](https://gorry.haun.org/x68index.html) apicgソースコード

    機種タイプ15(汎用)におけるパレットのビット長の解釈について参考になりました。

## ライセンス

MIT License

## 作者

yumimint <i.yumimint@gmail.com>
