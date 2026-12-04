# SHINARI-2D bundled sample

**English** | [日本語](#shinari-2d-同梱サンプル)

The sample project opens on first launch. It opens once more on the first launch after an update that changes its display. It lets you try result display and time-series graphs before analyzing your own images. The color range is fixed at −0.03 to +0.03 to reproduce the logo, so the ⚠ saturation mark is not shown while the bundled sample's stored results are displayed.

## Files and use

- `SHINARI-Logo-2D.dicproj` stores the sample's settings and displacement and strain fields.
- `SHINARI-Logo-2D.tif` contains 11 synthetic speckle images: one reference and 10 deformed images, displayed behind the stored results.

Keep the two files together. The project refers to the TIFF by filename; if the TIFF is missing, the stored numerical fields still open, but the background images do not appear.

Try changing the displayed quantity, frame, and color range, then right-click a point in the image to open its time-series graph. To reopen the sample, choose **File → Load project (.dicproj)…** and select the project in `samples`.

When you open your own images in the sample's tab, its analysis and image-processing settings return to the defaults, unless you have loaded an analysis preset from the File menu or saved the sample as your own project. In those cases, the current settings are kept. Set up the analysis after opening your input.

Before running a batch, open your input on the **Single analysis** tab or load batch settings from a file.

The first save opens a file dialog; choose a different location to keep the bundled sample. See the built-in **Help** tab for analysis instructions.

## What the sample can show

The displacement field was prescribed by an idealized plate-deformation formula; SHINARI-2D calculated strain from that stored displacement. It did **not** estimate displacement by matching the TIFF images. The stored correlation field is 1.0 everywhere and is not an image-matching score.

The opening display reproduces the logo using out-of-plane strain estimated from the stored in-plane strains under a constant-volume assumption; it is an estimate, not a thickness measurement. In Standard Mode, this display is available only for the bundled sample's stored results; starting a new analysis or opening other input ends it. The sample opens at the last frame with SHINARI Blue Glow, a color range of −0.03 to +0.03, and 60% opacity.

Opening the sample checks that the project, TIFF, stored fields, and display controls work on your computer. It does not test DIC accuracy, noise tolerance, spatial resolution, or typical performance on experiments. The [public benchmark report](../Validation_Test_Dataset/idics_official_validation_v1/public_results/README.md) presents separate results calculated on official iDICs images with version 1.28.6. This report is included in the public-source distribution.

---

# SHINARI-2D 同梱サンプル

[English](#shinari-2d-bundled-sample) | **日本語**

初回起動時に開くサンプルプロジェクトです。サンプルの表示を更新した版へ上げた後の最初の起動でも、1回だけ開きます。自分の画像を解析する前に、結果の表示と時系列グラフを試せます。ロゴを再現するため色の範囲を−0.03から+0.03に固定しており、同梱サンプルの保存済み結果を表示している間は［⚠飽和］を表示しません。

## ファイルと操作

- `SHINARI-Logo-2D.dicproj`には、サンプルの設定と変位・ひずみの数値が保存されています。
- `SHINARI-Logo-2D.tif`には、参照画像1枚と変形後の画像10枚を含む合成スペックル画像が入っています。保存済みの結果の背景に表示されます。

2つのファイルは同じフォルダに置いてください。プロジェクトはTIFFをファイル名で参照します。TIFFがなくても数値は開けますが、背景画像は表示されません。

表示する量、フレーム、色の範囲を変え、画像上の点を右クリックして時系列グラフを開いてみてください。サンプルを開き直すときは、［ファイル］→［プロジェクト読込(.dicproj)…］で`samples`内のプロジェクトを選びます。

サンプルと同じタブで自分の画像を開くと、解析・画像処理設定は初期値に戻ります。ただし、ファイルメニューから解析設定のプリセットを読み込んだ後や、サンプルを自分のプロジェクトとして保存した後は、その時点の設定を保持します。設定は入力を開いてから行ってください。

一括解析を行うには、先に［シングル解析］で自分の入力を開くか、一括解析の設定ファイルを読み込みます。

初めて保存するときは保存先を選ぶ画面が開きます。同梱サンプルを残すため、別の場所に保存してください。解析手順はアプリ内の［ヘルプ］タブで確認できます。

## このサンプルで確認できること

変位は、理想化した板の変形を表す数式から与えたものです。SHINARI-2Dで、その保存済みの変位からひずみを計算しました。TIFF画像を照合して変位を測った結果ではありません。相関値も全点が1.0の保存値であり、画像の一致度を表すものではありません。

最初はロゴの図柄を表示します。表示している量は、保存済みの面内ひずみから体積一定を仮定して推定した奥行き方向ひずみであり、厚さを直接測った値ではありません。標準解析では、この表示は同梱サンプルの保存済み結果に限り使え、新しい解析や別の入力へ切り替えると終了します。最終フレームをSHINARI Blue Glow、色の範囲−0.03から+0.03、不透明度60%で表示します。

サンプルを開いて確認できるのは、プロジェクト、TIFF、保存済みの数値を読み込み、画面で表示できることです。DICの測定精度、ノイズへの強さ、空間分解能、実験画像での性能は確かめられません。別途、iDICs公式画像を1.28.6で解析した[公開ベンチマーク報告（英語）](../Validation_Test_Dataset/idics_official_validation_v1/public_results/README.md)があります。この資料は公開ソース配布物に含まれます。
