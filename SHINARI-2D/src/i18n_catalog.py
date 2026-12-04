"""English translations for Japanese GUI strings passed to ``tr()``.

Add an entry for each new or changed ``tr("...")`` literal. Keep format
placeholders and Qt file-filter syntax consistent between the two languages.
``tests/test_i18n.py`` checks these entries.
"""
from __future__ import annotations

from src.i18n_temporal_research import TEMPORAL_RESEARCH_EN

# Japanese source -> English. Unregistered strings make tr() return the
# Japanese unchanged.
EN: dict[str, str] = {
    "複数の系列の出力先が重なっています。\n系列名を変えるか、系列ごとに保存先を分けてください。":
        "Output paths overlap across series.\nRename the series or save each series to a separate folder.",
    "FPS": "FPS",
    "FPS:": "Frame rate [fps]:",
    "スケール": "Scale",
    "補正": "Correction",
    "設定を選び直せば、保存済みの解析結果から再計算できます。": "Select the settings again to recalculate from the saved analysis results.",
    "画面で再生中の状態を AVI 動画に書き出します。\n\n  保存先: {out_path}\n  表示モード: {mode_label}\n  1倍の基準: {basis}（{src_dur:.2f}秒）\n  速度: {speed:g}倍（間引きは自動）\n  出力動画: {est_dur:.2f}秒、{out_fps:.1f}枚/秒\n  画面再生の設定時間: {gui_dur:.2f}秒\n  出力画像数: {n_out} / {total}\n{cap_msg}\n続行しますか？": "The playback shown on screen will be exported to an AVI video.\n\n  Save to: {out_path}\n  Display mode: {mode_label}\n  1x basis: {basis} ({src_dur:.2f} s)\n  Speed: {speed:g}x (automatic skipping)\n  Output video: {est_dur:.2f} s, {out_fps:.1f} frames/s\n  Screen playback duration: {gui_dur:.2f} s\n  Output frames: {n_out} / {total}\n{cap_msg}\nContinue?",
    "再生時間で1秒分戻る": "Skip back 1 second of playback",
    "再生時間で1秒分進める": "Skip forward 1 second of playback",
    "再生のペースを調整します。倍率は右の欄へ直接入力できます。": "Adjust the playback pace. Enter a multiplier directly in the field on the right.",
    "1倍は撮影FPSに基づく時間、FPS未設定なら全体10秒です。\n正の倍率を自由に入力できます。表示が遅い場合は途中の画像を自動で間引きます。": "At 1x, playback follows the frame rate, or takes 10 seconds for the whole sequence if the frame rate is not set.\nEnter any positive multiplier. Intermediate images are skipped automatically when the display is slow.",
    "1倍の基準と、現在の倍率で全体を再生する時間です。\n動画出力にも同じ時間設定を使います。": "The 1x basis and the whole-sequence duration at the current multiplier.\nVideo export uses the same timing settings.",
    "撮影FPS {fps:g} に基づく {seconds:.2f} 秒": "{seconds:.2f} s at a frame rate of {fps:g} fps",
    "FPS未設定のため全体10秒": "10 seconds for the whole sequence (FPS not set)",
    "1倍: {basis}<br>現在: {speed:g}倍・全体 {dur:.2f} 秒（間引きは自動）": "1x: {basis}<br>Current: {speed:g}x · whole sequence {dur:.2f} s (automatic skipping)",
    "撮影FPSに基づく時間": "Duration at the frame rate",
    "解析結果が未保存です。閉じると今回の解析結果が失われます。": "Analysis results have not been saved. Closing will discard the current results.",
    "保存状態を確認できません。必要な解析結果を保存してから閉じてください。": "The save status could not be checked. Save any results you need before closing.",
    "元画像の場所・並び順": "Source image location/order",
    "プロジェクト設定": "Project settings",
    "ひずみの計算方法": "Strain calculation method",
    "解析結果は保存済みです。": "Analysis results are already saved.",
    "未保存の設定: {items}": "Unsaved settings: {items}",
    "保存せずに閉じますか？": "Close without saving?",
    "「{name}」\n{changes}": "“{name}”\n{changes}",
    "保存せずにすべてのタブを閉じますか？": "Close all tabs without saving?",
    "解析モードの選択": "Choose analysis mode",
    "標準解析は基本的な機能、研究モードは高度な機能も使えます。\n"
    "モードは後から設定メニューで変更できます。":
        "Standard Mode provides the basic features; Lab Mode also offers advanced features.\nYou can change the mode later in Settings.",
    "標準解析": "Standard Mode",
    "研究モード": "Lab Mode",
    "保存データを読み込み中…": "Reading saved data…",
    "保存データを展開中…": "Unpacking saved data…",
    "解析結果を復元中…": "Restoring analysis results…",
    "表示用メモリ:": "Display memory cache:",
    "自動は空きメモリの25%（最大4 GiB）。超過分は表示中にディスクへ一時保存します。\n変更は次の解析・プロジェクト読込から適用します。":
        "“Auto” uses 25% of available memory (up to 4 GiB); the excess is stored temporarily on disk while viewing.\nChanges take effect from the next analysis or project load.",
    "表示用メモリの設定を保存できませんでした。保存先の空き容量と権限を確認してください。":
        "Could not save the display memory cache setting. Check free space and write permission.",
    "表示用ディスク:": "Display disk cache:",
    "残さない（0 MiB）": "Do not retain (0 MiB)",
    "再利用のために残す表示値の写しの合計上限です（初期値 20480 MiB＝20 GiB）。古いものから自動で消します。\n"
    "上限の変更はすぐ反映し、開いている結果は消しません。0は次の解析・読込から写しを残しません。":
        "Total limit for display copies kept for reuse (default 20480 MiB = 20 GiB); the oldest are removed automatically.\n"
        "A new limit applies at once and open results are kept; 0 stops keeping copies from the next analysis or load.",
    "表示用ディスクの設定を保存できませんでした。保存先の空き容量と権限を確認してください。":
        "Could not save the display disk cache setting. Check free space and write permission.",
    "ステータス: 古い補正方法の結果は未適用\n「全解析結果に適用」で作り直せます":
        "Status: Results from the old correction method not applied.\nRebuild them with “Apply to all analysis results”.",
    "古い補正方法の結果は未適用\n「時系列推定を計算」で作り直せます":
        "Results from the old correction method not applied.\nRebuild them with “Run time-series estimation”.",
    "並列処理を開始できないため、未開始の入力を1件ずつ解析します。":
        "Parallel processing could not start. Inputs not yet started will be analyzed one at a time.",
    "段階的解析には固定参照が必要です。\n［逐次参照更新］をOFFにしてください。": "Progressive analysis needs a fixed reference.\nTurn off “Incremental correlation”.",
    "段階的解析は［大域動き補償］と併用できません。\n［大域動き補償］か［段階的解析を使用］をOFFにしてください。":
        "Progressive analysis cannot be combined with “Global motion prediction”.\n"
        "Turn off “Global motion prediction” or “Use progressive analysis”.",
    "段階的解析のIC-GNでは、［ひずみ源:］に［IC-GN 勾配］を使えません。\n［ひずみ源:］を［格子微分］にするか、［段階的解析を使用］をOFFにしてください。":
        "Progressive analysis with IC-GN cannot use “Subset shape function” as the “Strain source”.\n"
        "Set “Strain source” to “Displacement field”, or turn off “Use progressive analysis”.",
    "GPU必須のため停止: {reason}": "Analysis stopped because “GPU required” is selected: {reason}",
    "{frame}枚目に模様のない比較領域がありました。\n解析範囲または参照画像を見直してください。": "Frame {frame} contains a subset with no texture.\nReview the ROI or reference image.",
    '解析画像のサイズまたは型が参照画像と一致しません。\n入力画像を確認して、解析し直してください。': "The size or pixel type of the analysis frame differs from the reference image.\nCheck the input images and run the analysis again.",
    '段階的解析は参照更新・大域動き補償と併用できません。': "Progressive analysis cannot be combined with reference updates or global motion prediction.",
    'IC-GNの棄却点の処理設定が無効です。': 'The setting for rejected IC-GN points is invalid.',
    "並列解析に失敗したため、未完了の入力を1件ずつ解析し直します。": "Parallel analysis failed. Restarting unfinished inputs one at a time.",
    "並列解析の保存完了を確認できません。\n保存先の結果を確認してから、解析し直してください。": "Could not verify that parallel analysis finished saving.\nCheck the saved results before running the analysis again.",
    '逐次参照の放物線・ガウスは廃止されました。\n［逐次初期値更新］またはIC-GNを選び、設定を保存し直してください。': "Incremental correlation with parabolic or Gaussian fit has been retired.\nSelect “Incremental initial guess” or IC-GN, then save the settings again.",
    '逐次の放物線・ガウスは廃止（次回は逐次初期値更新、保存済み結果は保持）': 'Incremental parabolic/Gaussian: now initial guess, results kept',
    '適応参照更新は廃止（次回は逐次初期値更新、保存済み結果は保持）': 'Adaptive reference: now incremental initial guess, results kept',
    'この設定の適応参照更新は廃止しました。次の解析は［逐次初期値更新］で行います。\n同じデータでも、結果の数値が旧版と変わります。': "Adaptive reference update has been retired. The next analysis uses “Incremental initial guess”.\nEven with the same data, the results will differ from those of the older version.",
    '各画像を直前の画像と照合し、変位を積み重ねます。ZNCCの毎枚更新はIC-GN専用です。\n誤差が積み重なるので、大きな変形には［逐次初期値更新］を勧めます。': "Matches each image to the previous one; with ZNCC, IC-GN only.\nErrors grow; large deformation: use “Incremental initial guess”.",
    '参照画像は変えずに、前の画像で求めた解から各点の照合を始めます。\nIC-GNは位置と変形（回転・伸び縮み）を、放物線・ガウスは位置だけを引き継ぎます。': "Keeps the reference image and starts each point from its previous result.\nIC-GN reuses position and deformation; parabolic and Gaussian fits, position only.",
    '表示': 'View',
    'ヒストグラムを表示': 'Show histogram',
    '最小': 'Minimum',
    '最大': 'Maximum',
    'サブセット間隔': "Subset size increment",
    '詳細比較の上限枚数': 'Maximum images for detailed comparison',
    'ファイル': 'File',
    '未指定': 'Not specified',
    '計算時から条件が変更されています': "Settings have changed since the calculation",
    '変更した条件（計算時 → 現在）': "Changed settings (when calculated → now)",
    '{name}: 計算時 {before} → 現在 {after}': "{name}: {before} when calculated → {after} now",
    '最適化を開始できません': 'Cannot start optimization',
    '再開記録の保存先の経路が長すぎるため、最適化を開始できません。\nアプリのフォルダを浅い場所へ移してから実行してください。': 'Optimization cannot start because the checkpoint file path is too long.\nMove the application folder closer to the drive root, then try again.',
    "段階的解析": "Progressive analysis",
    "icgn_interp='{icgn_interp}' は廃止されました。'bspline5' または 'bspline3' を指定してください。": "icgn_interp='{icgn_interp}' has been removed. Use 'bspline5' or 'bspline3'.",
    "計算装置: {device}": "Compute device: {device}",
    "{status}（計算装置: {device}）": "{status} (compute device: {device})",
    "計算装置: CPU（理由あり）": "Compute device: CPU (see reason)",
    "{done}。{reason}": "{done}. {reason}",
    'ハンペル、メディアン、移動平均、ローパスの順です。\nローパスは、入力タブの撮影速度を解析のフレーム間隔で割ったサンプリング周波数で計算します。': "The order is Hampel, median, moving average, then low-pass.\nLow-pass sampling frequency is the Input-tab frame rate ÷ frame interval.",
    'ローパスフィルタには正のFPSが必要です。入力タブでFPSを設定してから再計算してください。': 'A positive FPS is required for the low-pass filter. Set FPS on the Input tab, then recalculate.',
    'ローパスフィルタを出力するには正のFPSが必要です。入力タブでFPSを設定してから再度出力してください。': 'A positive FPS is required to export low-pass filtered results. Set FPS on the Input tab, then export again.',
    'ローパスフィルタのCSV出力には正のFPSが必要です。': 'A positive FPS is required to export low-pass filtered results to CSV.',
    'ローパスフィルタを一括CSVへ出力するには、すべての対象に正のFPSが必要です。FPS未設定: {names}': 'Every input needs a positive FPS to export low-pass filtered results to batch CSV. FPS not set: {names}',
    'この設定の［線形トレンド除去］と［ハイパス］は廃止されたため、無視しました。\n変位そのもの（累積変形）を消してしまうため、時系列フィルタから外しました。': 'The “Remove linear trend” and “High-pass” options in these settings were removed from the program, so they were ignored.\nThey erased the displacement itself (the accumulated deformation), so they were taken out of the time-series filter.',
    'トレンド除去・ハイパスは不使用': "detrending and high-pass filtering ignored",
    'この設定のIC-GN 補間「{old}」は廃止されました。「bspline5」に置き換えました。\n同じデータでも、結果の数値が旧版と変わります。': 'The IC-GN interpolation “{old}” in these settings has been removed and was replaced with “bspline5”.\nResults for the same data will differ from earlier versions.',
    'bicubicで解析した結果': "results analyzed with bicubic interpolation",
    '旧版の比較結果です。比較をやり直してください。': 'This comparison was saved by an older version. Run the comparison again.',
    '参照に使う {frames} 枚の画像で、数値でない画素（NaN・無限大）を {count} 画素置き換えました。\n置き換えた値は、表示範囲の下限（NaN・−∞）と上限（+∞）です。': "Non-finite pixels (NaN or infinity) were replaced in the reference images (affected images: {frames}; pixels replaced: {count}).\nNaN and −∞ were set to the lower limit of the display range, and +∞ to the upper limit.",
    '旧版で保存した設定です。16 bit・浮動小数点の画像は元の値のまま解析します。\n同じデータでも、結果の数値が旧版と少し変わります。': 'These settings were saved by an older version. 16-bit and floating-point images are now analyzed with their original values.\nThe numbers can differ slightly from the older version, even for the same data.',
    '旧版のプロジェクト: {labels}': 'Older project: {labels}',
    '8 bit変換で解析した結果': "results analyzed after 8-bit conversion",
    '設定の読み込み': 'Loading settings',
    '画像の型が混ざっているため、最適化は8 bitに変換した画像で比較します。': "The images have mixed pixel types, so the optimization compares images converted to 8-bit.",
    '画像の型が途中で変わるため、最適化を完了できませんでした（{index} 枚目が {current}、先頭は {first}）。\n同じ型の画像だけにしてから、もう一度実行してください。': "The optimization could not finish because the image type changes within the series (frame {index} is {current}; the first is {first}).\nUse images of a single type and run it again.",
    '解析領域に明るい異常画素が {count} 個あります（{frame} 枚目、しきい値 {threshold}）。\n画像処理の［外れ値除去］で除けます。解析はそのまま続けます。': "Bright outlier pixels in the ROI: {count} (image {frame}, threshold {threshold}).\nThe “Outlier removal” step in image preprocessing can remove them. The analysis continues as is.",
    '16 bit・浮動小数点の画像を、8 bitに変換して解析します（理由: {reasons}）。\n元の値で解析するには、理由にある設定や条件をなくしてください。': '16-bit and floating-point images will be converted to 8-bit for this analysis (reason: {reasons}).\nTo analyze the original values, remove the settings or conditions listed as the reason.',
    '8 bit変換': '8-bit conversion',
    '{count} 件の入力は、16 bit・浮動小数点の画像を8 bitに変換して解析します（理由: {reasons}）。\n元の値で解析するには、理由にある設定や条件をなくしてください。': '16-bit and floating-point images will be converted to 8-bit for analysis (affected inputs: {count}; reason: {reasons}).\nTo analyze the original values, remove the settings or conditions listed as the reason.',
    '{frames} 枚の画像で、数値でない画素（NaN・無限大）を合計 {count} 画素置き換えて解析しました。\n置き換えた値は、表示範囲の下限（NaN・−∞）と上限（+∞）です。': "Non-finite pixels (NaN or infinity) were replaced before analysis (affected images: {frames}; total pixels replaced: {count}).\nNaN and −∞ were set to the lower limit of the display range, and +∞ to the upper limit.",
    '{index} 枚目の画像の型（{found}）が先頭の画像（{expected}）と違うため、解析をその手前で止めました。\n{actual} 枚分の結果を確定しました。型の違う画像を除いてから、解析し直してください。': 'Image {index} has pixel type {found}, which differs from the first image ({expected}), so the analysis stopped before it.\nThe results up to that point were kept (images: {actual}). Remove the images of a different type and run the analysis again.',
    '元の値': 'original values',
    '元の値のままの解析に使えない画素の型です: {dtype}（使える型: uint8, uint16, float32, float64）': 'Unsupported pixel type for analysis on original values: {dtype} (supported: uint8, uint16, float32, float64)',
    '元の値のままの解析は、次の設定にまだ対応していません: {settings}': 'Analysis on original values does not yet support these settings: {settings}',
    '先頭の画像に、数値でない画素（NaN・無限大）が {count} 画素あります。\n表示範囲の下限・上限の値に置き換えて解析します。': "Non-finite pixels (NaN or infinity) in the first image: {count}.\nThey will be replaced with the lower or upper limit of the display range before analysis.",
    '参照画像に使う範囲に、型の違う画像があります（{index} 枚目が {found}、先頭は {expected}）。\n同じ型の画像だけにしてから、もう一度実行してください。': 'The range used for the reference contains an image of a different pixel type (image {index} is {found}; the first is {expected}).\nUse images of one pixel type and run again.',
    '参照画像の型が解析画像と異なる': "the reference images have a different pixel type from the analysis frames",
    '参照画像は 8bit ですが、解析画像の画素の型は {dtype} です。同じ型の画像を渡してください。': "The reference image is 8-bit, but the analysis frame has pixel type {dtype}. Pass images of the same type.",
    '画像の型が混ざっている': 'the images have mixed pixel types',
    '解析入力': 'Analysis input',
    '解析完了（計算装置: {device}、解析入力: {input}）': 'Analysis complete (compute device: {device}, analysis input: {input})',
    '解析時のCLAHE': 'CLAHE during analysis',

    "真値が既知の生成画像で解析設定を比較しました。推奨は参考情報で、設定は自動変更しません。\n試した画像と変形での比較です。別の画像や変形でも同じ順になるとは限りません。": "Analysis settings were compared using generated images with known ground truth. Recommendations are advisory; settings are not changed automatically.\nThis comparison covers the tested images and deformations. Rankings may differ for other images or deformations.",
    "目次": "Contents",
    "試料なしで撮影した背景画像（I0）を指定し、入力を画素ごとに割ります。\n背景値が0などで比を求められない画素は、測定値ではない0になります。": "Select a flat-field image (I0) recorded without the specimen; the input is divided by it pixel by pixel.\nPixels whose ratio cannot be computed, such as where the background is 0, become 0, not a measured ratio.",
    "画像左上を原点とする画素座標です。": "Pixel coordinate measured from the top-left corner of the image.",
    "幅・高さは画素数です。0を指定した方向は、指定した左端・上端から画像端まで使います。": "Width and height are in pixels. A value of 0 extends from the specified left or top coordinate to the image edge.",
    "先頭画像は0番です。測定する画像の番号を指定します。": "The first frame is numbered 0. Select the frame used to measure the intensity range.",
    "幅・高さは画素数です。両方とも1以上で、画像内に収まる範囲を指定してください。": "Width and height are in pixels. Both must be at least 1, and the region must fit inside the image.",
    "表示輝度範囲: {minimum:.3g} ～ {maximum:.3g}": "Display range: {minimum:.3g} to {maximum:.3g}",
    **TEMPORAL_RESEARCH_EN,
    '平均する画像数は1以上にしてください（現在: {n_frames}）。': 'Use at least one image for averaging (current value: {n_frames}).',
    '平均の開始位置は0以上にしてください（現在: {start_offset}）。': 'Set the averaging start index to 0 or greater (current value: {start_offset}).',
    '参照範囲の開始位置は0以上にしてください（現在: {ref_start}）。': 'Set the reference range start index to 0 or greater (current value: {ref_start}).',
    '参照範囲の画像間隔は1以上にしてください（現在: {ref_step}）。': "Set the frame step of the reference range to 1 or greater (current value: {ref_step}).",
    '参照範囲の終了位置（{ref_end}）は開始位置（{ref_start}）より後にしてください。': 'Set the reference range end index ({ref_end}) after the start index ({ref_start}).',
    '平均する範囲（開始位置 {start_offset}、{n_frames} 枚）が入力画像数（{total} 枚）を超えています。\n開始位置または枚数を減らしてください。': 'The averaging range (start index {start_offset}, frame count {n_frames}) exceeds the input frame count ({total}).\nReduce the start index or frame count.',
    '画像 {idx} の配列形状 {shape} が、先に読み込んだ画像 {shape2} と異なります。\n画像の大きさと色チャンネル数をそろえてください。': 'Frame {idx} has array shape {shape}, which differs from the preceding frames ({shape2}).\nUse images with matching dimensions and channel counts.',
    '指定した参照範囲に画像がありません（開始 {ref_start}、終了 {ref_end}、間隔 {ref_step}）。\n参照元と範囲を確認してください: {source}': 'No frames are available in the reference range (start {ref_start}, end {ref_end}, step {ref_step}).\nCheck the source and range: {source}',
    "ひずみ参照幅: 約 {vsg:.0f}px": "VSG size: ~{vsg:.0f} px",
    "仮想ひずみゲージ幅（VSG）の目安: サブセット幅＋微分の参照幅＋Gaussian平滑の広がり。\n窓1の中心差分も左右の隣接点を使います。実効空間分解能の保証ではありません。": "Nominal virtual strain gauge (VSG) size: subset size + differentiation span + Gaussian smoothing span.\nWith a strain window of 1, central differences also use both neighbors. This does not establish the effective spatial resolution.",
    '\nGaussian平滑の幅は、約±4σの打切り範囲から求めます。\n欠測のない格子を想定した目安で、境界・欠測補間・前処理の影響は含みません。': '\nThe Gaussian smoothing width uses the truncated support of approximately ±4σ.\nThis estimate assumes a grid without missing values and excludes boundary, gap-filling, and preprocessing effects.',
    "ひずみ参照幅: 局所式の対象外": "VSG size: not local",
    "この局所VSG式はZNCCの格子微分用です。\nmuDICの全体適合には適用しません。": "This local VSG formula applies to strain from the displacement field after ZNCC.\nIt does not describe muDIC global fitting.",
    "ひずみ参照幅: 条件依存": "VSG size: conditional",
    "IC-GNの直接勾配を使う場合の局所VSGはサブセット幅 {subset}pxです。\n格子微分へ代替した場合は約 {vsg:.0f}px（正則化を除く）です。": "With the subset shape function (IC-GN), the nominal VSG size is the subset size, {subset} px.\nWith fallback to the displacement field it is about {vsg:.0f} px, excluding regularization.",
    "\n直接勾配では変位平滑・ひずみ窓・正則化は適用されません。\n境界・前処理などの影響を含む実効空間分解能は保証しません。": "\nDirect gradients bypass displacement smoothing, the strain window and regularization.\nThe effective spatial resolution, including boundary and preprocessing effects, is not established.",
    "ひずみ参照幅: 全ROIに影響": "VSG size: whole ROI",
    "\n正則化はROI全体に影響し得ます。局所VSG {vsg:.0f}pxには含めません。": "\nRegularization can affect the whole ROI and is excluded from the local VSG of {vsg:.0f} px.",
    "PNG/JPEGは各2 MiB以下。送信用に変換後も各2 MiB以下、合計5 MiB以下です。\n各画像は縦横16384画素以下、画素数2400万以下です。\n選択した画像だけを送信し、元画像の付加情報は取り除きます。": "PNG/JPEG files must be at most 2 MiB each. Converted images must also be at most 2 MiB each and 5 MiB in total.\nEach image must be at most 16384 px per side and 24 million pixels in total.\nOnly selected images are sent; metadata from the original files is removed.",
    "画像の縦横または画素数が上限を超えています。\n画像を縮小してから選び直してください。": "An image exceeds the dimension or pixel-count limit.\nResize it to a smaller image before selecting it again.",
    "画像追加": "Add images",
    "添付解除": "Remove",
    "選択した添付だけを外します。元画像は削除しません。": "Remove only the selected attachment. The original image is not deleted.",
    "送信するのは入力内容、表示中のアプリの版、選択した画像だけです。\n送信した内容は、開発者が管理するGoogleの保存先に非公開で保管され、自動削除されません。\n開発者が設定した宛先へ、報告内容と画像のメール送信も試みます。\nGoogleアカウント情報、ログ、解析データは自動取得しません。\n画像の付加情報は除去しますが、画像内の写り込みは残ります。\n個人情報や未公開データが写っていないか確認してください。": "Only your entries, the displayed app version, and selected images are sent.\nWhat you send is stored privately in developer-managed Google storage and is not deleted automatically.\nThe service also attempts to email the report content and images to an address set by the developer.\nGoogle Account information, logs, and analysis data are not collected automatically.\nImage metadata is removed, but anything visible in the image remains.\nCheck for personal or unpublished information before sending.",
    "送信先: 開発者（Google保管）": "To the developer; stored by Google",
    "返信先メールの形式を確認してください。\n返信が不要なら空欄で送信できます。": "Check the reply email address format.\nLeave it empty if no reply is needed.",
    "受け付けました。開発者への通知メールは未確認です。\n再送せず、受付番号を控えてください。": "Accepted, but the notification email to the developer could not be confirmed.\nKeep the receipt number; do not resend.",
    "ログイン不要・連絡先は任意": "No login required; contact details optional",
    "送信する版: {version}": "App version sent: {version}",
    "不具合": "Bug report",
    "機能の要望": "Feature request",
    "質問": "Question",
    "内容（必須）": "Description (required)",
    "現象や希望することを入力してください。": "Describe the problem or request.",
    "内容は8000文字以内で入力してください。": "Enter a description of up to 8000 characters.",
    "再現手順（任意）": "Reproduction steps (optional)",
    "再現手順は4000文字以内で入力してください。": "Enter reproduction steps of up to 4000 characters.",
    "返信を希望する場合だけメールアドレスを入力してください。": "Enter an email address only if you would like a reply.",
    "名前（任意）": "Name (optional)",
    "画像（任意・3枚まで）": "Images (optional, up to 3)",
    "受付番号。選択してコピーできます。": "Receipt number. You can select and copy it.",
    "送信": "Send",
    "送信中止": "Cancel send",
    "新しい報告": "New report",
    "添付する画像を選択": "Select images to attach",
    "画像 (*.png *.jpg *.jpeg)": "Images (*.png *.jpg *.jpeg)",
    "画像は3枚までです。\n枚数を減らして選び直してください。": "You can attach up to 3 images.\nSelect fewer images and try again.",
    "内容は必須で、8000文字までです。\n内容を確認してから送信してください。": "A description is required, up to 8000 characters.\nCheck the description before sending.",
    "再現手順は4000文字までです。\n短くしてから送信してください。": "Reproduction steps can contain up to 4000 characters.\nShorten them before sending.",
    "この内容は受付済みです。\n新しく送る場合は［新しい報告］を選んでください。": "This report has already been accepted.\nPress “New report” to submit a separate report.",
    "送信中です。\n受付の確認が終わるまでお待ちください。": "Sending your report.\nPlease wait for confirmation of receipt.",
    "送信を開始できませんでした。\n入力は残しています。時間を置いて再送してください。": "Sending could not be started.\nYour entries are kept; try again later.",
    "受け付けました。\n受付番号を控えてください。": "Your report was accepted.\nKeep the receipt number.",
    "添付画像を読み込めないか、形式が対応していません。\n開けるPNG/JPEG画像を選び直してください。": "An image is unreadable or unsupported.\nSelect a readable PNG/JPEG image.",
    "添付画像の容量が上限を超えています。\n画像を減らすか、小さい画像へ変更してください。": "The attached images exceed the file-size limit.\nUse fewer or smaller images.",
    "報告内容またはアプリの版が受付条件に合いません。\n入力を確認し、最新のアプリで再試行してください。": "The report or app version was not accepted.\nCheck your entries and try again with the latest app version.",
    "送信情報が競合したため受け付けられません。\n内容を控え、［新しい報告］から送信し直してください。": "The report was not accepted because of conflicting submission details.\nKeep a copy of your text and resend it using “New report”.",
    "報告窓口が混み合っているか、受付上限に達しています。\n入力は残しています。時間を置いて再送してください。": "The feedback service is busy or has reached its limit.\nYour entries are kept; try again later.",
    "接続の安全性を確認できませんでした。\n通信環境を確認してから再送してください。": "A secure connection could not be verified.\nCheck your connection before retrying.",
    "送信を中止しました。受付済みの可能性があります。\n同じ内容で再送すると受付状況を確認できます。": "Sending canceled; the report may already have been received.\nResend the same content to check whether it was received.",
    "通信先からの受付を確認できませんでした。\n入力は残しています。同じ内容で再送できます。": "Receipt could not be confirmed.\nYour entries are kept; you can resend the same content.",
    "入力内容と添付を消して、新しい報告を作りますか？": "Clear your entries and attachments to start a new report?",
    "不具合報告・要望…": "Report a bug or request a feature…",
    "不具合報告・要望": "Bug reports and requests",
    "（データなし）": "(no data)",
    "保存先を確認": "Check destination",
    "保存先の拡張子は {suffix} にしてください。\n"
    "別形式のファイルを誤って上書きしないため、"
    "この出力では他の拡張子を使用できません。":
        "Use {suffix} as the destination extension.\n"
        "This export does not allow other extensions, to prevent accidental "
        "replacement of a file in another format.",
    "選択した保存先は、別の出力、入力データ、または現在のプロジェクトと重なります。\n"
    "元データを保護するため、別のフォルダを選択してください。\n\n"
    "保存先: {output}\n保護対象: {protected}":
        "The selected destination overlaps another output, the input data, "
        "or the current project.\n"
        "Choose another folder to protect the original data.\n\n"
        "Destination: {output}\nProtected path: {protected}",
    "出力を中止しました。不完全な動画は破棄し、既存の保存先は変更していません。":
        "Export was canceled. The incomplete video was discarded, and any existing file at the destination was left unchanged.",
    "一括解析へ現在の補正・時間処理設定を引き継げません。\n"
    "シングル解析タブの設定を確認して、もう一度実行してください。":
        "The current correction and time-series settings could not be passed to batch analysis.\nCheck the settings on the “Single analysis” tab, then try again.",
    "研究機能の有効状態を確認できないため、一括解析を開始しませんでした。\n"
    "画面の解析モードを確認して、もう一度実行してください。":
        "Batch analysis was not started because it could not be determined whether Lab Mode features are enabled.\nCheck the analysis mode shown in the window, then try again.",
    "画像処理設定を復元できなかったため、画像処理は無効にしました。\n"
    "互換性のあるプリセットを読み込み直してから再実行してください。":
        "Image processing was disabled because its settings could not be "
        "restored.\n"
        "Reload a compatible preset before running the analysis again.",
    "画像処理設定": "Image-processing settings",
    "選択した時系列を画像にできませんでした。\n"
    "別の成分またはサブセットを選んで、もう一度出力してください。":
        "The selected time series could not be exported as an image.\n"
        "Choose another component or subset, then try exporting again.",
    # Common user-facing error messages.
    "指定したファイルまたはフォルダが見つかりません。\n場所と名前を確認し、外付けドライブの場合は接続も確認してください。": "The specified file or folder could not be found.\nCheck its location and name; if it is on an external drive, also check the connection.",
    "指定したファイルまたはフォルダにアクセスできません。\n他のアプリが使用していないか、対象の場所とアクセス権を確認してください。": "The specified file or folder cannot be accessed.\nCheck whether another application is using it, and check the location and access permissions.",
    "ファイルを指定する場所にフォルダが選ばれています。\n"
    "目的のファイルを選び直してください。":
        "A folder was selected where a file is required.\n"
        "Select the intended file.",
    "指定したフォルダを開けません。\n"
    "フォルダの場所と名前を確認して選び直してください。":
        "The selected folder could not be opened.\n"
        "Check its location and name, then select it again.",
    "処理に必要なメモリを確保できませんでした。\n"
    "入力範囲を小さくするか、他のアプリを終了して再実行してください。":
        "There is not enough memory to complete the operation.\n"
        "Reduce the input range or close other applications, then try again.",
    "起動に必要なメモリを確保できませんでした。\n"
    "他のアプリを終了してから、SHINARI-2Dを起動し直してください。":
        "There is not enough memory to start SHINARI-2D.\n"
        "Close other applications, then start SHINARI-2D again.",
    "保存先の空き容量が不足しているか、使用できる容量の上限に達しています。\n不要なファイルを整理するか、容量に余裕のある保存先を選んでください。": "The destination is out of space or its storage quota has been reached.\nRemove unneeded files or choose a destination with available capacity.",
    "保存先が読み取り専用です。\n"
    "書き込み可能な場所を選び直してください。":
        "The destination is read-only.\n"
        "Choose a writable location.",
    "ファイルまたは機器への操作を完了できませんでした。\n対象が使用中でないか、ファイルの場所や機器の接続を確認してください。": "The file or device operation could not be completed.\nCheck whether it is in use, and check the file location or device connection.",
    "ファイルの形式が違うか、内容が破損しています。\n"
    "対応する形式のファイルを選ぶか、元データから作り直してください。":
        "The file has the wrong format or is damaged.\n"
        "Select a supported file or recreate it from the source data.",
    "ファイルの形式または内容を解釈できませんでした。\n"
    "対応するファイルを選び、破損していないか確認してください。":
        "The file format or contents could not be interpreted.\n"
        "Select a supported file and check that it is not damaged.",
    "解析を完了できませんでした。\n対象データと解析設定を確認してから再実行してください。": "Analysis could not be completed.\nCheck the input data and analysis settings, then try again.",
    "現在の入力または設定では処理を続けられません。\n"
    "入力内容と設定値を確認してから再実行してください。":
        "The operation cannot continue with the current input or settings.\n"
        "Check the input and settings, then try again.",
    "入力データを読み取れませんでした。\n"
    "対応形式、保存場所、ファイル破損の有無を確認してください。":
        "The input data could not be read.\n"
        "Check the supported formats, file location, and whether it is damaged.",
    "設定ファイルを読み取れませんでした。\n対応する設定ファイルか、保存が完了しているかを確認してください。": "The settings file could not be read.\nCheck that the file format is supported and that saving has completed.",
    "ファイルを保存できませんでした。\n"
    "保存先の空き容量と書き込み権限を確認してください。":
        "The file could not be saved.\n"
        "Check the destination's free space and write permission.",
    "表示用データを作成できませんでした。\n"
    "入力データと画像処理設定を確認してから再実行してください。":
        "The preview data could not be created.\n"
        "Check the input data and image-processing settings, then try again.",
    "保存先フォルダを開けませんでした。\n"
    "フォルダの場所と、エクスプローラーを使用できる状態か確認してください。":
        "The destination folder could not be opened.\n"
        "Check its location and make sure File Explorer is available.",
    "{saved} 件の PNG を出力し、{failed} 件は出力できませんでした。\n"
    "対象データと保存先の空き容量・書き込み権限を確認して再実行してください。":
        "PNG files exported: {saved}; not exported: {failed}.\nCheck the selected data, the free space at the destination, and write permission, then try again.",
    "補正後データを作成できなかったため、未補正表示へ戻しました。\n"
    "補正設定を確認し、解決しない場合はログを添えて報告してください。":
        "The corrected data could not be created, so the display returned to uncorrected data.\n"
        "Check the correction settings; if the problem persists, report it with the log.",
    "固定パターンを測定できませんでした。\n"
    "入力画像と固定パターン除去の設定を確認してください。":
        "The fixed pattern could not be measured.\n"
        "Check the input images and fixed-pattern removal settings.",
    "コントラスト調整範囲を測定できませんでした。\n"
    "入力画像とコントラスト調整の設定を確認してください。":
        "The contrast-adjustment range could not be measured.\n"
        "Check the input images and contrast-adjustment settings.",
    "現在の画像処理設定または入力を引き継げませんでした。\n"
    "画像処理画面で設定と入力を読み込み直してください。":
        "The current image-processing settings or input could not be transferred.\n"
        "Reload the settings and input in the image-processing window.",
    "画像処理画面と現在の設定を同期できませんでした。\n"
    "画像処理画面を閉じる前に、プリセットとして保存してください。":
        "The image-processing window could not be synchronized with the current settings.\n"
        "Save the settings as a preset before closing the image-processing window.",
    "画像処理画面の編集内容を反映できませんでした。\n"
    "保存したプリセットを読み込み直してください。":
        "Edits from the image-processing window could not be applied.\n"
        "Reload the preset you saved in that window.",
    "動画の書き出しには、有効な［表示輝度範囲の測定］が必要です。\n"
    "処理パイプラインに追加するか有効にして、もう一度実行してください。":
        "Video export requires an enabled “Display range” step.\nAdd or enable one in the processing pipeline, then run the export again.",
    "確認用AVIの書き出しには、有効な［表示輝度範囲の測定］が必要です。\n"
    "この処理を追加・有効化するか、［8-bit AVI（確認用）］のチェックを外してください。":
        "The review AVI requires an enabled “Display range” step.\nAdd or enable this step, or clear “8-bit AVI (for review)”.",
    "有効な画像処理がありません。\n"
    "画像処理画面で処理を追加・有効化するか、保存済みの設定を読み込んでください。":
        "No image-processing steps are enabled.\nAdd or enable a step in the image-processing window, or load saved settings.",
    "保存先のパスが長すぎるため、書き出せませんでした。\n"
    "書き出し中は一時フォルダの分だけ長くなります。短いパスのフォルダを選んでください。":
        "The output path is too long, so the output was not written.\n"
        "A temporary folder makes it longer during export; choose a folder with a shorter path.",
    "［表示輝度範囲の測定］の範囲が、この系列の画像からはみ出しています。\n"
    "左端・上端・幅・高さをすべて0（画像全体）にするか、同じ大きさの画像の系列だけで実行してください。":
        "The “Display range” area extends beyond the images of this series.\nSet Left X, Top Y, Width, and Height all to 0 (whole image), or run only series with images of the same size.",
    "［固定パターン除去］の範囲が、この系列の画像からはみ出しています。\n範囲は画素の位置で決まるため、同じ大きさの画像の系列だけで実行してください。": "The “Fixed-pattern removal” area extends beyond the images of this series.\nThe area is set in pixel positions, so run only series with images of the same size.",
    "［表示輝度範囲の測定］の［基準画像番号］が、この系列の画像の枚数以上です。\n"
    "基準画像番号を0にするか、すべての系列にある番号にしてください。":
        "The “Image index” in “Display range” is equal to or larger than the number of images in this series.\nSet it to 0 or to a number that every series has.",
    "［表示輝度範囲の測定］の［基準画像番号］が、入力の画像の枚数以上です。\n"
    "基準画像番号を0にするか、画像の枚数より小さい番号にしてください。":
        "The “Image index” in “Display range” is equal to or larger than the number of images in the input.\nSet it to 0 or to a number smaller than the number of images.",
    # Input compatibility checks shared by image-processing entry points.
    "［表示輝度範囲の測定］の範囲が、入力の画像からはみ出しています。\n"
    "左端・上端・幅・高さをすべて0（画像全体）にするか、画像処理画面で範囲を選び直してください。":
        "The “Display range” area extends beyond the input images.\nSet Left X, Top Y, Width, and Height all to 0 (whole image), or select the area again in the image-processing window.",
    "［固定パターン除去］の範囲が、入力の画像からはみ出しています。\n画像処理画面の［補正範囲を選択］で範囲を選び直すか、この工程を無効にしてください。": "The “Fixed-pattern removal” area extends beyond the input images.\nSelect the area again with “Select correction region” in the image-processing window, or disable this step.",
    "［I0 補正］の背景画像の大きさが、入力の画像と違います。\n"
    "入力と同じ大きさの背景画像を［背景画像］で選び直してください。":
        "The flat-field image for “Flat-field correction (I/I0)” differs in size from the input images.\nSelect a flat-field image of the same size as the input in “Flat-field image (I0)”.",
    # Failures of the integrated image processing with their own guidance.
    "画像処理の途中で入力が変わったため、出力を破棄しました。\n"
    "入力を開き直してから、もう一度実行してください。":
        "The input changed during image preprocessing, so the output was discarded.\nReopen the input, then run again.",
    "画像処理の出力先「{name}」は、SHINARI-2Dが作成したフォルダではないため上書きできません。\n"
    "そのフォルダを移動するか名前を変えてから、もう一度実行してください。":
        "The image-processing output folder \"{name}\" was not created by SHINARI-2D, so it cannot be overwritten.\nMove or rename that folder, then run again.",
    "同じ画像処理の出力を別の処理が使用中のため、作り直せません。\n"
    "その処理が終わってから、もう一度実行してください。":
        "Another process is using the same image-processing output, so it cannot be rebuilt.\n"
        "Wait for that process to finish, then run again.",
    "［I0 補正］の背景画像が見つかりません。\n"
    "［背景画像］でファイルを選び直してから実行してください。":
        "The flat-field image for “Flat-field correction (I/I0)” was not found.\nSelect the file again in “Flat-field image (I0)” before running.",
    # The 16-bit integer output of the I0 correction step cannot be used.
    "［16 bit整数で保存］は、［{step}］と一緒には使えません。\n"
    "［{step}］を無効にするか、［I0 補正］の［16 bit整数で保存］をOFFにしてください。":
        "“Save as 16-bit integers” cannot be used together with “{step}”.\nDisable “{step}”, or turn off “Save as 16-bit integers” in “Flat-field correction (I/I0)”.",
    "［16 bit整数で保存］は、有効な［I0 補正］が 1 つのときだけ使えます。\n"
    "［I0 補正］を 1 つにするか、［16 bit整数で保存］をOFFにしてください。":
        "“Save as 16-bit integers” can be used only when exactly one “Flat-field correction (I/I0)” step is enabled.\nKeep only one “Flat-field correction (I/I0)” step, or turn off “Save as 16-bit integers”.",
    "［16 bit整数で保存］は、入力がグレースケールの整数の画像のときだけ使えます。\n"
    "［I0 補正］の［16 bit整数で保存］をOFFにしてください。":
        "“Save as 16-bit integers” can be used only with grayscale integer input images.\nTurn off “Save as 16-bit integers” in “Flat-field correction (I/I0)”.",
    "背景画像の最大値（{max}）が大きく、16 bit整数では比を保存できません。\n"
    "［I0 補正］の［16 bit整数で保存］をOFFにしてください。":
        "The maximum of the flat-field image ({max}) is too large to store the ratio as 16-bit integers.\nTurn off “Save as 16-bit integers” in “Flat-field correction (I/I0)”.",
    "［16 bit整数で保存］は、背景画像に正の値が無いと使えません。\n"
    "［I0 補正］の背景画像を確認してください。":
        "“Save as 16-bit integers” cannot be used because the flat-field image has no positive value.\nCheck the flat-field image of “Flat-field correction (I/I0)”.",
    "出力は既にあります。作り直すには［既存出力を上書き］にチェックを入れて、もう一度実行してください。":
        "Outputs already exist. To recreate them, select “Overwrite existing output” and run again.",
    "途中までの出力は破棄しました。": "Partial output was discarded.",
    "位置・空間処理の比較結果を確認できませんでした。\n"
    "安全のため保存や表示には使いません。もう一度比較してください。":
        "The subpixel and spatial processing comparison result could not be verified.\nFor safety, it will not be saved or displayed. Run the comparison again.",
    "動画出力エラー": "Video export error",
    # 段階的サブセット縮小（研究モード）
    "段階的解析（研究モード）": "Progressive analysis (Lab Mode)",
    "段階的解析を使用": "Use progressive analysis",
    "局所探索半径:": "Local search radii:",
    "OFF: 各画像を現在のサブセットサイズで直接解析します。":
        "Off: analyze each image directly with the current subset size.",
    "段階的に照合するときのサブセット: {sequence} px": "Subset sizes for a progressive search: {sequence} px",
    "現在の解析条件では使用できません: {reason}":
        "Unavailable with the current analysis settings: {reason}",
    "解析方法はZNCCが必要": "ZNCC analysis is required",
    "固定参照が必要": "A fixed reference is required",
    "大域動き補償とは併用不可":
        "Cannot be combined with global motion prediction",
    "サブピクセル法は放物線、Gaussian、IC-GNのいずれかが必要":
        "The subpixel method must be Parabolic fit, Gaussian fit, or IC-GN",
    "段階的解析のIC-GNではひずみ源に格子微分が必要":
        "Progressive IC-GN requires the “Displacement field” strain source",
    "最大の局所探索半径を、［探索範囲:］以下にしてください。":
        "Make the largest local search radius no larger than the “Search range”.",
    "段階的解析の［局所探索半径:］の最大値が、［探索範囲:］を超えています。\n最大の半径を［探索範囲:］以下にするか、［探索範囲:］を大きくしてください。":
        "The largest value in “Local search radii” for progressive analysis exceeds the “Search range”.\n"
        "Make it no larger than the “Search range”, or increase the “Search range”.",

    # 相関重み付き時系列推定
    "設定が変わりました。再計算が必要です。":
        "Settings changed. Recalculation is required.",
    "解析結果がありません。先にDIC解析を実行してください。":
        "No analysis results are available. Run a DIC analysis first.",
    "撮影速度が必要": "Frame rate required",
    "遮断周波数は、間引き後の撮影速度の半分より小さくしてください。":
        "Set the cutoff frequency below half of the frame rate after frame stepping.",
    '前後の解析結果から変位を推定しています': 'Estimating displacement from neighboring analysis results',
    "時間方向の推定": "Time-series estimation",
    "ひずみと追跡位置の再構築": "Rebuilding strain and tracked positions",
    "計算中に設定が変わりました。再計算が必要です。":
        "Settings changed during calculation. Recalculation is required.",
    "中止処理中…": "Canceling…",
    "未計算（解析結果が更新されました）":
        "Not calculated (analysis results were updated)",
    "{name}  ({count} フレーム{suffix})":
        "{name}  (frames: {count}{suffix})",
    "未計算": "Not calculated",
    "計算中…": "Calculating…",
    "選択したひずみを計算中です。変位・相関は表示できます。":
        "Calculating the selected strain. Displacement and correlation remain available.",
    "注意": "Warning",
    "失敗": "Failed",
    "中止": "Canceled",
    "状態: {text}": "Status: {text}",
    "状態: {text}（{done}/{total}）": "Status: {text} ({done}/{total})",
    "状態: {text}（処理数: {count}）":
        "Status: {text} (processed: {count})",
    "既定64枚": "Default: 64 frames",
    "全画像を軽量確認し、変化の大きい場面を抽出します。\n"
    "抽出後、この上限までの画像で各サブセットを詳しく比較します。\n"
    "2〜64枚（既定64枚）。0でも既定の64枚を使います。\n"
    "探索幅は最大96枚、変形の粗い確認は代表する最大512組で確認します。": (
        "Quickly checks every image and extracts scenes with large changes.\nEach subset is then compared in detail on at most this many images.\nChoose 2–64 images (default: 64); 0 also uses 64.\nSearch range uses at most 96 images; the coarse deformation check uses at most 512 representative pairs."
    ),
    # Preprocessing controls
    "半径 px:": "Radius [px]:",
    "対数変換": "Log transform",
    "サンプル枚数:": "Samples:",
    # Preprocessing option names and explanations
    "表示輝度範囲の測定": "Display range",
    "ROIを更新しました: x={x}, y={y}, 幅={w}, 高さ={h}":
        "ROI updated: x={x}, y={y}, width={w}, height={h}",
    "明るい点": "Bright spots",
    "暗い点": "Dark spots",
    "明暗両方": "Both types",
    "近傍の中央値と比べて、しきい値を超えた明るい点、暗い点、\n"
    "またはその両方を中央値へ置き換えます。": (
        "Replace bright spots, dark spots, or both with the local median\nwhen their intensity difference exceeds the threshold."
    ),
    "測定値: 未測定": "Measured range: not measured",
    "I0補正後は1.0、補正前は試料なし画像の代表輝度を指定します。\n単一の値では、位置によって異なる照明むらを補正できません。": "Use 1.0 after flat-field correction, or the representative intensity of a specimen-free image for uncorrected input.\nA single value cannot correct spatial illumination variations.",
    "基準輝度:": "Reference intensity:",
    "入力を基準輝度で割った比が、この値未満ならこの値まで切り上げます。": "Clamp the input-to-reference intensity ratio to this minimum before taking the logarithm.",
    "入力比の下限:": "Minimum ratio:",
    "減衰と同方向": "Attenuation",
    "透過と同方向": "Transmission",
    "［減衰と同方向］は −ln(入力/基準輝度)、［透過と同方向］は ln(入力/基準輝度) です。\n入力と基準輝度の比によって、計算値は正にも負にもなります。": "“Attenuation” uses −ln(input/reference); “Transmission” uses ln(input/reference).\nThe result may be positive or negative depending on the intensity ratio.",
    "値の向き:": "Direction:",
    "前後平均で偶数枚を指定すると、未来側を1枚多く使います。\n先頭と末尾では、利用できる画像だけを平均します。": "An even centered window uses one more future image than past images.\nAt the beginning and end, only available images are averaged.",
    "平均枚数:": "Images:",
    "前後平均": "Centered",
    "直前平均": "Trailing",
    "前後平均は表示時刻を中心にし、先頭と末尾だけ使用枚数を減らします。\n"
    "直前平均は現在と過去の画像だけを使います。": (
        "“Centered” uses images around the displayed time, with fewer images only at the beginning and end.\n“Trailing” uses only the current and earlier images."
    ),
    "平均方向:": "Direction:",
    "処理後プレビュー上をドラッグして、補正する固定パターンを含む範囲を指定します。": "Drag in the processed preview to select the region containing the fixed pattern to correct.",
    "自動検出": "Auto-detect",
    "差し引き": "Subtract",
    "範囲全体を補完": "Fill area",
    "自動検出は時間中央値から候補画素を求めて補完し、差し引きは推定した固定成分を引きます。\n範囲全体の補完は、指定範囲を周囲の画素値から埋めます。いずれの方式も実際の模様を変える場合があります。": "“Auto-detect” estimates a pixel mask from the temporal median and fills it; “Subtract” removes the estimated fixed component.\n“Fill area” fills the selected area from surrounding pixels. Every method can change real image features.",
    "{step}を有効にする": "Enable {step}",
    "近傍": "Neighborhood",
    "同じ行": "Same row",
    "差し引く固定成分の基準を、近傍・同じ行・画像全体の中央値から求めます。\n［同じ行］と［画像全体］では、範囲外の画素があればその中央値を使います。": "Estimate the baseline for subtraction from the median of the neighborhood, the same row, or the whole image.\n“Same row” and “Full image” use pixels outside the selected region when available.",
    "基準の求め方:": "Baseline:",
    "基準の中央値を求める近傍窓の幅（画素数）です。偶数は次の奇数として計算します。\n自動検出と、基準を［近傍］にした差し引きに使います。［自動］は指定範囲の長辺の2倍+1です。": "Width of the neighborhood used to estimate the median baseline, in pixels. Even values are rounded up to the next odd number.\nUsed by “Auto-detect” and by “Subtract” with “Neighborhood”. “Auto” uses twice the longer side of the selected region plus 1.",
    "近傍窓 [px]:": "Window [px]:",
    "自動検出・差し引きで、周囲のばらつきに対する検出しきい値の倍率を指定します。\n0では検出で絞り込まず、指定範囲全体を処理します。": "For “Auto-detect” and “Subtract”, set the detection threshold as a multiple of the estimated surrounding variation.\nAt 0, no detection is applied and the entire selected region is processed.",
    "検出しきい値:": "Threshold:",
    "検出した範囲を縦横に広げる画素数です。0では広げません。\n拡張は指定範囲内に限ります。": "Number of pixels by which to expand detected areas horizontally and vertically. 0 means no expansion.\nExpansion is restricted to the selected region.",
    "範囲拡張 [px]:": "Expansion [px]:",
    "自動検出または範囲全体の補完で、参照する周囲の画素の距離を指定します。\n半径は画素単位です。": "Set the neighborhood radius used to fill pixels in “Auto-detect” or “Fill area”.\nThe radius is in pixels.",
    "補完半径 [px]:": "Fill radius [px]:",
    "ガウス関数の標準偏差（σ）を画素単位で指定します。\n値を大きくすると細かい模様もぼけるため、処理後の画像で確認してください。": "Set the Gaussian standard deviation (σ) in pixels.\nLarger values also blur fine image features; inspect the processed image.",
    "ぼかし幅 [px]:": "Sigma σ [px]:",
    "強調の上限:": "Clip limit:",
    "画像を縦横それぞれに分割する数です。初期設定の8では8×8領域に分けます。\n値を大きくすると1領域が小さくなり、より細かい範囲でコントラストを調整します。": "Number of divisions in each image direction; the default 8 gives an 8×8 grid.\nLarger values make each region smaller, so contrast is adjusted over smaller areas.",
    # Compact help text
    "現在の .dicproj に解析結果と計算済みの有限ひずみを上書き保存します。\n"
    "まだ保存先がない場合は「名前を付けて保存」と同じ動作になります。": (
        "Overwrite the current .dicproj with the analysis results and computed finite-strain values.\nIf no destination has been selected, this works like “Save as”."
    ),
    "有効な処理を解析前に適用します。元画像は変更しません。\n同じ入力と設定の処理済み画像があれば、解析に再利用します。": "Apply enabled processing steps before analysis without changing the original images.\nReuse processed images for analysis when the input and settings match.",
    "処理内容": "Processing steps",
    "プレビュー、ヒストグラム、範囲選択を備えた画像処理画面を開きます。\n処理内容の変更は、このタブにも反映されます。": "Open the image-processing window with a preview, histogram, and area selection.\nChanges to the processing steps are also reflected in this tab.",
    "メイン画面で現在選ばれている画像処理へ戻します。": (
        "Restore the image-processing steps currently selected in the main "
        "window."
    ),
    "PCの構成から見積もった、選べる同時処理数の上限は{max_w}です。\n": (
        "Based on this PC's configuration, the maximum number of concurrent jobs is {max_w}.\n"
    ),
    "複数の画像系列を別々のプロセスで同時に処理します。\n": "Process multiple image series concurrently in separate processes.\n",
    "同時処理数を増やすと使用メモリが増えます。速くなるとは限りません。\n1では順番に処理し、2以上では系列が完了するたびに進捗を更新します。": "More concurrent jobs use more memory and may not run faster.\nAt 1, series run in order; at 2 or more, progress updates when each series finishes.",
    "同じ測定点で、大きいサブセットの変位を次の小さいサブセットの探索に使います。\n誤った位置への移動を抑えるための方法です。": "At each measurement point, use the displacement from a larger subset to guide the search with the next smaller subset.\nThis method aims to reduce jumps to incorrect positions.",
    "変位平滑 σ:": "Displacement smoothing σ:",
    "正則化 λ:": "Regularization λ:",
    "90%保持波長 [px]:": "90% wavelength [px]:",
    "90%保持波長 [px]": "90% wavelength [px]",
    "全波長で90%以上": "All ≥90%",
    "格子軸方向の正弦状の変位が、正則化後に振幅の90%を保つ波長です。\n長くするほど平滑化が強くなります。":
        "Wavelength at which a sinusoidal displacement along a grid axis retains 90% of its amplitude after regularization.\nA longer wavelength gives stronger smoothing.",
    '撮影条件に合う方法を確認してください': 'Check which method suits your imaging conditions.',
    # Compact sidebar labels
    "解析設定": "Analysis",
    "入力データ": "Input data",
    "範囲・スケール": "Range / scale",
    "DIC パラメータ": "DIC parameters",
    "サブピクセル補間": "Subpixel registration",
    "後処理 / 補正": "Post-processing / correction",
    "非圧縮仮定": "Incompressibility",
    "出力 / 保存": "Export / save",
    "動画・TIFFを開く": "Open video / TIFF",
    "画像フォルダを開く": "Open image folder",
    "AVI / MP4 / MOV / MKV の動画（8 bitで読み込みます）、または複数ページTIFFを開きます。\nファイルをこの画面へドラッグ＆ドロップしても開けます。": "Open an AVI / MP4 / MOV / MKV video (read as 8-bit) or a multi-page TIFF.\nFiles can also be dragged and dropped onto this window.",
    "TIF / TIFF / PNG / JPG / JPEG / BMP の連番画像があるフォルダを開きます。\nファイル名の数字を数値順に並べて読み込みます。": "Open a folder containing a TIF / TIFF / PNG / JPG / JPEG / BMP image sequence.\nImages are loaded in natural numeric filename order.",
    "未選択": "None selected",
    "開始:": "Start:",
    "終了:": "End:",
    "未設定": "Not set",
    "スケール mm/px:": "Scale mm/px:",
    "カスタム参照を作成": "Custom reference",
    "(解析と同じ)": "(same as input)",
    "解析と同じ": "Same as input",
    "別ファイル": "Other file",
    "別フォルダ": "Other folder",
    "ソース:": "Source:",
    "ソースを選択…": "Select source…",
    "プレビュー": "Preview",
    "ROI 有効化": "Enable ROI",
    "矩形選択": "Pick rectangle",
    "画像全体": "Full image",
    "サブセット:": "Subset:",
    "グリッド間隔:": "Step size:",
    "探索範囲:": "Search range:",
    "逐次参照更新": "Incremental correlation",
    "大域動き補償": "Global motion prediction",
    "適応参照更新": "Adaptive reference update",
    "逐次初期値更新": "Incremental initial guess",
    "1（差分）": "1 (diff)",
    "ひずみ計算窓 N×N:": "Strain window N×N:",
    "変位正則化": "Regularize displacement",
    "ゴースト除去": "Static artifact removal",
    "X 制御点数:": "X control points:",
    "Y 制御点数:": "Y control points:",
    "B-spline 次数:": "B-spline degree:",
    "各軸の評価点数:": "Evaluation points per axis:",
    "収束許容差:": "Convergence tolerance:",
    "最大反復:": "Max iterations:",
    '局所変形の半径:': 'Local deformation radius:',
    "特徴分割数:": "Feature divisions:",
    "設定目安を計算": "Suggest settings",
    "放物線": "Parabolic fit",
    "ガウス": "Gaussian fit",
    "IC-GN": "IC-GN",
    "bspline5": "bspline5",
    "bspline3": "bspline3",
    "格子微分": "Displacement field",
    "IC-GN 勾配": "Subset shape function",
    "補正を適用": "Apply correction",
    "外れ値しきい値:": "Outlier threshold:",
    "0 — 局所平均": "0 — Local mean",
    "1 — 局所平面": "1 — Local plane",
    "2 — 局所二次": "2 — Local quadratic",
    "3 — 局所三次": "3 — Local cubic",
    "外れ値のみ置換": "Replace outliers only",
    "全点を局所フィット": "Refit all points",
    "非圧縮仮定モード": "Incompressibility mode",
    "線形近似": "Linear approximation",
    "有限変形式": "Finite deformation",
    "サブセット別 CSV": "Per-subset CSV",
    "動画エクスポート": "Export video",
    "静止画エクスポート": "Export image",
    "ZNCC": "ZNCC",
    "Lucas-Kanade解析は廃止されました。再解析の設定をZNCCに変更しました。\n保存済みの解析結果は変更しません。": "Lucas-Kanade analysis has been removed. New analyses will use ZNCC.\nSaved analysis results are unchanged.",
    'Lucas-Kanadeの保存結果（方式は廃止、再解析はZNCC）': 'Saved Lucas-Kanade results (method retired, rerun with ZNCC)',
    "Lucas-Kanadeによる解析は廃止されました。\nZNCCを選び、設定を保存し直してください。": "Lucas-Kanade analysis has been removed.\nSelect ZNCC and save the settings again.",
    "解析方法を選び直してください": "Choose an analysis method again",
    "Lucas-Kanade": "Lucas-Kanade",
    "muDIC": "muDIC",
    "Exx": "Exx",
    "Eyy": "Eyy",
    "Exy": "Exy",
    "ε1": "ε1",
    "ε2": "ε2",
    "θ_p": "θ_p",
    "相関": "Correlation",
    "U": "U",
    "V": "V",
    "工学ひずみ": "Small strain",
    "Green-Lagrange": "Green-Lagrange",
    "ε_zz 線形": "ε_zz (linear)",
    "ε_zz 有限": "ε_zz (finite)",
    "γ_eq": "γ_eq",
    # ── Finite strain measures (Green-Lagrange / true strain) ──────────
    '未知のひずみ測度: {measure}': 'Unknown strain measure: {measure}',
    'ひずみ測度:': 'Strain measure:',
    '有限ひずみを復元（再計算なし, {v} フレーム）':
        "Finite strain restored (not recalculated, frames: {v})",
    '有限ひずみを全フレーム計算中… ({v} フレーム)':
        'Computing finite strain for all frames… ({v} frames)',
    '表示中のフレームの有限ひずみを計算中…':
        'Computing finite strain for the displayed frame…',
    '有限ひずみを全フレーム計算中… {current} / {total}':
        'Computing finite strain for all frames… {current} / {total}',
    '有限ひずみの全フレーム計算完了: {v} フレーム':
        "Finite-strain calculation complete: {v} frames",
    '表示中のフレームの有限ひずみを計算しました':
        'Finite strain calculated for the displayed frame',
    '有限ひずみの全フレーム計算に失敗しました: {message}':
        "Finite-strain calculation failed: {message}",
    '有限ひずみキャッシュの完了後にプロジェクトを保存します。':
        'The project will be saved after the finite-strain cache is complete.',
    '有限ひずみキャッシュ計算後に保存…':
        'Saving after the finite-strain cache is complete…',
    'プロジェクト保存を中止しました: {reason}':
        "Project save canceled: {reason}",
    '解析結果またはプロジェクトが置き換えられました':
        'The analysis results or project were replaced',
    '保存待機中に解析結果が置き換えられました':
        'The analysis results were replaced while waiting to save',
    '有限ひずみキャッシュの計算に失敗しました':
        'The finite-strain cache calculation failed',
    '保存中止': "Save canceled",
    '有限ひずみの計算に失敗したため、プロジェクトを保存できませんでした:\n{message}':
        'The project could not be saved because finite-strain calculation failed:\n{message}',
    'プロジェクトの保存または読込が完了してから閉じてください。':
        'Wait for the project save or load to finish before closing.',
    'バックグラウンド計算の停止を待っています。もう一度閉じてください。':
        "Waiting for the background calculation to stop. Close the window again afterward.",
    # Display-controls tab name
    '詳細表示設定': 'Display settings',
    # Draw style (combined interpolation x follow-deformation dropdown) + display settings modal
    '描画スタイル:': 'Draw style:',
    '滑らか（初期位置固定）': "Interpolated (reference positions)",
    '滑らか（変形追従）': "Interpolated (tracked positions)",
    'セルごと（固定）': "Per-subset (reference positions)",
    'セルごと（変形追従）': "Per-subset (tracked positions)",
    'ヒートマップの描き方だけを変更し、数値は変えません。\n'
    '- 滑らか（初期位置固定）: 初期サブセット位置に固定した滑らかな表示（既定）。\n'
    '- 滑らか（変形追従）: 滑らかな分布を追跡後のサブセット位置へ変形して表示。\n'
    '- セルごと（固定）: 補間せず、各サブセット値を初期位置の単色ブロックで表示。\n'
    '- セルごと（変形追従）: 補間・隣接平均をせず、各サブセット値を追跡後位置の単色セルで表示。':
        "Changes only how the heatmap is drawn, not numeric values.\n- Interpolated (reference positions): shows a smooth field fixed to the initial subset positions (default).\n- Interpolated (tracked positions): warps the smooth field to the tracked subset positions.\n- Per-subset (reference positions): shows each subset value as a solid block at its initial position, without interpolation.\n- Per-subset (tracked positions): shows each subset value as a solid cell at its tracked position, without interpolation or neighbor averaging.",
    '詳細表示設定…': 'Display settings…',
    '配色・ベクトル・ビュー初期化などの詳細を別ウィンドウで開きます。':
        "Open detailed settings such as colormap, vectors, and view reset in a separate window.",
    'この機能は工学ひずみの表示で使用できます。\n有限ひずみの表示には対応していません。': "This feature is available when displaying small strain.\nIt is not available for finite-strain displays.",
    # _SUBSET_CSV_DISPLAY_TYPE_KEYS (Type column label of the subset CSV)
    '工学ひずみ（微小/Cauchy）': "Small strain (Cauchy)",
    'Green-Lagrange ひずみ': 'Green-Lagrange strain',
    '真ひずみ（対数/Hencky）': 'True strain (logarithmic/Hencky)',
    # STRAIN_MEASURE_DESC captions, translated when the selection changes.
    '微小ひずみ ε=½(∇u+∇uᵀ)。小変形向け（既定）。大回転で偽ひずみが出る。':
        'Small strain ε=½(∇u+∇uᵀ). For small deformation (default). Large rotation yields spurious strain.',
    'Green-Lagrange E=½(FᵀF−I)。大変形・回転に対し回転不変（参照配置）。':
        "Green-Lagrange E=½(FᵀF−I). Rotation-invariant under large deformation and rotation (reference configuration).",
    '真ひずみ（対数/Hencky）E=½·ln(FᵀF)。主値 ln(λ)。大変形・回転で回転不変。':
        "True strain (logarithmic/Hencky) E=½·ln(FᵀF). Principal values ln(λ). Rotation-invariant under large deformation and rotation.",
    # STRAIN_MEASURE_SHORT (colorbar suffix); '真ひずみ' below is also the STRAIN_MEASURE_LABELS combo item
    '工学': "Small strain",
    '真ひずみ': 'True',
    'サブセット={size}px': "Subset={size} px",
    '保存完了（注意あり）': 'Saved (with warning)',
    '注意: {v}': 'Warning: {v}',
    '完了: {n_success}/{n_total} 件成功（注意 {count}件）':
        "Done: {n_success}/{n_total} succeeded (warnings: {count})",
    # Time-series graph export dialog.
    '成分:': 'Component:',
    '単位:': 'Unit:',
    # Optimization controls.
    '固定参照': 'Fixed reference',
    '最適化を実行': 'Run optimization',
    '最適化を停止': 'Stop optimization',
    '最適化エラー': 'Optimization error',
    '〜': "–",
    '探索範囲': 'Search range',
    'パラメータ不正': 'Invalid parameter',
    'サブセットの最大が最小より小さいです。': "The maximum subset size is smaller than the minimum.",
    '実行中… {cur}/{total}': "Running… {cur}/{total}",
    '計算中': 'Calculating',
    '補正: {done}/{total} 枚 (%p%)': 'Correction: frame {done}/{total} (%p%)',
    '補正前の表示へ切り替えても計算は続きます。': "Calculation continues even if you switch to the raw view.",
    'ひずみ変換: {done}/{total} 枚 (%p%)': 'Strain conversion: frame {done}/{total} (%p%)',
    '選択したひずみ測度へ変換した枚数です。': 'Frames converted to the selected strain measure.',
    '補正後の表示を準備中…': 'Preparing the corrected view…',
    '選択したひずみ測度の表示を準備中…': 'Preparing the view in the selected strain measure…',
    '表示を準備中…': 'Preparing the view…',
    # Export settings panel (compact labels)
    'DPI': 'DPI',
    'ラベル': 'Label',
    '目盛り': "Tick labels",
    'タイトル': 'Title',
    '軸': 'Axes',
    '横軸': 'X axis',
    'タイトル表示': 'Show title',
    'X軸ラベル': 'X label',
    'Y軸ラベル': 'Y label',
    'X範囲': 'X range',
    'Y範囲': 'Y range',
    '目盛り向き': "Tick direction",
    'X書式': 'X format',
    'Y書式': 'Y format',
    '軸入替': 'Swap axes',
    'X反転': 'Invert X',
    'Y反転': 'Invert Y',
    'グリッド': 'Grid',
    '線種': 'Line style',
    "線色 フィルタ前": "Line color (unfiltered)",
    "線色 フィルタ後": "Line color (filtered)",
    "線幅 フィルタ前": "Line width (unfiltered)",
    "線幅 フィルタ後": "Line width (filtered)",
    '凡例': 'Legend',
    '位置': 'Position',
    'サイズ': 'Size',
    "ラベル フィルタ前": "Label (unfiltered)",
    "ラベル フィルタ後": "Label (filtered)",
    'PNG 出力（表示中）': 'Export PNG (current)',
    '一括 PNG 出力（成分選択）': "Batch PNG export (select components)…",
    "グラフを保存": "Save graph",
    'PNG (*.png);;PDF (*.pdf);;すべて (*)': "PNG (*.png);;PDF (*.pdf);;All files (*)",
    '出力する成分を選択': 'Select components to export',
    '一括 PNG 出力': 'Batch PNG export',
    '出力失敗': 'Export failed',
    'PNG を出力しました: {path}': 'Exported PNG: {path}',
    "グラフを保存しました: {path}": "Graph saved: {path}",
    # Export settings panel: section headings
    '図': 'Figure',
    'フォント': 'Font',
    'グリッド・線': "Grid and lines",
    # Export settings panel: field labels
    '幅 [cm]': 'Width [cm]',
    '高さ [cm]': 'Height [cm]',
    '太字': 'Bold',
    ' (エラー {_error_count})': " (errors: {_error_count})",
    '(未選択 — 「ソースを選択…」で指定)': '(Not selected — use “Select source…” to choose)',
    '入力・保存先': 'Input and output folders',
    '1 フレーム戻る (Left)': 'Step back 1 frame (Left)',
    '1 フレーム進める (Right)': 'Step forward 1 frame (Right)',
    '解析対象': 'Analysis targets',
    '<b>一括解析の設定:</b> シングル解析の現在値': '<b>Batch analysis settings:</b> current single-analysis settings',
    '<b>一括解析の設定:</b> ファイル {name}': '<b>Batch analysis settings:</b> file {name}',
    '局所体積を保存し、面外せん断を無視できる場合に使用します。': 'Use when local volume is preserved and out-of-plane shear is negligible.',
    '直接測定していない奥行き方向ひずみを推定します。\n適用前に、材料名だけで判断せず、独立した測定または\n材料モデルで仮定を確認してください。': "Estimates the out-of-plane strain, which is not measured directly.\nBefore use, do not judge from the material name alone; verify the assumption\nwith an independent measurement or material model.",
    '<h3>SHINARI-2D</h3><p><b>S</b>oftware <b>H</b>arnessing <b>I</b>mages for <b>N</b>umerical <b>A</b>nalysis and <b>R</b>esult <b>I</b>nterpretation</p><p>デジタル画像相関法による面内変位・ひずみ解析</p><p>解析方式: ZNCC / muDIC（muDICは研究モードのみ）</p><p>設定比較: サブセット比較。研究モードでは位置・空間処理の比較も使えます</p>': "<h3>SHINARI-2D</h3><p><b>S</b>oftware <b>H</b>arnessing <b>I</b>mages for <b>N</b>umerical <b>A</b>nalysis and <b>R</b>esult <b>I</b>nterpretation</p><p>In-plane displacement and strain analysis by digital image correlation</p><p>Analysis methods: ZNCC / muDIC (muDIC in Lab Mode only)</p><p>Settings comparison: subset comparison; Lab Mode also offers the subpixel and spatial processing comparison</p>",
    '動画が入っているフォルダを選択': 'Select the folder containing video files',
    'AVI エクスポート完了': 'AVI export complete',
    '動画ファイル（AVI / MP4 / MOV / MKV）': 'Video files (AVI / MP4 / MOV / MKV)',
    '動画フォルダを選択': 'Select video folder',
    'AVI 保存先を選択': 'Select AVI save location',
    'AVI 出力中止': "AVI export canceled",
    'AVI 動画 (*.avi);;すべてのファイル (*)': 'AVI video (*.avi);;All files (*)',
    'BGR フレームを期待しましたが shape={shape}': 'Expected a BGR frame but got shape={shape}',
    '一括解析の設定をシングル解析と同期しました': 'Batch analysis settings were synchronized with single analysis',
    '一括解析の設定を読み込みました: {name}': 'Loaded batch analysis settings: {name}',
    '一括解析の設定をシングル解析の現在値に戻します。': 'Restore batch analysis settings to the current single-analysis settings.',
    '一括解析だけに使うJSON設定を読み込みます。\nシングル解析の設定は変更しません。': 'Load a JSON settings file for batch analysis only.\nSingle-analysis settings are not changed.',
    '一括解析用の設定を開く': 'Open batch analysis settings',
    'CSV ファイル (*.csv);;すべてのファイル (*)': 'CSV files (*.csv);;All files (*)',
    '保存確認後に書き出し先の状態が変わりました。\n既存ファイルを確認して、もう一度保存してください。': 'The export destination changed after confirmation.\nCheck the existing files, then save again.',
    '保存先の状態が変わったため、書き出し前の状態へ自動復元できませんでした。\n復旧用ファイルは保護されています。保存先を操作せず、ログを添えて報告してください。': 'The destination changed, so the state before export could not be restored automatically.\nRecovery files are protected. Do not change the destination; report the issue with the log.',
    'DIC 解析が完了しました。': 'DIC analysis complete.',
    'DIC 解析中…': 'Running DIC analysis…',
    'メモリの空きに合わせ、並列数を {requested} から {workers} に減らします。\nほかのアプリを閉じて解析し直すと速くなる場合があります。': 'Using {workers} parallel workers instead of {requested} to fit the free memory.\nClosing other applications and re-running may make the analysis faster.',
    'メモリの空きが足りないため、1枚ずつ解析します。\nほかのアプリを閉じて解析し直すと速くなる場合があります。': 'Not enough free memory for parallel workers; analyzing one image at a time.\nClosing other applications and re-running may make the analysis faster.',
    'メモリの空きが足りないため、1枚ずつ解析します。': 'Not enough free memory; analyzing one image at a time.',
    'メモリの空きを確認できないため、1枚ずつ解析します。': 'Free memory could not be determined; analyzing one image at a time.',
    '空きメモリ': 'free memory',
    '空きメモリを確認できません': 'free memory could not be determined',
    '同時実行数: 設定 {requested} → 実行 {actual}（{reason}）': 'Concurrent jobs: requested {requested} → actual {actual} ({reason})',
    '同時実行数: 設定 {requested}・対象 {eligible} → 実行 {actual}（{reason}）': 'Concurrent jobs: requested {requested}, inputs {eligible} → actual {actual} ({reason})',
    '並列での解析に失敗したため、最初から1枚ずつ解析し直します。': 'Parallel analysis failed; restarting from the first image, one at a time.',
    'DIC 解析中…（並列 {workers}）': 'Running DIC analysis… (workers: {workers})',
    # Per-subset CSV export.
    'サブセット別 CSV 保存先:': 'Per-subset CSV destination:',
    'サブセット別 CSV 保存先を選択': 'Select per-subset CSV output folder',
    'サブセット別 CSV 出力完了': "Per-subset CSV export complete",
    'サブセット別 CSV（{type_label}）出力中…': 'Writing per-subset CSV ({type_label})…',
    'サブセット別 CSV を保存': 'Save per-subset CSV',
    "チェックを入れるとCSVの成分を選べます。選び直すには一度外し、もう一度チェックします。": "Select the checkbox to choose which values to export. To change the selection, clear the checkbox and select it again.",
    'サブセット別 CSV に書き出せる値がありません。\n［サブセット別 CSV を保存］をONにし直し、値を選んでください。':
        "None of the chosen values can be written to the per-subset CSV.\nTurn “Save per-subset CSV” off and on again, then choose the values.",
    "各入力のサブセット別CSVを保存します。ファイル名は重複を避けて自動調整します。\n＜出力名＞_strain.csv / _displacement.csv / _components.csv（選んだ値による）\n文字コードcp932、改行CRLF。列の定義は詳細マニュアルを参照してください。": "Save per-subset CSV files for each input. Output names are adjusted to avoid duplicates.\n<output_name>_strain.csv / _displacement.csv / _components.csv (depending on the chosen values)\ncp932 encoding, CRLF line endings. See the detailed manual for column definitions.",
    'ひずみ': 'Strain',
    '変位': 'Displacement',
    'F1 — 最短手順を表示': "F1 — Show the shortest workflow",
    "シングル解析と同期": "Sync with single analysis",
    'GUI に反映中… ({v} フレーム)': 'Updating GUI… (frames: {v})',
    'OFF: フレーム範囲の先頭フレームを参照画像に使用': "Off: the first frame of the frame range is used as the reference image",
    'ROI {roi_w}×{roi_h}px から制御点数を算出': "The control-point counts were calculated from the {roi_w}×{roi_h} px ROI.",
    'ROI が小さすぎます。サブセットサイズを小さくするか、ROI を大きく設定してください。': "The ROI is too small. Reduce the subset size or enlarge the ROI.",
    'ROI を画像全体に揃えます。': 'Fit the ROI to the whole image.',
    'ROI 未設定のため制御点数は据え置き': 'The control-point counts are unchanged because no ROI is set.',
    'Shift+F1 — 全機能の説明を表示': "Shift+F1 — Show descriptions of all features",
    'SHINARI-2D — マニュアル': 'SHINARI-2D — Manual',
    'SHINARI-2D について': 'About SHINARI-2D',
    'SHINARI-2D について…': 'About SHINARI-2D…',
    'TIF サブフォルダ {v} 件検出 (解析可能 {runnable} 件、FPS は手動入力してください)': "TIF subfolders found: {v} ({runnable} runnable; enter FPS manually)",
    'TIF シーケンスフォルダ (親フォルダ → サブフォルダ各々を 1 ジョブ)': "TIF sequence folders (parent folder → one job per subfolder)",
    '画像フォルダを開く(&T)': "Open &image folder",
    'VideoWriter open 失敗: path={out_path}, fourcc={fourcc_str}, fps={fps}, size={frame_size}': 'VideoWriter open failed: path={out_path}, fourcc={fourcc_str}, fps={fps}, size={frame_size}',
    'base_fps は正である必要があります: {base_fps}': 'base_fps must be positive: {base_fps}',
    '局所変形の半径は正の値で指定してください。': 'Enter a positive local-deformation radius.',
    'frame は ndarray である必要があります: {v}': 'frame must be an ndarray: {v}',
    'frame_end > frame_start が必要: {frame_start} → {frame_end}': 'frame_end > frame_start is required: {frame_start} → {frame_end}',
    "icgn_fallback='{icgn_fallback}' は無効です。有効値: {valid_fallback}": "icgn_fallback='{icgn_fallback}' is invalid. Valid values: {valid_fallback}",
    "icgn_interp='{icgn_interp}' は無効です。有効値: {valid_interp}": "icgn_interp='{icgn_interp}' is invalid. Valid values: {valid_interp}",
    "icgn_shape='{icgn_shape}' は無効です。有効値: {valid_shape}": "icgn_shape='{icgn_shape}' is invalid. Valid values: {valid_shape}",
    "strain_source='{strain_source}' は無効です。有効値: {valid_strain_source}": "strain_source='{strain_source}' is invalid. Valid values: {valid_strain_source}",
    'プロジェクトの基本情報を読み取れません。\n対応するファイルを選び直すか、元データから作り直してください。': 'The basic project information cannot be read.\nSelect a compatible file, or recreate it from the source data.',
    'max_rate_fps は正である必要があります: {max_rate_fps}': 'max_rate_fps must be positive: {max_rate_fps}',
    "method='{method}' は無効です。有効値: {valid_methods}": "method='{method}' is invalid. Valid values: {valid_methods}",
    "mode は '{MODE_OUTLIERS_ONLY}' / '{MODE_ALL_POINTS}' のいずれか (現値: {mode})": "mode must be one of '{MODE_OUTLIERS_ONLY}' / '{MODE_ALL_POINTS}' (current: {mode})",
    'polyfit_degree は {DEGREE_MIN}..{DEGREE_MAX} の範囲で指定してください (現値: {polyfit_degree})': 'polyfit_degree must be in the range {DEGREE_MIN}..{DEGREE_MAX} (current: {polyfit_degree})',
    'polyfit_window は {WINDOW_MIN}..{WINDOW_MAX} の範囲で指定してください (現値: {polyfit_window})': 'polyfit_window must be in the range {WINDOW_MIN}..{WINDOW_MAX} (current: {polyfit_window})',
    'set_reference() を先に呼び出してください。': 'Call set_reference() first.',
    'skip は 1 以上である必要があります: {skip}': 'skip must be at least 1: {skip}',
    'speed_multiplier は正である必要があります: {speed_multiplier}': 'speed_multiplier must be positive: {speed_multiplier}',
    "subpixel_method='{subpixel_method}' は無効です。有効値: {valid_subpixel}": "subpixel_method='{subpixel_method}' is invalid. Valid values: {valid_subpixel}",
    'u と v は同じ形状である必要があります。': 'u and v must have the same shape.',
    'writer は既に close されています': 'writer is already closed',
    '{PROJECT_NAME} が同梱されていない不正な .dicproj です: {in_path}': 'Invalid .dicproj that does not contain {PROJECT_NAME}: {in_path}',
    '{n_success} / {n_total} 件のプロジェクトを保存しました。\n保存先: {v}': "Projects saved: {n_success} of {n_total}.\nDestination: {v}",
    '{name}\n選択 {n} / 全 {raw} フレーム': '{name}\nSelected {n} / {raw} total frames',
    '{v} 件検出（解析可能 {runnable} 件）': '{v} found ({runnable} runnable)',
    '変位の大きさが下限値以上のサブセット中心を表示します。': 'Shows subset centers whose displacement magnitude is at or above the threshold.',
    '⏸ 停止': '⏸ Stop',
    '▶ 再生': '▶ Play',
    '⚠ 参照範囲にフレームがありません': '⚠ No frames in the reference range',
    'エラー': 'Error',
    'エラー: {v}': 'Error: {v}',
    'カラーバー:': 'Colorbar:',
    "Jet": "Jet",
    'Viridis': 'Viridis',
    'Turbo': 'Turbo',
    'Plasma': 'Plasma',
    'Inferno': 'Inferno',
    'Magma': 'Magma',
    'Hot': 'Hot',
    '配色:': 'Colormap:',
    'キャンセル': 'Cancel',
    'グレースケールフレームを期待しましたが shape={shape}': 'Expected a grayscale frame but got shape={shape}',
    'サブセット中心（補正後）': 'Subset center (after correction)',
    'サブセット中心（追跡位置）': 'Subset center (tracked position)',
    'サブセット時系列': 'Subset time series',
    'サブセット未選択': 'No subset selected',
    'サブピクセル変位を見やすくするため、矢印の長さだけをN倍します。数値は変わりません。': 'Multiplies only arrow lengths by N so that subpixel displacement is easier to see. Numerical values do not change.',
    'シングル解析': "Single analysis",
    'シングル解析の設定を一括解析にも使います（既定）。': 'Use the single-analysis settings for batch analysis as well (default).',
    'ステップ': 'Step',
    'ステップ:': "Frame step:",
    'ステータス: ⚠ パラメータ変更後 — 再計算が必要': 'Status: ⚠ Parameters changed — recalculation required',
    'ステータス: ⚠ 保存時のフィルタ条件と現在値が違うため再計算が必要': 'Status: ⚠ Filter settings differ from when saved; recalculation required',
    'ステータス: ✓ 適用済み（プロジェクトから復元、{n}枚）': 'Status: ✓ Applied (restored from project, {n} images)',
    'ステータス: ✗ エラー': 'Status: ✗ Error',
    "ステータス: ⚠ 保存されたフィルタ結果は古い形式のため読み込みません。「全解析結果に適用」で作り直せます": "Status: ⚠ The saved filter result uses an older format and was not loaded. Press “Apply to all analysis results” to rebuild it",
    "保存された時系列フィルタの結果は古い形式（ひずみ3成分だけで、変位と追跡格子の座標を含まない）のため、読み込みません。\n保存されていたフィルタの設定は画面に戻してあります。「全解析結果に適用」を押すと、この設定で作り直します。\n古い版とは計算方法が違うため、作り直した値は古い値と一致しないことがあります。\n上書き保存すると、古い結果はファイルから除かれます。": "The time-series filter result saved in this project uses an older format (only the three strain components, without displacement or tracked-grid coordinates) and is not loaded.\nThe saved filter settings have been restored. Press “Apply to all analysis results” to rebuild the result with these settings.\nBecause the older version calculated it differently, the rebuilt values may not match the old ones.\nSaving over the project removes the old result from the file.",
    'ステータス: 未適用': 'Status: Not applied',
    'ステータス: 未適用（解析結果が更新された）': 'Status: Not applied (analysis results were updated)',
    'ステータス: 保存済み（研究モードで利用可能）': 'Status: Saved (available in Lab Mode)',
    'ステータス: 計算中…': 'Status: Computing…',
    '入力データを読み込み中: {name}': 'Loading input data: {name}',
    'バックエンド: muDIC 使用可': 'Backend: muDIC available',
    'バックエンド: muDIC 未導入（導入手順はヘルプ）': 'Backend: muDIC not installed (see Help for setup)',
    'muDIC がインストールされていません。\n詳細マニュアル §8 のインストール手順を実行してください。': "muDIC is not installed.\nFollow the installation steps in Detailed manual §8.",
    'バックエンド: {method}': 'Backend: {method}',
    'バックエンド: —': "Backend: —",
    'ヒートマップ（フィルタ後）': 'Heatmap (after filtering)',
    'ヒートマップ': 'Heatmap',
    'ヒートマップ（補正前）': 'Heatmap (before correction)',
    'ヒートマップ（補正後）': 'Heatmap (after correction)',
    'ビューポート上でドラッグして ROI を矩形指定します。': 'Drag on the viewport to specify the ROI rectangle.',
    'ビューポート上でドラッグして ROI を選択してください…': "Drag on the viewport to select an ROI…",
    'ビュー初期化': "Reset view",
    'ファイル(&F)': "&File",
    'ファイル: {name} ({n}/{raw})': 'File: {name} ({n}/{raw})',
    'ファイル: {out_path}\n  フレーム数: {n_out}  fps: {out_fps:.1f}\n  サイズ: {size_mb:.1f} MB': "File: {out_path}\n  Frames: {n_out}  FPS: {out_fps:.1f}\n  Size: {size_mb:.1f} MB",
    'ファイル: {out_path}\nサイズ: {size_mb:.1f} MB': 'File: {out_path}\nSize: {size_mb:.1f} MB',
    'ファイル: 未読込': 'File: not loaded',
    'ファイルから読込...': "Load from file…",
    'ファイル名': 'File name',
    'フィールド:': 'Field:',
    'フレームが 2 枚以上必要です。': 'At least 2 frames are required.',
    'フレームを1枚も読み込めませんでした': 'No frames could be loaded',
    'フレームを読み込めませんでした。': "Could not load the frame.",
    'フレームサイズが初期と異なります: 期待 {frame_size}, 実 {v}': 'Frame size differs from the initial size: expected {frame_size}, got {v}',
    '入力画像の寸法が途中で変わりました。基準: {reference_width}×{reference_height} px、対象: {frame_width}×{frame_height} px、フレーム: {frame_number}、入力元: {source}':
        'Input image dimensions changed within the sequence. Reference: '
        '{reference_width}×{reference_height} px; target: '
        '{frame_width}×{frame_height} px; frame: {frame_number}; source: {source}',
    '解析設定・解析結果・ソースパスを1ファイルに保存します。\n次回開くと、保存した表示設定と結果を読み込みます。': 'Saves analysis settings, results, and the source path in one file.\nOpening the file restores the saved display settings and results.',
    'プリセット保存': 'Save preset',
    'プリセット保存(&S)': "&Save preset",
    'プリセット保存: {path}': 'Preset saved: {path}',
    'プリセット保存中…': 'Saving preset…',
    'プリセット読込': 'Load preset',
    'プリセット読込(&L)': "&Load preset",
    'プリセット読込: {path}': 'Preset loaded: {path}',
    'プリセット読込中…': 'Loading preset…',
    'プリセット読込を中止しました。': "Preset loading was canceled.",
    '処理中はプリセットの解析範囲を変更できません。': 'The preset analysis range cannot be changed while another operation is running.',
    'プロジェクトファイルが見つかりません: {in_path}': 'Project file not found: {in_path}',
    'プロジェクト保存': 'Save project',
    'プロジェクトを上書き保存(&P)': "Save &project",
    '名前を付けてプロジェクトを保存(.dicproj)(&A)…': "Save project &as (.dicproj)…",
    'プロジェクト保存: {out_path} ({v} フレーム)': 'Project saved: {out_path} (frames: {v})',
    'プロジェクト保存中…': 'Saving project…',
    'プロジェクト保存先:': 'Project destination:',
    'プロジェクト保存先を選択': 'Select project output folder',
    'プロジェクト読込': 'Load project',
    'プロジェクト読込(.dicproj)(&O)…': "L&oad project (.dicproj)…",
    'プロジェクト読込: {name} (v{version}, {v} フレーム, 作成 {when})': 'Project loaded: {name} (v{version}, frames: {v}, created {when})',
    'プロジェクト読込中…': 'Loading project…',
    '背景準備: {percent}%': 'Preparing backgrounds: {percent}%',
    'ヘルプ': 'Help',
    'ヘルプ(&H)': "&Help",
    'ベクトル倍率:': 'Vector scale:',
    'ベクトル描画密度:': "Vector spacing (every Nth point):",
    '縦横それぞれ N 点ごとに1本の矢印を描きます。0はサブセット幅とグリッド間隔から自動設定します。\nサブセット中心の十字は間引きません。': "Draws one arrow every N points along each axis. At 0, the spacing is set automatically from the subset size and step size.\nSubset-center crosses are not thinned.",
    'メディアン': 'Median',
    'ループ': 'Loop',
    'ローパス': 'Low-pass',
    '一括解析': 'Batch analysis',
    '一括解析停止': 'Stop batch analysis',
    '一括解析完了': 'Batch analysis complete',
    '一括解析開始': 'Start batch analysis',
    '不透明度:': 'Opacity:',
    '並列ジョブ数:': 'Parallel job count:',
    '並列実行中 ({_completed_count}/{v} 完了)...': "Running in parallel ({_completed_count}/{v} complete)…",
    '保存する解析結果がありません。先に解析を実行してください。': 'No analysis results to save. Run an analysis first.',
    '保存完了': 'Saved',
    '画像処理に失敗しました: {msg}': 'Image processing failed: {msg}',
    '出力先を取得できませんでした': 'Could not determine the output folder',
    '値域: —': "Range: —",
    '停止': 'Stopped',
    '停止されました': 'Stopped',
    '参照画像を設定し直してから再解析してください。': 'Set the reference image again before restarting the analysis.',
    '停止リクエスト中...': "Stop requested…",
    '停止中…': 'Stopping…',
    '先にデータを読み込んでください。': "Load data first.",
    '先に入力データを読み込んでください。': "Load the input data first.",
    '先頭フレームへ (Home)': 'Go to first frame (Home)',
    '入力': 'Input',
    '入力モード:': 'Input mode:',
    '再生 / 一時停止 (Space)': 'Play / pause (Space)',
    '再生情報: ―': "Playback info: —",
    '再起動が必要': 'Restart required',
    '処理中…': 'Processing…',
    '出力する結果がありません。': 'No results to export.',
    '別の処理が実行中です。': 'Another process is running.',
    '別の処理が実行中です。完了か停止後に試してください。': 'Another process is running. Try again after it finishes or is stopped.',
    '別の処理が実行中です。完了してから再度実行してください。': 'Another process is running. Try again after it finishes.',
    '別の処理が実行中です。完了後に再度実行してください。': 'Another process is running. Try again after it finishes.',
    '前回保存した解析結果を復元します。元動画があれば再生・追加解析も可能。': 'Restores the previously saved analysis results. If the source video is available, playback and further analysis are also possible.',
    '移動下限以上の点のみ表示': 'Show only points at or above the displacement threshold',
    '動画エクスポート中…': 'Exporting video…',
    '動画エクスポートを中止しています…': 'Stopping video export…',
    '動画エクスポートを中止しました。': 'Video export was stopped.',
    '動画エクスポートの中止を待っています。もう一度閉じてください。': "Waiting for video export to stop. Close the window again afterward.",
    '中止完了後に、もう一度閉じてください。': "Close the window again after the cancellation finishes.",
    '動画・TIFFを開く(&V)': "Open &video / TIFF",
    '動画フォルダ:': 'Video folder:',
    '参照: 1枚（平均化なし）': 'Reference: 1 frame (no averaging)',
    '参照: {k}枚を平均（改善量は未測定）': 'Reference: averaging {k} frames (gain not measured)',
    '試料が静止し、画像ごとのノイズが独立で同程度なら、信号対雑音比は理論上、1枚のときの約{g:.2f}倍です。\n実際の改善量は測定していません。': 'If the specimen is stationary and the noise in each frame is independent and of similar magnitude, the signal-to-noise ratio is theoretically about {g:.2f} times that of a single frame.\nThe actual improvement has not been measured.',
    '参照ファイルを選択': 'Select reference file',
    '参照フォルダを選択': 'Select reference folder',
    '参照フレーム': "Reference image",
    '参照フレームのサイズ {v} が解析フレーム {v2} と一致しません。\n参照ソース/範囲を解析と同じ解像度のものに変更してください。': "The reference image size {v} does not match the analysis frame size {v2}.\nChoose a reference source or range with the same resolution as the analysis frames.",
    '参照フレームのプレビューを表示しました': "Reference image preview displayed",
    '参照フレーム平均化: フレームを1枚も読めませんでした': "Reference image averaging: no frames could be read",
    '参照フレーム生成中…': "Generating reference image…",
    '参照範囲: 末尾まで（画質改善は条件次第）': 'Reference range: through the end (image-quality gain depends on conditions)',
    '相関: —': "Correlation: —",
    '相関: しきい値以上 {good} / {total} ({v:.1f}%) @ {threshold:.2f} | 平均 {mean_c:.4f}': 'Correlation: at or above threshold {good} / {total} ({v:.1f}%) @ {threshold:.2f} | mean {mean_c:.4f}',
    '相関しきい値:': 'Correlation threshold:',
    '表示色と相関集計だけを変更します。\n解析の数値は変わらず、点の棄却も補正も行いません。': 'Changes only display colors and the correlation summary.\nAnalysis values stay the same, and no point is rejected or corrected.',
    '変位ベクトル': 'Displacement vector',
    '外れ値判定しきい値（標準偏差換算、初期値3.0）': "Sets the outlier threshold in standard deviations (default: 3.0).",
    '多項式次数:': 'Polynomial order:',
    '完了': 'Done',
    '完了 {_completed_count}/{total} (エラー {_error_count})': "Done {_completed_count}/{total} (errors: {_error_count})",
    '完了 {_completed_count}/{total}{err_part}': 'Done {_completed_count}/{total}{err_part}',
    '完了: {n_success}/{n_total} 件成功': 'Done: {n_success}/{n_total} succeeded',
    # Camera-fixed pattern removal.
    'カメラに固定された汚れや明るさのむらを動画から推定し、解析前の画像から除去して、影響を受けた測定点を補修します。\n試料の模様を変える場合があります。既知の変位で使用前後を比べてください。初期状態はOFFです。':
        "Estimates camera-fixed dirt and brightness non-uniformity from the image sequence, removes them before analysis, and repairs affected measurement points.\nIt can alter the specimen pattern. Compare results with and without it on images with known displacement. It is off by default.",
    # Iterative subpixel interpolation controls
    'IC-GN 補間:': 'IC-GN interpolation:',
    '形状関数:': 'Shape function:',
    '一次': 'First order',
    '二次': 'Second order',
    # Strain-source controls
    'ひずみ源:': 'Strain source:',
    # Saturation indicator.
    ' ⚠飽和': ' ⚠saturated',
    'プロジェクトに未保存の変更があります。入力または解析条件を変更すると現在の結果は破棄されます。保存せずに続行しますか？': 'The project has unsaved changes. Changing the input or analysis settings will discard the current results. Continue without saving?',
    # Time-series graph zoom and point controls
    "Ctrl+ドラッグで矩形ズーム、ホイールで拡大縮小、左クリックで表示画像を切り替えます。\nダブルクリックかEscでズーム解除。ズームしていないときのEscは画面を閉じます。": "Ctrl+drag to zoom to a rectangle, use the wheel to zoom, or left-click to change the displayed frame.\nDouble-click or Esc clears the zoom. When the graph is not zoomed, Esc closes the window.",
    '表示範囲を戻す': 'Reset view range',
    "拡大縮小を解除し、出力設定のX/Y範囲に戻します。範囲が未指定の場合は自動表示になります。": "Clear the interactive zoom and restore the X/Y ranges in the output settings. Unspecified ranges use automatic limits.",
    # Time-series filter: instant graph preview and explicit full-data apply
    '時系列フィルタ': 'Time-series filter',
    "周囲の中央値から大きく外れた値を、その中央値で置き換えます。": "Replaces values far from the surrounding median with that median.",
    ' 枚': ' frames',
    '外れ値と判定する厳しさです。小さいほど多くの値を置き換えます。':
        'Controls how strictly outliers are detected. Smaller values replace more points.',
    '各時刻の値を前後の中央値へ置き換え、短いスパイクを抑えます。':
        'Replaces each value with the surrounding median to suppress short spikes.',
    '前後の値を平均してノイズを抑えます。急な変化も弱まります。':
        'Averages neighboring values to reduce noise. Rapid changes are also smoothed.',
    '指定周波数より速い変化を弱めます。撮影速度の設定が必要です。':
        "Attenuates changes faster than the specified frequency. A frame rate is required.",
    "プレビューは表示中の曲線を直接処理します。\n全体への適用では変位・変位勾配からひずみを再計算するため、結果が異なる場合があります。": "The preview filters the displayed curve directly.\nApplying to all results recomputes strain from displacement or displacement gradients, so the results may differ.",
    '元データ': 'Original data',
    'フィルタ後': 'Filtered',
    '時系列フィルタ…': 'Time-series filter…',
    '表示中のグラフで設定を試せます。\n全解析結果への適用は設定画面内のボタンで実行します。':
        'Try settings on the displayed graph.\nUse the button in the settings window to apply them to all analysis results.',
    '撮影速度が未設定のため、周波数指定のフィルタはプレビューできません。':
        "Frequency-based filters cannot be previewed because the frame rate is not set.",
    '時系列フィルタ: 撮影速度が未設定（周波数指定は未反映）':
        "Time-series filter: frame rate not set (frequency filter not applied)",
    '時系列フィルタ: OFF': "Time-series filter: off",
    '時系列フィルタがすべてOFFのため、フィルタ前の結果へ戻しました。': 'All time-series filters are off. The display has returned to the unfiltered result.',
    'ローパスフィルタにはFPSが必要なため、フィルタ前の結果へ戻しました。\n［入力］タブで［FPS:］を設定してください。':
        'The low-pass filter needs a frame rate, so the display has returned to the unfiltered result.\nSet “Frame rate [fps]” on the “Input” tab.',
    'フィルタ後の結果を計算中です。\n計算が終わってから、もう一度書き出してください。':
        'The filtered result is still being calculated.\nExport again when the calculation has finished.',
    'フィルタ後の結果を計算できませんでした。\n設定を変えるか、［全解析結果に適用］を押してやり直してください。':
        'The filtered result could not be calculated.\nChange the settings, or press “Apply to all analysis results” to try again.',
    '補正後の結果を作れなかったため、フィルタを計算できませんでした。\n［後処理 / 補正］の設定を変えてから、もう一度押してください。':
        'The filter could not be calculated because the corrected results could not be created.\nChange the “Post-processing / correction” settings, then press the button again.',
    '補正後': 'Corrected',
    '相関重み付き時系列推定': 'Correlation-weighted time-series estimate',
    '時系列フィルタ: 全解析結果へ適用済み': 'Time-series filter: applied to all analysis results',
    '時系列フィルタ: このグラフにプレビュー中': 'Time-series filter: previewing on this graph',
    'フィルタプレビュー': 'Filter preview',
    '{label}（フィルタプレビュー）': '{label} (filter preview)',
    '（{count}処理）': ' (operations: {count})',
    '適用順: {filters}': "Applied in order: {filters}",
    '未適用（撮影速度が未設定）: {filters}': "Not applied (frame rate not set): {filters}",
    "サンプリング周波数: {fps:g} Hz": "Sampling frequency: {fps:g} Hz",
    "サンプリング周波数: {fps:g} Hz（撮影速度{capture:g} fps、解析のフレーム間隔{step}）": "Sampling frequency: {fps:g} Hz (frame rate {capture:g} fps, analysis frame interval {step})",
    '{label}（フィルタ後）': '{label} (filtered)',
    '右ペインと同じ状態の現在フレームを、ダイアログなしでPNG保存します。\n保存先: {path}\nヒートマップ表示中は現在のカラーバーも合成します。': 'Save the current frame as shown in the right pane without opening a dialog.\nDestination: {path}\nThe current colorbar is included for a heatmap.',
    '現在のPNG保存先をエクスプローラで開きます。\n保存先: {path}': 'Open the current PNG destination in File Explorer.\nDestination: {path}',
    # Multi-project tabs
    '新規プロジェクト': 'New project',
    '新しい空のプロジェクトタブを追加': "Add a new empty project tab.",
    '実行中のタブがあります。すべて停止して終了しますか？': 'Some tabs are still running. Stop all and quit?',
    '実行中はドロップで開けません。完了後にやり直してください。': "Dropped files cannot be opened while a task is running. Try again after it finishes.",
    'ドロップで読み込み: {name}': 'Loaded via drop: {name}',
    '出力不可': 'Cannot export',
    '表示中の画像がありません。': 'No image is currently displayed.',
    '保存失敗': 'Save failed',
    'PNG 保存: {path}': 'PNG saved: {path}',
    '全体 {pct}% — DIC {done}/{total} フレーム': 'Overall {pct}% — DIC frames: {done}/{total}',
    '全体 {pct}% — {done}/{total} フレーム': 'Overall {pct}% — frames: {done}/{total}',
    'マルチページ TIFF (フォルダ内の .tif/.tiff 各ファイルを 1 ジョブ)': "Multi-page TIFF (one job per .tif/.tiff file in a folder)",
    '動画: 親フォルダ直下の.avi/.mp4/.mov/.mkvを1ジョブずつ解析します（8 bitで読み込みます）。\nTIF シーケンス: 親フォルダ直下のサブフォルダ（それぞれに.tif/.tiffがあるもの）を1ジョブずつ解析します。\nマルチページ TIFF: フォルダ直下の.tif/.tiffファイル（1ファイルに複数ページ）を1ジョブずつ解析します。\n単ページの.tif（連番画像の1枚）は自動で除外されます。': 'Video: each .avi/.mp4/.mov/.mkv file directly under the parent folder is analyzed as one job (read as 8-bit).\nTIF sequence: each subfolder directly under the parent folder that contains .tif/.tiff files is analyzed as one job.\nMulti-page TIFF: each .tif/.tiff file directly under the folder (several pages in one file) is analyzed as one job.\nSingle-page .tif files (one image of a numbered sequence) are excluded automatically.',
    'TIFF フォルダ:': 'TIFF folder:',
    'マルチページ TIFF (.tif/.tiff) が入っているフォルダを選択': 'Select the folder containing multi-page TIFF (.tif/.tiff) files',
    'マルチページ TIFF が入っているフォルダを選択': 'Select the folder containing multi-page TIFF files',
    '対象フォルダに .tif/.tiff ファイルが見つかりません。': 'No .tif/.tiff files were found in the target folder.',
    'マルチページ TIFF が見つかりません（単ページ .tif {v} 件は連番シーケンスと推定し除外）。\n連番 TIF は「TIF シーケンスフォルダ」モードを使ってください。': "No multi-page TIFF was found ({v} single-page .tif files were excluded as a presumed numbered sequence).\nFor numbered TIF sequences, use the “TIF sequence folders (parent folder → one job per subfolder)” mode.",
    '、単ページ {v} 件除外': "; single-page files excluded: {v}",
    'マルチページ TIFF {v} 件検出 (解析可能 {runnable} 件、FPS は手動入力してください{extra})': "Multi-page TIFFs found: {v} ({runnable} runnable; enter FPS manually{extra})",
    # Message-box titles and guidance.
    '参照ソース未選択': 'Reference source not selected',
    '参照ソース (別ファイル/フォルダ) が未選択か無効です。\n「ソースを選択…」で指定してください。': "The reference source (separate file or folder) is not selected or is invalid.\nUse “Select source…” to select it.",
    '参照ソース (別ファイル/フォルダ) が未選択か無効です。\n「ソースを選択…」で指定するか、参照ソースを「解析と同じ」に戻してください。': "The reference source (separate file or folder) is not selected or is invalid.\nUse “Select source…” to select it, or set the reference source to “Same as input”.",
    'プレビュー失敗': 'Preview failed',
    '設定目安の計算に失敗': "Could not calculate suggested settings",
    'FPS 未設定': 'FPS not set',
    'フィルタの計算に失敗しました：\n{v}': 'Filter computation failed:\n{v}',
    '読み込み失敗': 'Load failed',
    '読込失敗': 'Load failed',
    'フレーム不足': 'Not enough frames',
    '解析可能なフレーム数が 2 未満です。範囲設定を見直してください。': 'Fewer than 2 frames are available for analysis. Review the range settings.',
    '2枚以上のフレームが必要です。': 'At least 2 frames are required.',
    '解析中にエラーが発生しました:\n{v}': 'An error occurred during analysis:\n{v}',
    '出力フレーム不足': 'No frames to export',
    '出力するフレームがありません。': 'There are no frames to export.',
    '形式エラー': 'Format error',
    "設定ファイルの形式が正しくありません。\n本ソフトウェアで保存したJSON設定ファイルを選んでください。": "The settings file has an invalid format.\nSelect a JSON settings file saved by this application.",
    "このファイルは解析プリセットではないため、読み込みませんでした。\n画像処理プリセットは［画像処理］タブの［プリセット読込…］で読み込みます。": "This file is not an analysis preset, so it was not loaded.\nLoad an image-processing preset with “Load preset…” on the “Image processing” tab.",
    "このファイルは画像処理プリセットではないため、読み込みませんでした。\n解析プリセットは［実行］タブの［プリセット読込］で読み込みます。":
        "This file is not an image-processing preset, so it was not loaded.\n"
        "Load an analysis preset with “Load preset” on the “Run” tab.",
    "［範囲・スケール］の範囲は、開いている入力に合わないため変えていません。":
        "The range in “Range / scale” was left unchanged because it does not fit the open input.",
    # Saved settings read key by key (src/gui/saved_settings.py).
    "［{field}］": "“{field}”",
    "［{group}］の［{field}］": "“{field}” in “{group}”",
    "・{label} {value} は範囲（{low}〜{high}）の外です。{used} にしました。":
        "• {label}: {value} is outside the range ({low} to {high}). Set to {used}.",
    "・{label} {value} はこの欄に入れられません。近い値の {used} にしました。":
        "• {label}: {value} cannot be entered in this field. Set to the nearest value, {used}.",
    "・{label} の値「{value}」は読めません。代わりに {used} を使います。":
        "• {label}: the value “{value}” cannot be read. {used} is used instead.",
    "・{label} の値「{value}」は解析に使えません。代わりに {used} を使います。":
        "• {label}: the value “{value}” cannot be used in the analysis. {used} is used instead.",
    "・{label} の「{value}」はこの版にない選択肢です。代わりに {used} を使います。":
        "• {label}: “{value}” is not an option in this version. {used} is used instead.",
    "・{label} の設定は読めないため、OFFにしました。":
        "• {label}: the settings cannot be read and were turned off.",
    "ほか{n}項目": "{n} more",
    "保存されていた値のうち、次の{n}項目は使えませんでした。\n項目ごとに、理由と代わりに使う値を示します。":
        "Saved values that could not be used: {n}\n"
        "Each line gives the reason and the value used instead.",
    "保存されていた設定のうち、次の{n}項目は次の解析の欄に入れられませんでした。\n表示中の結果は、解析したときの設定のまま表示します。":
        "Saved settings that could not be entered in the fields for the next analysis: {n}\n"
        "The displayed results keep the settings used when they were analyzed.",
    "保存されていた設定のうち、次の{n}項目は次の解析の欄に入れられませんでした。":
        "Saved settings that could not be entered in the fields for the next analysis: {n}",
    "解析したときの値を読めない項目があるため、代わりの値で結果を表示しています。\n表示や数値が解析時と違う場合があります。":
        "Some settings used for the analysis could not be read, so the results are shown with substitute values.\n"
        "The display and the numbers may differ from those of the original analysis.",
    "このプロジェクトの画像処理の設定を、この版では復元できません。\n結果と画像の位置がずれるおそれがあるため、読み込みを中止しました。":
        "The image-processing settings of this project cannot be restored in this version.\n"
        "Loading was canceled because the results could be misaligned with the images.",
    "［{field}］の値「{value}」を読めないため、このプリセットは読み込みませんでした。\n本ソフトウェアで保存し直したプリセットを選んでください。":
        "The value “{value}” of “{field}” cannot be read, so this preset was not loaded.\n"
        "Select a preset saved again with this application.",
    "［{field}］の「{value}」はこの版にない選択肢のため、このプリセットは読み込みませんでした。\n新しい版で保存したプリセットは、その版で読み込んでください。":
        "“{value}” is not an option of “{field}” in this version, so this preset was not loaded.\n"
        "Load a preset saved with a newer version in that version.",
    "画面にない項目「{name}」に使えない値が入っているため、この設定は読み込みませんでした。\nこの項目を消すか、本ソフトウェアで保存し直してから読み込んでください。":
        "The item “{name}” has no field on the screen and holds a value that cannot be used, so these settings were not loaded.\n"
        "Remove the item, or save the settings again with this application, and then load them.",
    "設定を確かめる途中で問題が起きたため、読み込みませんでした。\n［ヘルプ］メニューの［不具合報告・要望…］から、操作手順と表示内容を送ってください。":
        "A problem occurred while the settings were checked, so they were not loaded.\n"
        "Use “Report a bug or request a feature…” in the “Help” menu to report the steps and displayed message.",
    '警告': 'Warning',
    '{name}: 終了フレームが開始フレーム以下です。': '{name}: end frame is less than or equal to start frame.',
    '解析対象がありません。': 'There is nothing to analyze.',
    '予期しないエラー': 'Unexpected error',
    'ログ: {path}': 'Log: {path}',
    'iter_chunk_results は固定参照専用です。update_reference/adaptive_reference/fixed_reference_carryover は並列化できません。': 'iter_chunk_results requires a fixed reference; update_reference/adaptive_reference/fixed_reference_carryover cannot be parallelized.',
    # --- GUI setting for the image output folder + output style presets ---
    '画像保存先フォルダを選択': 'Select image output folder',
    '画像保存先: {path}': 'Image output folder: {path}',
    '画像保存先:': 'Image output folder:',
    '画像保存先フォルダを開きます。\n保存先はメイン画面の「出力 / 保存」で変更できます。': "Open the image output folder.\nChange the folder under “Export / save” in the main window.",
    "表示中の成分を画像保存先フォルダへ保存します。ファイル名が重複する場合は連番を付けます。": "Save the displayed component to the image output folder. A numeric suffix is added if the filename already exists.",
    '選択した複数成分を画像保存先フォルダへまとめて保存。': "Save all selected components to the image output folder at once.",
    '名前を付けて保存…': "Save as…",
    '保存先・ファイル名をダイアログで指定して保存（PDF もこちら）。': "Choose the folder and file name in a dialog, then save (use this for PDF as well).",
    '出力スタイルプリセット': 'Output style presets',
    '保存済みの出力設定一式（フォント・図サイズ・DPI 等）。選ぶと即適用。\n保存先: User_Analysis_Output の Presets（名前.plot_style.json）': "Saved sets of output settings (font, figure size, DPI, …). Selecting one applies it immediately.\nStored in the Presets folder of User_Analysis_Output (name.plot_style.json).",
    '名前を付けて保存': "Save as…",
    '上書き保存': "Save",
    '現在の出力設定一式をプリセットとして保存する。': 'Save the current output settings as a named preset.',
    '削除': 'Delete',
    '選択中のプリセットを削除する。': 'Delete the selected preset.',
    '（プリセットを選択）': '(select a preset)',
    'プリセット "{name}" を読み込めませんでした。': 'Could not load preset "{name}".',
    '出力スタイル "{name}" を適用しました': 'Applied output style "{name}"',
    '出力スタイルプリセットを保存': 'Save output style preset',
    'プリセット名（例: 論文用 / スライド用）:': 'Preset name (e.g. Paper / Slides):',
    '出力スタイルを保存しました: {path}': 'Output style saved: {path}',
    'プリセット "{name}" を削除しますか？': 'Delete preset "{name}"?',
    '削除失敗': 'Delete failed',
    'プリセット "{name}" を削除できませんでした。': 'Could not delete preset "{name}".',
    '{n} 件の PNG を出力しました。\n保存先: {path}': 'PNG files exported: {n}.\nDestination: {path}',
    # --- Free layout arrangement ---
    'レイアウトを初期値に戻す': 'Reset layout to defaults',
    # --- Axis tick step ---
    'X目盛り間隔': 'X tick step',
    'Y目盛り間隔': 'Y tick step',
    # --- Overlaying multiple subsets ---
    '選択サブセットの時系列を取得できませんでした。': 'Could not retrieve the time series of the selected subsets.',
    '{n}点を重ね描き: {coords} — {field}': 'Overlaying {n} points: {coords} — {field}',
    '観測点（行 {row}, 列 {col}）— {field}': "Pinned point (row {row}, column {col}) — {field}",
    'サブセット時系列 — {measure}': 'Subset time series — {measure}',
    'Green–Lagrangeひずみ': "Green-Lagrange strain",
    '真ひずみ（Hencky）': 'True strain (Hencky)',
    # --- Pinning a subset (red circle) ---
    'サブセット ({row},{col}) をピン留めしました — グラフはこの位置に固定。矢印キーで移動 / Ctrl+右クリックで重ね描き / Esc で解除': "Pinned point ({row},{col}) — the graph stays at this point. Move with arrow keys / Ctrl+right-click to overlay more / Esc to unpin",
    'サブセット ({row},{col}) を追加（計 {n} 個を重ね描き）。矢印キーは最後のピンを移動 / Esc で全解除': 'Added subset ({row},{col}) (subsets overlaid: {n}). Arrow keys move the last pin / Esc clears all',
    'ピン留めを解除しました（矢印キーは再生操作に戻ります）': 'Unpinned (arrow keys return to playback control)',
    # --- Startup splash ---
    '起動しています…': 'Starting…',
    'モジュールを読み込んでいます…': 'Loading modules…',
    '画面を構築しています…': 'Building the window…',
    # --- First-launch analysis sample (samples/SHINARI-Logo-2D.dicproj) ---
    'サンプルの解析設定を初期値に戻しました。':
        "Analysis settings from the sample were reset to the defaults.",
    'ドロップで読み込み: {name}。サンプルの解析設定を初期値に戻しました。':
        "Loaded via drop: {name}. Analysis settings from the sample were reset to the defaults.",
    '現在の解析設定は同梱サンプル用です。\n［シングル解析］タブで自分の入力を開くか、［ファイルから読込...］で設定を選んでから実行してください。':
        "The current analysis settings are for the bundled sample.\nOpen your own input on the “Single analysis” tab, or choose settings with “Load from file…”, then run again.",
    '保存先を開く': "Open folder",
    '保存しました': 'Saved',
    'フォルダを開く': "Open folder",
    'サブセット別 CSV(&E)': "P&er-subset CSV",
    'SHINARI Blue Glow（発光・青系）': 'SHINARI Blue Glow',
    ' (u={umm:+.4g} v={vmm:+.4g} mm)': ' (u={umm:+.4g} v={vmm:+.4g} mm)',
    '観測点（行{row}, 列{col}） 位置({gx:.1f}, {gy:.1f}) px | U={u:+.3f}, V={v:+.3f} px{mm}{field} | 相関={corr:.3f}': "Point (row {row}, column {col}) at ({gx:.1f}, {gy:.1f}) px | U={u:+.3f}, V={v:+.3f} px{mm}{field} | correlation={corr:.3f}",
    ' | {label}={value:+.5g}': ' | {label}={value:+.5g}',
    ' | 採用サブセット={size}×{size}px': " | subset used={size}×{size} px",
    '実行': 'Run',
    '実行中': 'Running',
    '実行中 (0/{v} 完了)...': "Running (0/{v} complete)…",
    '対象フォルダに動画ファイルが見つかりません。': 'No video files found in the target folder.',
    '待機': 'Waiting',
    '待機中': 'Waiting',
    '情報': 'Information',
    '操作方法やパラメータの意味はこちらから確認できます。': "Learn how to use the app and what each parameter means.",
    '最適化': 'Optimization',
    '未対応の入力: {_path}': 'Unsupported input: {_path}',
    '末尾まで': 'To end',
    '末尾フレームへ (End)': 'Go to last frame (End)',
    '無効': 'Disabled',
    '状態': "Status",
    '確認': 'Confirm',
    '移動下限 [px]:': "Displacement threshold [px]:",
    '移動平均': 'Moving average',
    '簡易マニュアル': "Quick manual",
    '簡易マニュアル(&Q)…': "&Quick manual…",
    '終了(&Q)': "&Quit",
    '終了フレーム': 'End frame',
    '結果がありません。解析を実行してください。': "No results. Run the analysis first.",
    '総フレーム': 'Total frames',
    '相関: このmuDIC解析結果には点ごとの相関値がありません': 'Correlation: this muDIC result contains no pointwise correlation values.',
    '相関: 有効な値がありません': 'Correlation: no valid values',
    'ステータス: ⚠ 計算中にパラメータが変更されました — 再計算が必要': 'Status: ⚠ Parameters changed during calculation — recalculation required',
    '自動': 'Auto',
    '表示:': 'Display:',
    '補間方法:': "Method:",
    '親フォルダ:': 'Parent folder:',
    '親フォルダを選択 (TIF サブフォルダが並んでいる)': 'Select parent folder (containing TIF subfolders)',
    '親フォルダを選択 (直下に .tif/.tiff を含むサブフォルダが並んでいる)': 'Select parent folder (containing subfolders with .tif/.tiff files directly inside)',
    '親フォルダ直下に TIF を含むサブフォルダが見つかりません。': "No subfolders containing TIF files were found directly under the parent folder.",
    '解析や最適化の実行中はプロジェクトを読み込めません。': 'Cannot load a project while an analysis or optimization is running.',
    '解析を停止しました。': 'Analysis stopped.',
    '解析パラメータのみ JSON で保存（条件の使い回し用）': "Save only the analysis parameters as JSON for reuse.",
    '解析フレームを読み込めませんでした。': "Could not load the analysis frame.",
    '解析停止': 'Stop analysis',
    '解析結果がありません。先に DIC 解析を実行してください。': "No analysis results are available. Run a DIC analysis first.",
    '解析開始': 'Start analysis',
    '解析ワーカーを起動中…': 'Starting analysis workers…',
    '計算用のプロセスを起動中（{i}/{n}）': 'Starting compute processes ({i}/{n})',
    '最初のフレームを計算中…': 'Computing the first frame…',
    # AnalysisThread.status messages shown while a calculation is in progress.
    '静的パターンを推定中…': 'Estimating static pattern…',
    '参照フレームを構築中…': "Building reference image…",
    'ワーカーを終了中…': 'Shutting down workers…',
    'ゴースト領域を修復中… {i}/{total}': "Repairing static-artifact regions… {i}/{total}",
    '言語 / Language': '言語 / Language',
    '言語設定を変更しました。今すぐ再起動しますか？': 'Language changed. Restart now to apply it?',
    '計算式:': 'Formula:',
    '設定(&S)': "&Settings",
    '詳細マニュアル': "Detailed manual",
    '詳細マニュアル(&M)…': "Detailed &manual…",
    '読み込み不可': 'Cannot load',
    '速度:': 'Speed:',
    '適用範囲:': 'Apply to:',
    '選択...': 'Choose…',
    '開始フレーム': 'Start frame',
    '（オーバーレイ無効）': '(overlay disabled)',

    # --- Theme (color set) switching ---
    'テーマ': 'Theme',
    'テーマを変更しました。今すぐ再起動しますか？': 'Theme changed. Restart now?',
    'ダークブルー（標準）': "Dark blue (default)",
    'ライト': 'Light',

    # --- Integrated image-processing tab and end-to-end pipeline ---
    'ソースが見つかりません: {path}': 'Source not found: {path}',
    '有効な処理ステップがありません。': 'No enabled processing steps.',
    'キャッシュを再利用しました。': 'Reused cached result.',
    '入力を読み込み中…': 'Loading input…',
    '読み込み失敗: {msg}': 'Load failed: {msg}',
    '画像処理を準備中…': "Preparing image preprocessing…",
    '画像処理を書き出し中…': 'Writing processed images…',
    'キャンセルされました（部分出力は破棄）。': "Canceled (partial output discarded).",
    '出力フォルダの確定に失敗: {msg}': 'Failed to finalize output folder: {msg}',
    '処理済み画像の出力先を作成できません。\n入力と同じ場所への書込み権限、空き容量、パスの長さを確認してください。': "The folder for processed images could not be created.\nCheck write permission for the input's folder, free space, and the path length.",
    '{n} フレームを処理しました。': 'Frames processed: {n}.',
    '解析前に画像処理を実行': 'Process images first',
    '処理パイプライン': 'Processing pipeline',
    'プリセット読込…': 'Load preset…',
    '保存…': 'Save…',
    '保存済み ▾': 'Saved ▾',
    '画像が2枚のため、全画像確認で動きの傾向を判定できません。3枚以上の画像で比較してください。':
        'The full-recording check needs at least three images to assess the motion pattern. Select three or more images.',
    '動きのある画像の組で変形の種類を特定できず、サブセットを推奨できませんでした。':
        'The deformation type could not be identified in moving image pairs, so no subset is recommended.',
    '一覧から保存済みの画像処理設定を選んで読み込みます。':
        'Select and load saved image-processing settings from the list.',
    '画像処理画面': 'Image processing window',
    '画像処理画面を起動…': "Open image processing window…",
    '未実行': 'Not run',
    '(プリセットなし)': '(no presets)',
    'プリセット読込エラー': 'Preset load error',
    'プリセット読込: {name}': 'Preset loaded: {name}',
    '画像処理プリセットを読込': "Load image-processing preset",
    '画像処理プリセットを保存': "Save image-processing preset",
    'プリセット保存エラー': 'Preset save error',
    'プリセット保存: {name}': 'Preset saved: {name}',
    '画像処理': 'Image processing',
    '画像処理画面の編集内容を反映しました。': "Applied the edits made in the image-processing window.",
    "範囲（ROI）の選択": "Area (ROI) selection",
    "範囲（ROI）のドラッグ選択は画像処理画面で行います。\n画像処理画面を起動しますか？": "Drag to select an area (ROI) in the image-processing window.\nOpen the image-processing window?",
    '「解析前に画像処理を実行」が ON ですが、有効な処理ステップがありません。\n'
    '画像処理タブでステップを追加するか、チェックを OFF にしてください。':
        "“Process images first” is on, but no processing step is enabled.\nAdd a step on the “Image processing” tab, or turn off “Process images first”.",
    'この入力は画像処理済みのフォルダで、元の入力を使えません。\n［解析前に画像処理を実行］をOFFにするか、元の入力を開いてから実行してください。':
        "This input is a folder of processed images, and its original input cannot be used.\nTurn off “Process images first”, or open the original input before running.",
    '参照ソースは画像処理済みのフォルダで、元の入力を使えません。\n［解析前に画像処理を実行］をOFFにするか、元の参照ソースを選び直してから実行してください。':
        "The reference source is a folder of processed images, and its original input cannot be used.\nTurn off “Process images first”, or select the original reference source again before running.",
    '{name} は画像処理済みのフォルダで、元の入力を使えません。\n［解析前に画像処理を実行］をOFFにするか、元の入力を指定してから実行してください。':
        "{name} is a folder of processed images, and its original input cannot be used.\nTurn off “Process images first”, or specify the original input before running.",
    # The processed folder's images do not match its recorded output inventory
    # (an incomplete copy) or cannot be verified (no inventory recorded).
    'この入力は画像処理済みのフォルダで、記録された画像と一致しないか、照合できません。\n元の入力を開くか、フォルダを完全にコピーし直してから実行してください。':
        'This input is a folder of processed images that does not match its recorded images or cannot be verified against them.\nOpen the original input, or copy the folder again completely before running.',
    '参照ソースは画像処理済みのフォルダで、記録された画像と一致しないか、照合できません。\n元の参照ソースを選び直すか、フォルダを完全にコピーし直してから実行してください。':
        'The reference source is a folder of processed images that does not match its recorded images or cannot be verified against them.\nSelect the original reference source again, or copy the folder again completely before running.',
    '{name} は画像処理済みのフォルダで、記録された画像と一致しないか、照合できません。\n元の入力を指定するか、フォルダを完全にコピーし直してから実行してください。':
        '{name} is a folder of processed images that does not match its recorded images or cannot be verified against them.\nSpecify the original input, or copy the folder again completely before running.',
    # The image-processing window opens without an input for such a folder.
    'この入力は画像処理済みのフォルダで、元の入力を使えません。\n画像処理画面には入力を渡しませんでした。設定を確かめるには、画像処理画面で元の入力を開いてください。':
        'This input is a folder of processed images, and its original input cannot be used.\nNo input was passed to the image-processing window. To check the settings, open the original input in that window.',
    '画像処理中…': 'Processing images…',
    '画像処理をキャンセルしました。': "Image processing canceled.",
    '画像処理エラー': 'Image processing error',
    '処理済み: {path}（{n} フレーム）': 'Processed: {path} ({n} frames)',
    '処理済みフォルダのフレーム数が 2 未満です。範囲設定を見直してください。':
        "The processed-image folder has fewer than 2 frames. Review the range settings.",
    '入力を処理済みフォルダに切替: {name}': 'Switched input to the processed folder: {name}',
    "画像処理の保存で、元の値に戻せない画素が {n} 個ありました。":
        "Pixels in the saved processed images that cannot be restored to the original values: {n}",

    # Image-processing pipeline controls.
    '追加:': 'Add:',
    # step_panel.py: StepEditor common
    'このステップを削除': 'Remove this step',
    # step_panel.py: I0CorrectionEditor
    '背景画像:': "Flat-field image (I0):",
    '背景画像を選択': "Select flat-field image",
    "16 bit整数で保存": "Save as 16-bit integers",
    "処理後の画像を、32 bit浮動小数点ではなく16 bit整数の圧縮TIFFで保存します。\n"
    "保存値 ÷ 倍率 ＝ 背景との比。ファイルが小さくなり、解析の値の差は丸めの分だけです。":
        "Save the processed images as compressed 16-bit integer TIFFs instead of 32-bit floating point.\n"
        "Stored value ÷ scale = ratio to the flat-field image. Files are smaller; analysis values differ only by rounding.",
    # Why “Save as 16-bit integers” cannot be used, one line under the checkbox.
    "［{step}］と一緒には使えません": "Cannot be used together with “{step}”",
    "グレースケールの整数の画像のときだけ使えます": "Available only for grayscale integer images",
    "［I0 補正］が 1 つのときだけ使えます": "Only with one “Flat-field correction (I/I0)”",
    "背景画像の値が大きすぎます": "The flat-field image values are too large",
    "背景画像に正の値がありません": "The flat-field image has no positive value",
    # step_panel.py: OutlierRemovalEditor
    '閾値:': 'Threshold:',
    '対象:': 'Target:',
    # Display names for the step-add selector; keys match _STEP_ADD_LABELS.
    'I0 補正': "Flat-field correction (I/I0)",
    "固定パターン除去": "Fixed-pattern removal",
    '外れ値除去': 'Outlier removal',
    '時間方向平均': 'Time average',
    'ガウシアンブラー': 'Gaussian blur',
    # step_panel.py: LogTransformEditor
    '対数変換 (Beer-Lambert)': 'Log transform (Beer-Lambert)',
    # step_panel.py: FixedPatternRemovalEditor
    '除去モード:': 'Mode:',
    "時間方向の中央値を求めるため、系列全体から等間隔に抽出する画像数です。\n自動検出と差し引きで使い、抽出枚数に応じてメモリを使用します。": "Number of frames sampled at equal intervals across the series to estimate the temporal median.\nUsed by “Auto-detect” and “Subtract”; memory use depends on the sampled frame count.",
    # step_panel.py: CLAHEEditor
    'タイル分割数:': 'Tile grid size:',

    # Image-processing preview progress.
    'プレビュー再計算中…': 'Recomputing preview…',
    # main_window.py: Export thread errors / progress
    '画像を書き出し中…': 'Writing images…',
    # main_window.py: toolbar
    'メイン': 'Main',
    '画像処理 — プレビューと調整': "Image processing — preview and adjustment",
    '画像処理 — {name}': "Image processing — {name}",
    '読込: {path}（{frames}枚、{width}×{height} px）':
        'Loaded: {path} (frames: {frames}, {width}×{height} px)',
    'ファイルを開く…': "Open file…",
    'フォルダを開く…': "Open folder…",
    'プリセットを読み込む…': "Load preset…",
    'プリセットを保存…': "Save preset…",
    '書き出し ▾': 'Export ▾',
    'TIFF（単一ファイル）を書き出す…': 'Export TIFF (single file)…',
    'TIFFフォルダを書き出す…': "Export TIFF folder…",
    '8-bit AVIを書き出す…': 'Export 8-bit AVI…',
    'TIFFとAVIを書き出す…': "Export TIFF and AVI…",
    '一括処理…': 'Batch…',
    '書き出し': 'Export',
    '書き出し中…': 'Exporting…',
    '原画': "Original",
    '処理後': "Processed",
    'フレーム': 'Frame',
    '1枚のTIFF画像、マルチページTIFF、AVI、MP4などの単一ファイルを開きます。':
        "Open a single file, such as a single-page or multi-page TIFF, AVI, or MP4.",
    "TIFF画像（.tif / .tiff）のフォルダを開きます。\n画像は必要に応じて1枚ずつ読み込みます。": "Open a folder of TIFF images (.tif / .tiff).\nImages are read individually as needed.",
    "画像を1つのBigTIFFファイルに保存します。\n1枚ずつ保存する場合は［TIFFフォルダを書き出す］を選んでください。": "Save the images as a single BigTIFF file.\nTo save individual frames, select “Export TIFF folder”.",
    "TIFFを1枚ずつ保存します。\nファイル名: Img000000.tif, Img000001.tif, ...\n［固定スケール16 bit OD保存］では元のファイル名か frame_000001.tif, ...": "Save each frame as a TIFF.\nFile names: Img000000.tif, Img000001.tif, …\nWith “Fixed 16-bit OD encoding”: source file names or frame_000001.tif, …",
    'TIFF（単一ファイル）と8-bit AVIを同時出力':
        "Export a TIFF (single file) and an 8-bit AVI at the same time.",
    # Image-processing export menu.
    "処理結果を TIFF / AVI として書き出します。\n"
    "TIFF の値は32 bit浮動小数点です（［I0 補正］の［16 bit整数で保存］をONにすると16 bit整数）。":
        "Export the processed images as TIFF or AVI.\n"
        "TIFF values are 32-bit floating point (16-bit integers when “Save as 16-bit integers” is on in “Flat-field correction (I/I0)”).",
    '現在の画像処理を、複数のTIFFフォルダへまとめて適用します。':
        "Apply the current image preprocessing to several TIFF folders at once.",
    # main_window.py: file open
    'TIFF シーケンスフォルダを選択 (例: Img000001.tif 〜)':
        "Select a TIFF sequence folder (e.g. Img000001.tif, Img000002.tif, …)",
    '読み込みエラー': 'Load error',
    # main_window.py: ROI selection
    "処理後ビューで矩形をドラッグし、測定範囲（ROI）を選択してください。": "Drag a rectangle in the “Processed” view to select the measurement region (ROI).",
    "処理後ビューで矩形をドラッグし、固定パターンの測定範囲を選択してください。": "Drag a rectangle in the “Processed” view to select the measurement region for the fixed pattern.",
    # main_window.py: Export
    '先に画像を読み込んでください。': "Load an image first.",
    'TIFF として保存': 'Save as TIFF',
    '8-bit AVI として保存': 'Save as 8-bit AVI',
    '書き出し完了: {wrote}': 'Export complete: {wrote}',
    '書き出し完了': 'Export complete',
    '出力: {wrote}': 'Output: {wrote}',
    # Export completion with “Save as 16-bit integers”.
    "保存形式: 16 bit整数（保存値 ÷ {scale} ＝ 背景との比。背景: {bg_name}）":
        "Format: 16-bit integers (stored value ÷ {scale} = ratio to the flat-field image; flat-field image: {bg_name})",
    "元の値に戻せない画素: 背景が 0 以下か有限の数でない {b} 個／枚、上限 65535 に収めた {n} 個（{frames} 枚）":
        "Pixels that cannot be restored to the original values: {b} per frame where the flat-field value is 0 or less or not finite, {n} clipped at 65535 (frames: {frames})",
    "元の値に戻せない画素: 背景が 0 以下か有限の数でない {b} 個／枚":
        "Pixels that cannot be restored to the original values: {b} per frame where the flat-field value is 0 or less or not finite",
    "元の値に戻せない画素: 上限 65535 に収めた {n} 個（{frames} 枚）":
        "Pixels that cannot be restored to the original values: {n} clipped at 65535 (frames: {frames})",
    '書き出し失敗': 'Export failed',
    '書き出し中断': "Export canceled",
    # main_window.py: Batch
    'パイプラインが空です。先にステップを設定してください。':
        "The pipeline is empty. Add processing steps first.",

    # batch_dialog.py: user-facing batch controls
    '画像処理の一括適用': "Batch image preprocessing",
    'メイン画面の現在の設定': 'Current settings from the main window',
    '入力を検索': "Find inputs",
    '処理を中止': 'Cancel',
    '全体: %v/%m 件': 'Overall: %v/%m items',
    '画像: %v/%m': 'Images: %v/%m',
    '対象': 'Item',
    '画像数': 'Images',
    '経過時間': 'Elapsed',
    '出力先': 'Output',
    '— 保存済みの設定を選択 —': '— Select saved settings —',
    '保存済みの設定:': 'Saved settings:',
    '保存済みの画像処理設定を読み込みます。':
        'Load saved image-processing settings.',
    '現在の設定に戻す': "Restore current settings",
    '設定の読込に失敗': "Failed to load settings",
    '保存済みの設定: {name}': 'Saved settings: {name}',
    '保存済みの設定を読み込みました: {name}': 'Loaded saved settings: {name}',
    '画像処理設定を開く': "Open image-processing settings",
    '設定ファイル: {path}': 'Settings file: {path}',
    '設定ファイルを読み込みました: {path}': 'Loaded settings file: {path}',
    'メイン画面の現在の設定へ戻しました。':
        'Restored the current settings from the main window.',
    '親フォルダ直下': 'Direct subfolders',
    '3階層フォルダ': 'Three-level folders',
    "親フォルダ直下: 直下にある各TIFFフォルダを個別に処理します。\n3階層フォルダ: 第1階層/第2階層/tif を探します（tif は固定名）。": "Direct subfolders: process each TIFF folder directly below the parent.\nThree-level folders: search level-1/level-2/tif (the final folder must be named tif).",
    '下位フォルダもすべて検索': "Search all subfolders",
    '有効: 下位にあるTIFFフォルダも検索します。\n'
    '無効: 直下のフォルダだけを検索します。':
        'Enabled: also search for TIFF folders at lower levels.\n'
        'Disabled: search only folders directly below the parent.',
    '例: _tif（空欄ならすべて）': 'e.g. _tif (blank for all)',
    'フォルダ名にこの文字列を含む対象だけ処理します。\n'
    '空欄なら、見つかったすべてのTIFFフォルダを処理します。':
        'Process only items whose folder name contains this text.\n'
        'If blank, process every TIFF folder found.',
    '例: caseA, caseB（空欄ならすべて）':
        'e.g. caseA, caseB (blank for all)',
    '3階層フォルダの第1階層名を、カンマ区切りで指定します。\n'
    '親フォルダ直下を選んだ場合は使用しません。':
        "Enter the level-1 folder names, separated by commas.\nThis is not used when “Direct subfolders” is selected.",
    '例: run_（空欄ならすべて）': 'e.g. run_ (blank for all)',
    '3階層フォルダの第2階層名に含まれる文字列で絞り込みます。\n'
    '親フォルダ直下を選んだ場合は使用しません。':
        "Filter by text contained in level-2 folder names.\nThis is not used when “Direct subfolders” is selected.",
    'TIFF（単一ファイル）': 'TIFF (single file)',
    "全画像を1つのファイルにまとめて保存します。\n画像ごとに確認・再処理したい場合は、連番ファイルを選んでください。": "Store all frames in one TIFF file.\nChoose numbered files to inspect or reprocess individual frames.",
    '外部TIFF出力先:': 'External TIFF output:',
    'TIFF（連番ファイル・画像相関解析向け）':
        "TIFF (numbered files, for DIC analysis)",
    "1画像につき1つのTIFFファイルを保存します。\n［親フォルダ直下］で利用でき、出力先は上の欄と共通です。": "Write one TIFF file per frame.\nAvailable for “Direct subfolders”; uses the output folder specified above.",
    # “Save as 16-bit integers” in the batch summary, log and completion.
    "I0 補正（16 bit整数で保存）": "Flat-field correction (I/I0), with “Save as 16-bit integers”",
    "16 bit整数（倍率 {scale}）": "16-bit integers (scale {scale})",
    "16 bit整数（倍率 {scale}）、戻せない画素 {n} 個":
        "16-bit integers (scale {scale}); pixels that cannot be restored: {n}",
    "元の値に戻せない画素があった系列: {k} 件":
        "Series with pixels that cannot be restored to the original values: {k}",
    '8-bit AVI（確認用）': '8-bit AVI (for review)',
    '見た目を確認するための動画です。解析入力には使いません。':
        'This video is for visual review and is not used as analysis input.',
    '確認用動画の再生速度 [枚/秒]:': 'Review-video playback rate [images/s]:',
    '出力する確認用動画の再生速度です。元画像の撮影速度は自動取得しません。':
        "Playback rate of the exported review video. The source frame rate is not detected automatically.",
    '同時処理数:': "Concurrent jobs:",
    '局所コントラスト調整': 'Local contrast',
    'その他の画像処理': "Other image preprocessing",
    '— {name}（無効）': '— {name} (disabled)',
    '画像処理は設定されていません。': "No image preprocessing is configured.",
    "各TIFFフォルダを、同じ画像処理設定で処理します。": "Process each TIFF folder with the same image-processing settings.",
    "第1階層/第2階層/tif から探します（末尾のフォルダ名は tif）。": "Search level-1/level-2/tif (the final folder must be named tif).",
    '出力形式を少なくとも1つ選択してください。':
        'Select at least one output format.',
    'このフォルダ構成では「外部TIFF出力先」を指定してください。':
        "Specify “External TIFF output” for this folder layout.",
    '3階層フォルダでは、連番TIFFフォルダへ出力できません。\n'
    '連番ファイルのチェックを外すか、親フォルダ直下へ切り替えてください。':
        "Numbered TIFF output is not available with “Three-level folders”.\nClear the numbered-files checkbox, or switch to “Direct subfolders”.",
    '入力の検索に失敗': "Input search failed",
    '処理対象を{count}件見つけました。': 'Items to process: {count}.',
    '一括処理を実行': "Run batch processing",
    '条件に合う処理対象が見つかりません。':
        'No items matching the conditions were found.',
    '設定変更を反映し、処理対象を再検索しました: {old}件 → {new}件':
        'Applied the changed settings and searched again (items: {old} → {new})',
    "最大{workers}件を同時処理中…": "Processing up to {workers} series concurrently…",
    '全体: %v/%m 件（同時処理中）':
        'Overall: %v/%m items (concurrent processing)',
    '一括処理を開始します: {tasks}件（同時処理数 {workers}）':
        "Starting batch processing (items: {tasks}, concurrent jobs: {workers})",
    '同時処理: {done}/{total}件完了':
        'Concurrent processing: {done}/{total} complete',
    'スキップ': 'Skipped',
    "局所コントラスト調整の輝度範囲を測定": "Measuring the intensity range for local contrast adjustment",
    '前処理の測定': 'Preprocessing measurement',
    '{label}: %v/%m': '{label}: %v/%m',
    '完了: 成功 {ok}件、スキップ {skipped}件、失敗 {failed}件、中止 {cancelled}件':
        "Complete: {ok} succeeded, {skipped} skipped, {failed} failed, {cancelled} canceled",
    '一括処理に失敗しました: {message}': 'Batch processing failed: {message}',
    '一括処理に失敗': "Batch processing failed",
    '一括処理を実行中': "Batch processing in progress",
    '中止を受け付けました。処理の停止を待っています。':
        'Cancellation requested. Waiting for processing to stop.',
    '中断処理中です。処理が停止してから、もう一度閉じてください。':
        "Cancellation is in progress. Close the window again after processing stops.",
    '開始 {current}/{total}: {name}': "Starting {current}/{total}: {name}",
    "{name}: {status}（{elapsed:.1f}秒、{frames}枚）{message}": "{name}: {status} ({elapsed:.1f} s, frames: {frames}) {message}",
    '{tasks}件を、最大{workers}件ずつ同時に処理します。':
        'Processing {tasks} items, up to {workers} at a time.',

    # batch_dialog.py: dialog title / preset box
    '使用する設定': 'Settings to use',
    '現在:': 'Current:',
    'ファイルから読込…': 'Load from file…',
    # batch_dialog.py: input
    '入力レイアウト:': 'Input layout:',
    '入力ルート:': 'Input root:',
    # batch_dialog.py: filter
    'フォルダ絞り込み（任意）': 'Folder filter (optional)',
    'フォルダ名に含む:': 'Folder name contains:',
    '第1階層フォルダ (カンマ区切り):': "Level-1 folders (comma-separated):",
    '第2階層フォルダ名に含む:': 'Level-2 folder name contains:',
    # batch_dialog.py: output
    '出力先と形式': 'Output destination and format',
    "3階層では空欄可（各画像系列フォルダへ保存）": "Optional for three-level folders (if blank, saved in each image-series folder)",
    '既存出力を上書き': 'Overwrite existing output',
    'ログ:': 'Log:',
    '空欄なら出力しない': 'If blank, no log is written',
    # batch_dialog.py: pipeline summary
    '適用する画像処理': 'Image processing to apply',
    # batch_dialog.py: browse button
    '入力ルートを選択': 'Select input root',
    'TIFF 出力ディレクトリを選択': "Select TIFF output folder",
    'ログファイル': 'Log file',
    'ログファイル (*.log)': 'Log files (*.log)',
    # batch_dialog.py: scan / run
    '入力ルートを指定してください。': "Specify the input root.",
    'フォルダが見つかりません: {root}': 'Folder not found: {root}',
    # Batch measurement progress, before individual frames are processed.
    '測定中…': 'Measuring…',
    '固定パターン測定': 'Fixed-pattern measurement',
    "固定パターン除去の準備": "Preparing fixed-pattern removal",
    # batch_dialog.py: close confirmation
    '一括処理を中断して閉じますか？': 'Cancel batch processing and close?',
    '中断中': "Canceling",

    # Optimizer result graphs.
    '閉じる': 'Close',


    # Integrated image-preprocessing controls
    "解析前の画像処理": "Image preprocessing",
    "画像前処理モジュールを読み込めません。":
        "Cannot load the image preprocessing module.",
    "画像前処理モジュールを読み込めないため、画像処理機能は無効です。\n{msg}":
        "Image processing is disabled because the preprocessing module could not be loaded.\n{msg}",
    # src/gui/app_window.py: optimizer tab (validation-loss / resolution-proxy workflow)
    '準備・評価中…': 'Preparing and evaluating…',
    '解析・最適化などの処理中はプリセットを読み込めません。完了または停止後に再度実行してください。': 'A preset cannot be loaded while analysis, optimization, or another task is running. Try again after it finishes or is stopped.',
    '処理中': 'Processing',
    '最適化結果の実行条件が変わったため、古い候補は無効になりました。再度最適化を実行してください。': "The optimization conditions have changed, so the previous candidates are no longer valid. Run the optimization again.",
    '最適化の終了処理中です。完了後に再実行してください。': "The optimization is still finishing. Run it again once it is done.",
    # Closing the main window while a task is running.
    '解析・最適化・一括解析のいずれかが実行中です。停止して終了しますか？': 'Analysis, optimization, or batch analysis is running. Stop it and exit?',
    'DIC解析の停止を待っています。もう一度閉じてください。': "Waiting for DIC analysis to stop. Close the window again afterward.",
    '画像処理の停止を待っています。もう一度閉じてください。': "Waiting for image preprocessing to stop. Close the window again afterward.",
    '最適化の停止を待っています。もう一度閉じてください。': "Waiting for optimization to stop. Close the window again afterward.",
    '一括解析の停止を待っています。もう一度閉じてください。': "Waiting for batch analysis to stop. Close the window again afterward.",
    # Known-deformation case label and fallback status.
    '局所変形': "Local deformation",
    '不明': 'Unknown',
    # Subset search and full-recording analysis.
    'サブセット比較で比べるサブセットサイズの間隔です。偶数になった候補は、中心画素を持つよう次の奇数へそろえます。': "Spacing between the subset sizes compared in the subset comparison. An even candidate is moved to the next odd size so that the subset has a center pixel.",
    'サブセットサイズ [px]': 'Subset size [px]',

    # 全画像解析の再開と結果表示
    '再開の安全確認が完了し、保存済みの {pairs} 画像組（{chunks}区間）を再利用しました。':
        'Resume safety checks passed. Saved image pairs were reused (pairs: {pairs}, chunks: {chunks}).',
    '最適化を停止しました。途中結果は推奨していません。完了済みの {pairs} 画像組（{chunks}区間）は、入力画像と設定が同じ場合だけ次回に再利用します。':
        'Optimization stopped. No recommendation is made from partial results. The completed image pairs will be reused next time only when the input images and settings are identical (pairs: {pairs}, chunks: {chunks}).',
    '最適化を停止しました。再利用できる途中結果はまだ保存されていません。': 'Optimization stopped. No reusable intermediate results have been saved yet.',
    '結果レポート': 'Results report',
    '現在の入力系列': 'Current input sequence',
    'HTMLレポートを保存…': 'Save HTML report…',
    'JSONを保存…': 'Save JSON…',
    'HTMLレポートを保存': 'Save HTML report',
    'JSONを保存': 'Save JSON',
    '保存エラー': 'Save error',
    '再開記録の保存先（アプリのフォルダ内の output フォルダ）の経路にリンクまたはジャンクションが含まれているため、最適化を開始しませんでした。リンクを外し、通常のフォルダにしてください。':
        "Optimization was not started because the path to the checkpoint folder (the output folder inside the application folder) contains a link or junction. Remove the link and use an ordinary folder.",
    # Position-estimation and spatial-processing comparison status.
    '現在の入力、フレーム範囲、ROIを確認できません。':
        'The current input, frame range, or ROI cannot be verified.',
    '名称なし候補': 'Unnamed candidate',
    '小数画素の一様移動': "Uniform subpixel translation",
    '短波長の滑らかな変形': 'Smooth short-wavelength deformation',
    '中波長の滑らかな変形': 'Smooth medium-wavelength deformation',
    '一様移動': 'Uniform translation',
    '波状変形': "Sinusoidal deformation",
    '生成した既知変形': 'Generated known deformation',
    'なし': "Off",
    '停止要求を受け付けました。現在の計算単位が終わるまで待っています。':
        "Stop requested. Waiting for the current calculation step to finish.",
    '比較を開始しませんでした。':
        'The comparison was not started.',
    '現在の入力がありません。': 'There is no current input.',
    '既知変位・既知ひずみとの比較を実行中です。':
        'Comparing against known displacement and strain.',
    'muDICのB-spline制御点数は、X・Yとも次数+1以上が必要です。':
        "muDIC requires at least (B-spline degree + 1) control points in both X and Y.",
    'muDICが現在のフレームで収束しませんでした。':
        'muDIC failed to converge for the current frame.',
    'muDICの変形メッシュが不正になりました。\n解析範囲またはフレーム範囲を見直してください。':
        "The deformed muDIC mesh became invalid.\nReview the ROI or frame range.",
    'muDICのメッシュの制御点が画像範囲を外れました。\n画像内に収まる解析範囲またはフレーム範囲を選んでください。':
        "A muDIC mesh control point moved outside the image.\nChoose an ROI or frame range that keeps the mesh within the image.",
    'muDICの変形メッシュと画像の対応を計算できませんでした。\n解析範囲またはフレーム間隔を見直してください。':
        "muDIC could not map the deformed mesh to the image.\nReview the ROI or frame interval.",
    'muDICの解析画像と参照画像のサイズが一致しません。':
        "For muDIC, the analysis frame and the reference image have different dimensions.",

    # Position-estimation and spatial-processing comparison.
    '長波長の滑らかな変形': 'Smooth long-wavelength deformation',
    '狭い局所変形': 'Narrow local deformation',
    '中程度の広がりを持つ局所変形':
        "Medium-width local deformation",
    '広い局所変形': 'Broad local deformation',
    '空間処理': 'Spatial processing',

    # 位置・空間処理の比較設定
    '解析モードを切り替えられません': "Cannot change the analysis mode",
    '研究モードの「{work}」が実行中または終了処理中です。処理を停止して終了を確認するか、完了してから標準解析へ切り替えてください。':
        "The Lab Mode task “{work}” is running or finishing. Stop it and check that it has ended, or wait for it to finish, before switching to Standard Mode.",
    '研究モードの処理が終了するまで、標準解析への切替を保留しました。':
        "Switching to Standard Mode was deferred until the Lab Mode process finishes.",

    '別ソースの参照画像を同じ設定で前処理中…':
        "Preprocessing the separate reference source with the same settings…",
    # Saved comparison results and analysis-setting selection.
    '保存済みのサブセット比較を表示しています。現在の入力画像との一致は確認せず、解析設定にも反映しません。':
        'Displaying a saved subset comparison. It has not been checked against the current input images and will not change the analysis settings.',
    "サブセットの候補を実画像で比較します。固定参照・ガウス補間を使い、逐次初期値更新やIC-GNの形状関数は比較しません。": "Compare subset sizes on the actual images using a fixed reference and a Gaussian fit. The comparison does not test the incremental initial guess or IC-GN shape functions.",
    '位置・空間処理の比較': "Subpixel and spatial processing comparison",
    'サブセット比較を完了すると開始できます。':
        "Available once the subset comparison is complete.",
    '位置・空間処理を比較…': 'Start comparison…',
    '比較結果を見る': 'View comparison results',
    'サブセット比較の完了待ち': 'Waiting for subset comparison',
    '位置・空間処理の比較は研究モードでだけ実行できます。設定メニューの解析モードを研究モードへ切り替えてください。':
        "The subpixel and spatial processing comparison is available only in Lab Mode. Change Analysis mode in Settings to Lab Mode.",
    '位置・空間処理を比較中、または終了処理中です。':
        "The subpixel and spatial processing comparison is running or finishing.",
    'サブセット比較の終了処理が完了していません。':
        'The subset comparison is still finishing.',
    '先にサブセットを比較してください。': 'Compare subset sizes first.',
    'このサブセット比較は表示専用です。次の比較へ進むには、現在の条件で比較し直してください。':
        'This subset comparison is for viewing only. Run it again with the current settings to start the next comparison.',
    'サブセットを推奨できませんでした。結果グラフを確認してください。':
        'No subset size could be recommended. Check the results graph.',
    'サブセット比較が正しく完了していません。':
        'The subset comparison did not complete correctly.',
    '入力内容を照合できない古い結果です。現在の入力でサブセットを比較し直してください。':
        'This older result cannot be matched to the input. Run the subset comparison again with the current input.',
    'サブセットを比較した入力画像が読み込まれていません。':
        'The images used for the subset comparison are not loaded.',
    'サブセットを比較した入力ファイルと現在の入力が一致しません。':
        'The current input file does not match the subset comparison.',
    'サブセットを比較した入力形式と現在の入力形式が一致しません。':
        'The current input format does not match the subset comparison.',
    'サブセットを比較した画像範囲と現在の画像範囲が一致しません。':
        'The current image range does not match the subset comparison.',
    'サブセットを比較したROIと現在のROIが一致しません。':
        'The current ROI does not match the subset comparison.',
    '位置・空間処理を比較中です。':
        "Comparing subpixel and spatial processing.",
    '実画像で観測した移動量相当の一様移動':
        'Uniform translation matching the displacement observed in the real images',
    '位置・空間処理を比較しますか？':
        "Compare subpixel and spatial processing?",
    '補間方法を比較しています。': 'Comparing subpixel methods.',
    '比較が完了しました。結果グラフを確認できます。':
        'The comparison is complete. You can now view the results graphs.',
    '比較を停止しました。途中結果は表示せず、設定にも反映しません。':
        'The comparison was stopped. Partial results are not shown or applied to settings.',
    '位置・空間処理の比較エラー':
        "Subpixel and spatial processing comparison error",
    '比較できる結果がありません。失敗した画像を確認してください。':
        'No results are available for comparison. Check the images that failed.',
    '保存済みサブセット比較を開く(&R)…':
        "Open saved subset compa&rison…",
    '保存済み位置・空間処理比較を開く(&K)…':
        "Open saved subpixel and spatial processing &comparison…",
    '保存済み位置・空間処理比較を開く':
        "Open saved subpixel and spatial processing comparison",
    '保存済みの位置・空間処理比較を表示しています。現在の入力との一致は確認せず、新しい比較の開始や解析設定への反映には使いません。':
        "Displaying a saved subpixel and spatial processing comparison. It has not been checked against the current input and cannot start a new comparison or change analysis settings.",
    '保存済みサブセット比較を開く': 'Open saved subset comparison',
    '比較を停止': 'Stop comparison',
    'サブセット {subset}×{subset} / 補間方法 {mode_count}種類 / 空間処理 {postprocess_count}通り\n画像解析 {run_count:,}回 / 空間処理評価 {evaluation_count:,}件':
        'Subset {subset}×{subset} / {mode_count} subpixel methods / {postprocess_count} spatial settings\n{run_count:,} image analyses / {evaluation_count:,} spatial-processing evaluations',
    'サブセット比較の結果または入力画像がありません。':
        'The subset comparison result or input images are unavailable.',
    '先頭画像を読み取れません。': 'The first image could not be read.',
    'サブセットを選べません': 'Cannot select subset',
    '実画像で比較済みのサブセットを選んでください。':
        'Select a subset size that was compared with the real images.',
    '位置・空間処理を比較できません':
        "Cannot compare subpixel and spatial processing",
    '位置・空間処理の比較を準備できません':
        "Cannot prepare the subpixel and spatial processing comparison",
    '位置・空間処理の比較結果を確認できません。設定には反映しません。':
        "The subpixel and spatial processing comparison results could not be verified. Settings will not be changed.",
    "各補間方法で少なくとも1枚の画像を解析できませんでした。結果グラフを確認してください。":
        "Every subpixel method failed on at least one image. Check the results graphs.",
    '比較中に入力条件が変わったため、この結果は表示しません。':
        'The input conditions changed during comparison, so this result will not be shown.',
    '解析や最適化の実行中は、保存済みの位置・空間処理比較を開けません。':
        "A saved subpixel and spatial processing comparison cannot be opened while analysis or optimization is running.",
    '保存済みの位置・空間処理比較は研究モードでだけ開けます。設定メニューの解析モードを研究モードへ切り替えてください。':
        "Saved subpixel and spatial processing comparisons can be opened only in Lab Mode. Change Analysis mode in Settings to Lab Mode.",
    '解析や最適化の実行中は、保存済みのサブセット比較を開けません。':
        'A saved subset comparison cannot be opened while analysis or optimization is running.',
    '位置・空間処理の比較結果を確認できません。保存や表示には使いません。':
        "The subpixel and spatial processing comparison results could not be verified. They will not be saved or shown.",
    '位置・空間処理の比較は完了しましたが、結果を自動保存できませんでした。結果画面から別の場所へ保存してください。':
        "The subpixel and spatial processing comparison completed, but the results could not be saved automatically. Save them elsewhere from the results screen.",
    'サブセット比較は完了しましたが、結果を自動保存できませんでした。結果画面の保存ボタンから別の場所へ保存してください。':
        'The subset comparison completed, but the results could not be saved automatically. Use the save button on the results screen to save them elsewhere.',
    'サブセット比較は完了していません。途中結果は表示しません。':
        'The subset comparison is incomplete. Partial results will not be shown.',
    '位置・空間処理比較の読込失敗':
        "Failed to load subpixel and spatial processing comparison",
    '保存済み位置・空間処理比較を読み込みました: {path}':
        "Loaded the saved subpixel and spatial processing comparison: {path}",
    'サブセット比較の読込失敗': 'Failed to load subset comparison',
    '保存済みのサブセット比較を読み込めませんでした。ファイルが壊れているか、この版で対応していない形式です。':
        'The saved subset comparison could not be loaded. The file may be damaged or unsupported by this version.',
    '保存済みサブセット比較を読み込みました: {path}':
        'Loaded the saved subset comparison: {path}',
    '位置・空間処理の比較停止を待っています。もう一度閉じてください。':
        "Waiting for the subpixel and spatial processing comparison to stop. Close the window again afterward.",
    'サブセット比較が完了しました。推奨 {subset}×{subset}px、探索範囲 ±{search}px\n別の比較済みサイズも結果画面で選べます。':
        "Subset comparison complete. Recommended: {subset}×{subset} px, search range ±{search} px\nYou can also choose another compared size on the results screen.",
    'サブセット比較が完了しました。暫定の推奨 {subset}×{subset}px、探索範囲 ±{search}px\n別の比較済みサイズも結果画面で選べます。':
        "Subset comparison complete. Provisional recommendation: {subset}×{subset} px, search range ±{search} px\nYou can also choose another compared size on the results screen.",
    'サブセット比較が完了しました。今回は推奨なしです。\n比較した全サブセットを結果画面で確認できます。':
        'Subset comparison complete. No recommendation was made.\nReview every compared subset on the results screen.',
    '全画像確認に合格しなかったため、今回は推奨なしです。\n代表画像で選んだ候補を含め、結果画面で確認してください。':
        'The full-recording check did not pass, so no recommendation was made this time.\nReview the results screen, including the candidate selected from the representative images.',
    '推奨できるサブセットがないため、次の比較へ進めません。':
        'The next comparison cannot start because there is no subset recommendation.',
    'この位置・空間処理比較は古い形式のため表示できません。現在の入力、設定、表示中の結果は変更していません。':
        "This subpixel and spatial processing comparison uses an older format and cannot be shown. The current input, settings, and displayed results were not changed.",
    '保存済みの位置・空間処理比較を読み込めませんでした。ファイルが壊れているか、この版で対応していない形式です。':
        "The saved subpixel and spatial processing comparison could not be loaded. The file may be damaged or unsupported by this version.",
    'サブセット比較時と現在で入力内容が同じか、選択範囲の全ファイルを照合しています。':
        "Checking every file in the selected range to verify that the input is the same as in the subset comparison.",
    # Subset comparison report
    '推奨なし': 'No recommendation',
    '代表画像では候補を選べましたが、全画像確認に合格しなかったため、サブセットは推奨していません。':
        'A candidate was selected from the representative images, but it did not pass the full-recording check, so no subset is recommended.',
    'この保存結果の規則では、全予定点を解析できる候補がなかったため、サブセットは推奨していません。':
        'Under the 100%-success rule stored with this older result, no candidate analyzed every planned point, so no subset is recommended.',
    '探索範囲を確認できる候補がなかったため、サブセットは推奨していません。':
        'No candidate had a confirmed-sufficient search range, so no subset is recommended.',
    'DIC解析成功率が{minimum}に達する候補がなかったため、サブセットは推奨していません。':
        'No candidate reached a DIC analysis success rate of {minimum}, so no subset is recommended.',
    'より大きい探索確認済み候補を{count}件以上比較できなかったため、サブセットは推奨していません。':
        'Fewer than {count} larger candidates had confirmed-sufficient search ranges, so no subset is recommended.',
    '大きい候補の最高成功率を下回る幅が{gap}パーセントポイント以内に収まる候補がなかったため、サブセットは推奨していません。':
        'No candidate stayed within {gap} percentage points of the highest success rate among the larger candidates, so no subset is recommended.',
    '選定条件を満たす候補がなかったため、サブセットは推奨していません。':
        'No candidate met all selection conditions, so no subset is recommended.',
    'DIC解析成功率が{minimum}以上で、より大きい探索確認済み候補を{comparators}件以上比較し、その中の最高成功率を下回る幅が{gap}パーセントポイント以内となる最小値です。':
        'This is the smallest subset size whose DIC analysis success rate is at least {minimum}, with at least {comparators} larger candidates whose search ranges were confirmed sufficient, and no more than {gap} percentage points below their highest rate.',
    '探索範囲を確認できなかったため、サブセットは推奨していません。':
        'No subset is recommended because the search range could not be confirmed.',
    '入力範囲: **{frames:,}枚**　探索範囲: **±{search} px**':
        "Input range: **{frames:,} images** · Search range: **±{search} px**",
    '比較するサブセット': 'Subset to compare',
    '比較完了': 'Comparison complete',
    '点をクリックしてサブセットを選べます。':
        'Click a point to select a subset size.',
    'サブセットサイズの比較': 'Subset comparison',
    '選んだサブセットで位置・空間処理を比較…':
        "Compare subpixel and spatial processing with the selected subset…",
    'HTML保存…': 'Save HTML…',
    'JSON保存…': 'Save JSON…',
    ' · 探索範囲を再確認': ' · review search range',
    '高いほど良好': 'Higher is better',
    '（探索範囲を再確認）': ' (review search range)',
    '入力照合記録なし': "No input-verification record",
    '{size}×{size} px — {ratio}{suffix}':
        "{size}×{size} px — {ratio}{suffix}",
    '{size}×{size}で位置・空間処理を比較…':
        "Compare subpixel and spatial processing with {size}×{size}…",
    # Position and spatial processing report
    '比較完了。設定は自動変更しません':
        'Comparison complete. Settings were not changed automatically',
    '値なし': 'No value',
    '比較は未完了です': 'The comparison is incomplete',
    '比較は完了しましたが、設定選びには使えません':
        'The comparison completed but cannot be used to choose settings',
    "今回の推奨はありません。比較結果と解析失敗率を確認してください。": "No recommendation is available. Review the comparison results and DIC failure rates.",
    '使用しない': "Not used",
    '今回の推奨: 補間方法 = {method} / IC-GN 補間 = {interpolation}':
        "Recommendation: Subpixel method = {method} / IC-GN interpolation = {interpolation}",
    '補間方法': "Subpixel method",
    '見方': "How to read the results",
    '保存結果': 'Saved result',
    '今回の推奨: 補間方法 = {method}':
        "Recommendation: Subpixel method = {method}",
    '比較できる値がありません': 'No values available for comparison',
    'IC-GN 補間': 'IC-GN interpolation',
    '変位平滑 σ': 'Displacement smoothing σ',
    'ひずみ計算窓 N×N': "Strain window N×N",
    '変位正則化 / 正則化 λ':
        'Displacement regularization / Regularization λ',
    '比較未完了': 'Comparison incomplete',
    '設定選びに使用不可': "Not usable for choosing settings",
    '保存した結果の表示です。現在の設定とは自動で結び付きません。':
        'This is a saved result. It is not linked to the current settings automatically.',
    '試した画像と変形での比較です。別の画像や変形でも同じ順になるとは限りません。':
        'This comparison applies to the tested images and deformations. Other images or deformations may produce a different order.',
    '保存先: {name}': 'Saved to: {name}',
    '自動保存されていません': 'Not saved automatically',
    '自動保存されていません。保存ボタンから別の場所へ保存してください。':
        'Not saved automatically. Use the save buttons to save elsewhere.',
    '保存先のフォルダー名の合計が長すぎて自動保存できません。\n結果画面から、デスクトップなどの短い場所へ保存してください。':
        'The combined folder names are too long for automatic saving.\nFrom the results screen, save to a location with a shorter path, such as the Desktop.',
    '今回の推奨': "Recommended",
    'あり / λ={value}': 'On / λ={value}',
    # Comparison errors.
    '位置・空間処理を比較できませんでした。入力画像と保存先を確認してください。':
        "Subpixel and spatial processing could not be compared. Check the input images and save location.",
    'サブセット比較時と現在の入力が一致しません。入力画像と範囲を確認してください。':
        'The current input does not match the subset comparison. Check the input images and range.',
    '比較計画を作成できませんでした。入力画像とサブセットの選択を確認してください。':
        'The comparison plan could not be created. Check the input images and subset selection.',
    'ファイルを保存できませんでした。保存先とアクセス権を確認してください。':
        'The file could not be saved. Check the save location and access permissions.',
    # Saved temporal comparison results are refused with this notice.
    '保存結果を開けません': 'Cannot open the saved result',
    '時間処理の比較は廃止しました。この保存結果は開けません。\n同じフォルダの report.html はブラウザで見られます。':
        'The temporal comparison has been removed, so this saved result cannot be opened.\nYou can view report.html in the same folder with a web browser.',

    # Results by noise condition.
    'ノイズ別の結果を確認できません':
        'Results by noise condition could not be verified',
    '{label}: ノイズなし {clean} / ノイズあり {noisy}':
        '{label}: without noise {clean} / with noise {noisy}',

    # Optimization cards and reports.
    '開始時にスケール mm/px が必要です。結果を実寸で示すためだけに使います。':
        "A scale in mm/px is required to start. It is used only to show the results in real units.",
    '最短の検査波長は λ = {wavelength:g} px（{length} mm）です。':
        'The shortest test wavelength is λ = {wavelength:g} px ({length} mm).',
    'スケールを入力': 'Enter the scale',
    '結果の波長と変形を実寸で示すために使います。解析には影響しません。\nスケール mm/px:':
        "Used to show the wavelengths and deformations of the result in real units. It does not affect the analysis.\nScale mm/px:",
    'スケール未入力のため開始しませんでした':
        'Not started because no scale was entered.',
    '真値が既知の生成画像で、補間方法と空間処理を比較します。\n結果はグラフで示し、設定へ自動反映しません。':
        'Compare subpixel methods and spatial processing using generated images with known ground truth.\nResults are shown in graphs and are not applied to settings automatically.',

    # Subset comparison: DIC analysis success rate.
    "DIC解析成功率 [%]＝比較に用いた画像の予定点のうち解析に成功した割合。失敗も分母に含み、高いほど良好です。": "DIC analysis success rate [%] is the fraction of planned points successfully analyzed in the images used for comparison. Failed points remain in the denominator; higher is better.",
    "この比較でのデジタル画像相関（DIC）の成功条件：横変位 u・縦変位 v・相関値が有限、相関値0.60以上、探索端でないこと。\n近傍から離れた外れ値は、DIC解析成功率には未反映です。": "Digital image correlation (DIC) success criteria for this comparison: horizontal displacement u, vertical displacement v, and the correlation value are finite; the correlation value is at least 0.60; and the point is not at the search boundary.\nOutliers that deviate from neighboring points are not reflected in the DIC analysis success rate.",
    'DIC解析成功率と探索範囲の確認から選んだ最小値です。':
        'This is the smallest value selected after checking the DIC analysis success rate and search range.',
    'DIC解析成功率 [%]': 'DIC analysis success rate [%]',
    '表示範囲': 'Display range',
    '推奨': "Recommendation",
    '解析画像: **{frames:,}枚**　探索範囲: **±{search} px**':
        "Analyzed images: **{frames:,}** · Search range: **±{search} px**",
    '比較結果': 'Comparison results',
    "入力内容の照合用ハッシュを記録しています。詳細な計算記録は result.json に保存しています。": "An input-content hash is recorded for input verification. Detailed calculation records are saved in result.json.",
    '入力照合記録がない保存結果です。詳細は result.json に保存しています。':
        'This stored result has no input-verification record. Details are '
        'stored in result.json.',
    'サブセットごとのDIC解析成功率':
        'DIC analysis success rate by subset size',
    '{count:,}枚': '{count:,} images',

    # Position and spatial-processing report: what the errors refer to.
    '{pixels} px（{length} mm）': '{pixels} px ({length} mm)',
    '{first}／{second} px': '{first}/{second} px',
    '{first}／{second} px（{first_mm}／{second_mm} mm）':
        '{first}/{second} px ({first_mm}/{second_mm} mm)',
    '短波長 λ = {wavelength}｜比較領域（サブセット）{subset}｜実寸の記録なし':
        "Short wavelength λ = {wavelength} | Subset {subset} | Scale not recorded",
    '短波長 λ = {wavelength}｜比較領域（サブセット）{subset}｜スケール {scale} mm/px':
        "Short wavelength λ = {wavelength} | Subset {subset} | Scale {scale} mm/px",
    '短波長の真値: u = {shift_u} + {amplitude_u} sin(2πx/λ) cos(2πy/λ) px、v = {shift_v} + {amplitude_v} cos(2πx/λ) sin(2πy/λ) px':
        "Short-wavelength ground truth: u = {shift_u} + {amplitude_u} sin(2πx/λ) cos(2πy/λ) px, v = {shift_v} + {amplitude_v} cos(2πx/λ) sin(2πy/λ) px",
    '100%に近いほど、検査波長で与えた変位の振幅をよく再現しています。':
        "Values closer to 100% reproduce the imposed displacement amplitude more closely at the test wavelength.",
    '真値の条件': "Ground truth",
    '変形': 'Deformation',
    '大きさ': 'Size',
    '真値の最大ひずみ': 'Largest ground-truth strain',
    '誤差の分母': 'Error denominator',
    '短波長': 'Short wavelength',
    '中波長': 'Medium wavelength',
    '長波長': 'Long wavelength',
    '局所（狭い）': 'Local (narrow)',
    '局所（中）': 'Local (medium)',
    '局所（広い）': 'Local (broad)',
    '一様移動（小数画素）': "Uniform translation (subpixel)",
    '一様移動（観測した動き）': "Uniform translation (observed)",
    'λ {wavelength}、振幅 {amplitude}': 'λ {wavelength}, amplitude {amplitude}',
    '半径 r = {radius}': 'Radius r = {radius}',
    '全点同じ移動 {shift}': "Same displacement at every point: {shift}",
    '10⁻⁵（下限・全体値から除外）': '10⁻⁵ (floor, not in overall value)',
    '真値の条件を確認できません。\n完全な結果JSONを開き直してください。':
        "The ground-truth conditions cannot be verified.\nReopen the complete result JSON.",
    '一様移動・短波長・局所で集計。小さいほど良い':
        "Aggregated over uniform translation, short-wavelength, and local cases. Lower is better",
    '集計した条件を確認できません。小さいほど良い':
        'The aggregated conditions cannot be verified. Lower is better',
    '集計した条件を確認できません。100%に近いほど良い':
        'The aggregated conditions cannot be verified. Closer to 100% is better',
    'ノイズなしとノイズありの一部の試行で集計。100%に近いほど良い':
        'Aggregated over the no-noise case and some noisy trials. Closer to 100% is better',
    'ノイズなしとノイズあり全試行を半々に平均。100%に近いほど良い':
        'Equal-weight mean of the no-noise case and all noisy trials. Closer to 100% is better',
    '［補間方法］の振幅再現率＝短波長のノイズなしとノイズあり1試行の2条件を、解析成功点の数で重み付けて平均した値。':
        "“Subpixel method” amplitude recovery: mean of two short-wavelength conditions, no noise and one noisy trial, weighted by the number of successful points.",
    '［補間方法］の振幅再現率の集計条件を確認できません。':
        "The conditions aggregated in the “Subpixel method” amplitude recovery cannot be verified.",
    '［空間処理］の振幅再現率＝短波長のノイズなしの値と、ノイズあり3試行をまとめた値を半々に平均した値。\n集計が違うため、同じ設定でも2つの値が一致するとは限りません。':
        "“Spatial processing” amplitude recovery: equal-weight mean of the short-wavelength value without noise and the combined value of three noisy trials.\nThe two values are aggregated differently, so they need not match, even for the same setting.",
    '真値の最大ひずみ＝ひずみの大きさ √(εxx²+εyy²+2εxy²) の最大値です。\n中波長・長波長の真値は、短波長と同じ式で λ だけが違います。':
        "Largest ground-truth strain = maximum of the strain magnitude √(εxx²+εyy²+2εxy²).\nThe ground truth for the medium and long wavelengths uses the same formula as for the short wavelength; only λ differs.",
    '変位RMSEとDIC解析失敗率を集計した条件を確認できません。\n完全な結果JSONを開き直してください。':
        'The conditions aggregated in the displacement RMSE and the DIC analysis failure rate cannot be verified.\nReopen the complete result JSON.',
    '変位RMSEとDIC解析失敗率は、4条件の評価点をまとめて集計した値です: 一様移動（小数画素）のノイズなし、短波長のノイズなし、短波長のノイズあり1試行、局所（狭い）のノイズあり1試行。\n短波長変位の振幅再現率は、このうち短波長の2条件の値です。':
        "Displacement RMSE and DIC analysis failure rate pool the scoring points of four conditions: uniform translation (subpixel) without noise, short wavelength without noise, short wavelength with one noisy trial, and local (narrow) with one noisy trial.\nShort-wavelength displacement amplitude recovery uses the two short-wavelength conditions.",
    '［補間方法］の変位RMSEと失敗率＝一様移動（小数画素）と短波長のノイズなし、短波長と局所（狭い）のノイズあり1試行の4条件。':
        'RMSE and failure rate: subpixel translation and short wavelength (no noise), short wavelength and narrow local (1 noisy trial).',
    '［補間方法］の変位RMSEと失敗率の集計条件を確認できません。':
        "The conditions aggregated in the “Subpixel method” RMSE and failure rate cannot be verified.",
    '［空間処理］の［真値誤差］の全体値＝短波長・中波長・長波長と局所3種の平均。［短波長応答］＝短波長だけ。':
        "Overall “Ground-truth error”: mean of 3 wavelengths and 3 local cases. “Short-wavelength response”: short only.",
    '局所の真値: 中心で εxx = {peak} のガウス形。u = {peak} X G px、v = −{peak} r G px、G = exp(−(X²+Y²)/(2r²))、X, Y は中心からの座標差 px（符号付き）。\n中心は比較に使う範囲の中央です。真のひずみが中心の値の5%以上の点だけを評価します。':
        "Local ground truth: Gaussian profile with εxx = {peak} at the center. u = {peak} X G px, v = −{peak} r G px, G = exp(−(X²+Y²)/(2r²)); X, Y: signed offsets from the center, px.\nThe center is the middle of the compared region. Only points whose ground-truth strain is at least 5% of the center value are scored.",
    '誤差＝|測定−真値|÷分母を0〜1に制限。小さいほど良く、失敗点は1として残します。1つの波長での再現率で、空間分解能を測った値ではありません。':
        "Error = |measured − truth| ÷ denominator, clipped to 0–1. Lower is better, and failed points count as 1. Recovery at one wavelength does not measure spatial resolution.",
    "検査波長: 2×(サブセット {subset} + 2×比較用グリッド間隔 {step}) = {period} px（{length} mm）\n比較用に定めた波長で、入力画像の選択範囲中央に正弦波変位を与えます。実画像から測った波長ではありません。": "Test wavelength: 2×(subset {subset} + 2×comparison step size {step}) = {period} px ({length} mm)\nA sinusoidal displacement with this test wavelength is applied at the center of the selected image region. The wavelength is not measured from the input image.",
    '短波長の生成条件を確認できません。\n完全な結果JSONを開き直してください。':
        'The generation conditions for the short wavelength cannot be verified.\nReopen the complete result JSON.',
    "検査波長: 2×(サブセット {subset} + 2×比較用グリッド間隔 {step}) = {period} px\n比較用に定めた波長で、入力画像の選択範囲中央に正弦波変位を与えます。実画像から測った波長ではありません。": "Test wavelength: 2×(subset {subset} + 2×comparison step size {step}) = {period} px\nA sinusoidal displacement with this test wavelength is applied at the center of the selected image region. The wavelength is not measured from the input image.",
    '変位RMSE [px]': 'Displacement RMSE [px]',
    '短波長変位の振幅再現率 [%]':
        'Short-wavelength displacement amplitude recovery [%]',
    'DIC解析失敗率 [%]': 'DIC analysis failure rate [%]',
    '{metric}：{scope}': '{metric}: {scope}',
    'ひずみの正規化真値誤差 [0–1]':
        'Normalized ground-truth strain error [0–1]',
    'ひずみの正規化真値誤差 [0–1]\n全体値＝波状と局所の平均。小さいほど良い':
        "Normalized ground-truth strain error [0–1]\nOverall value = mean of sinusoidal and local deformations. Lower is better",
    '短波長ひずみの正規化真値誤差 [0–1]\n小さいほど良い':
        'Normalized ground-truth error for short-wavelength strain [0–1]\nLower is better',

    # Batch analysis.
    '研究機能を使う一括解析': "Batch analysis using Lab Mode features",

    # Noise meaning in the position and spatial-processing report.
    "合成ノイズの強度・試行数を確認できません。\nノイズなしは追加ノイズなしの条件です。実画像のノイズ特性を測った値ではありません。": "The synthetic noise level and number of trials could not be verified.\n“Without noise” means no added noise. This is not a measurement of the input image’s noise characteristics.",
    "ノイズあり＝参照画像と変形画像の両方へ、標準偏差{sigma}（輝度値の単位）の独立なガウスノイズを加えた3試行の平均です。\nノイズなしは追加ノイズなしの条件です。実画像のノイズ特性を測った値ではありません。": "“With noise” is the average of three trials that add independent Gaussian noise with a standard deviation of {sigma} in image intensity units to both the reference and the deformed image.\n“Without noise” means no added noise. This is not a measurement of the input image’s noise characteristics.",
    "ノイズあり＝変形画像だけへ標準偏差{sigma}（輝度値の単位）のガウスノイズを加えた旧方式の3試行の平均です。\n参照画像のノイズが両画像で共通になるため、ノイズの影響を小さく見積もります。": "“With noise” is the average of three trials of the old method, which added Gaussian noise with a standard deviation of {sigma} in image intensity units to the deformed image only.\nThe reference noise is common to both images, so the effect of noise is underestimated.",

    # Standalone position and spatial comparison report.
    "真値が既知の生成画像で解析設定を比較しました。推奨は参考情報で、設定は自動変更しません。": "Analysis settings were compared using generated images with known ground truth. Recommendations are advisory; settings are not changed automatically.",
    "変位の二乗平均平方根誤差（RMSE）は、解析成功点について集計します。\nデジタル画像相関（DIC）の解析失敗率と合わせて比べてください。どちらも小さいほど良好です。": "Displacement root-mean-square error (RMSE) is computed over successfully analyzed points.\nCompare it with the digital image correlation (DIC) analysis failure rate; lower is better for both.",
    '短波長変位の振幅再現率は100%に近いほど良好です。':
        'Short-wavelength displacement amplitude recovery is better when closer to 100%.',
    '各表は1項目だけを変え、ほかは処理なしに固定しています。ノイズ低減と細かな変形の減衰を見比べて選べます。':
        "Each table varies one setting with all other processing turned off. Compare noise reduction against attenuation of fine deformation when choosing.",
    '変位平滑 σ [グリッド間隔]': "Displacement smoothing σ [steps]",
    '単位: グリッド間隔': "Unit: steps (multiples of the step size)",
    "ひずみの正規化真値誤差 [0–1] は、真値との差を正規化した値で、小さいほど良好です。\nDIC解析失敗点は最大誤差1として含めます。": "Normalized ground-truth strain error [0–1] is the normalized difference from the ground truth; lower is better.\nFailed DIC points are included with the maximum error of 1.",
    '短波長ひずみの正規化真値誤差：ノイズなし／あり [0–1]':
        'Normalized ground-truth error for short-wavelength strain: without/with noise [0–1]',
    'ひずみの正規化真値誤差（全体値）：ノイズなし [0–1]':
        'Normalized ground-truth strain error (overall value): without noise [0–1]',
    'ひずみの正規化真値誤差（全体値）：ノイズあり [0–1]':
        'Normalized ground-truth strain error (overall value): with noise [0–1]',
    'ノイズあり・なしの両方を小さく保てる設定を選びます。ひずみ計算窓では短波長ひずみの正規化真値誤差も確認してください。':
        "Choose a setting that keeps error low both with and without noise. For the strain window, also check the normalized ground-truth error for short-wavelength strain.",
    '短波長ひずみの正規化真値誤差 [0–1]（小さいほど良い）':
        'Normalized ground-truth error for short-wavelength strain [0–1] (lower is better)',
    'ひずみの正規化真値誤差 [0–1]（全体値＝波状と局所の平均、小さいほど良い）':
        "Normalized ground-truth strain error [0–1] (overall value = mean of sinusoidal and local deformations; lower is better)",

    # Optimizer progress and result axes.
    '既知変形の比較画像を準備中です。':
        'Preparing comparison images with known deformation.',
    '補間方法を比較中です。':
        'Comparing subpixel methods.',
    '空間処理の比較を準備中です。':
        'Preparing the spatial-processing comparison.',
    '空間処理を比較中です。': 'Comparing spatial processing.',
    '補間方法の比較結果をまとめています。':
        'Summarizing the results of the subpixel method comparison.',
    '比較結果をまとめています。': 'Summarizing the comparison results.',
    '入力画像を確認中です。': 'Checking the input images.',
    '比較に使う画像を選定中です。':
        'Selecting images for the comparison.',
    '画像の動きと探索範囲を確認中です。':
        'Checking image motion and the search range.',
    'サブセットサイズを比較中：{size} px（{current}/{total}）':
        'Comparing subset sizes: {size} px ({current}/{total})',
    '選択したサブセットサイズを全画像で確認中です。':
        'Checking the selected subset size across all images.',
    '途中結果を保存中：{pairs}画像組（{chunks}区間）':
        'Saving intermediate results (image pairs: {pairs}, chunks: {chunks})',
    '最適化を実行中です。': 'Running optimization.',
    '入力画像を確認した後、サブセット {minimum}～{maximum} pxを比較し、選んだ候補を全画像で確認します。':
        "After checking the input images, the optimization compares subset sizes from {minimum} to {maximum} px and verifies the selected candidate across all images.",
    '真値誤差': 'Ground-truth error',
    # Optimizer and time-series controls
    '最適化結果': "Optimization results",
    '比較が終わると、推奨値と別候補をグラフで確認できます。\n結果画面で候補ごとの追跡状況を確認できます。':
        'After comparison, review the recommendation and alternatives in a graph.\nReview the tracking results for each candidate on the results screen.',
    '最適化結果を見る': 'View results',
    '現在の推奨条件を満たす候補がありません。\nサブセット上限を大きくして、もう一度比較してください。':
        'No candidate meets the current recommendation criteria.\nIncrease the maximum subset size and run the comparison again.',
    '暫定の推奨':
        'Provisional recommendation',
    '**{verdict}** — 暫定の推奨: **サブセット {subset}×{subset} px**':
        '**{verdict}** — Provisional recommendation: **subset {subset}×{subset} px**',
    '全予定点で解析に成功する候補がなかったため、DIC解析成功率が{minimum}以上の中から選んだ暫定の値です。一部の点で解析に失敗します。':
        'No candidate analyzed every planned point successfully, so this provisional value was chosen from candidates whose DIC analysis success rate is {minimum} or higher. Some points fail.',
    '全予定点で解析に成功した候補のうち、最小のサブセットです。':
        'This is the smallest subset among the candidates that successfully analyzed every planned point.',
    '解析後の変位・ひずみを時系列に沿って処理します。\n選んだ処理だけを上から順に適用します。':
        'Processes analyzed displacement and strain along the time series.\nOnly selected operations are applied, from top to bottom.',
    'ハンペルフィルタ（外れ値除去）': 'Hampel outlier removal',
    '周囲の中央値から大きく外れた瞬間的な値を検出し、中央値で置き換えます。':
        'Detects isolated values far from the local median and replaces them with that median.',
    'メディアンフィルタ（中央値）': 'Median filter',
    '前後の値を平均して細かな揺れを抑えます。急な変化も弱まります。':
        'Averages neighboring values to reduce fine fluctuations. Abrupt changes are also weakened.',
    'ローパスフィルタ（低域通過）': 'Low-pass filter',
    '指定周波数より速い変化を主に除き、ゆっくりした変化を残します。':
        'Primarily removes changes faster than the specified frequency and retains slower changes.',
    '書き出す結果にも適用': 'Apply to exported results too',
    "一括解析では、有効な時系列フィルタをCSV出力に適用します。プロジェクトには生の結果を保存します。\nシングル解析では、CSVに書く値を出力時の［出力状態］で選べます。": "In batch analysis, apply the active time-series filters to the CSV. The project retains the raw results.\nIn single analysis, choose the “Output state” in the CSV export dialog.",
    '全解析結果に適用': 'Apply to all analysis results',
    '現在の全解析結果へ選択中の処理を適用します。\n完了後は「ヒートマップ（フィルタ後）」で確認できます。':
        "Applies the selected operations to all current analysis results.\nAfter completion, review them in “Heatmap (after filtering)”.",
    '設定変更は表示中のグラフへすぐ反映されます。\n「ヒートマップ（フィルタ後）」の表示中は、全解析結果も計算し直します。':
        "Changes take effect immediately in the displayed graph.\nWhile “Heatmap (after filtering)” is displayed, all analysis results are recalculated too.",
    '時系列フィルタ エラー': "Time-series filter error",
    '時系列フィルタが選択されていません。少なくとも1項目を選択してください。':
        'No time-series filter is selected. Select at least one operation.',
    '時系列フィルタには3フレーム以上の解析結果が必要です。':
        'Time-series filtering requires analysis results from at least three frames.',
    '時系列フィルタ {count} フレーム': 'Time-series filter (frames: {count})',
    'DIC解析の生の結果を表示します。\n相関重み付き時系列推定や時系列フィルタは適用しません。': 'Displays the raw DIC results.\nCorrelation-weighted time-series estimation and time-series filters are not applied.',
    '解析設定タブの「時系列フィルタ」で全解析結果へ適用した結果を表示します。相関値を重みに使う時系列推定とは別の処理です。':
        "Shows the results of applying the “Time-series filter” on the Analysis tab to all analysis results. This is separate from the correlation-weighted time-series estimation.",
    'ヒートマップ（相関重み付き時系列推定）':
        'Heatmap (correlation-weighted time-series estimation)',
    '相関値を重みに、解析済み変位を前後の画像から推定します。\n急な変化が弱まることがあるため、生の結果と比較してください。':
        'Uses correlation values as weights to estimate analyzed displacement from neighboring images.\nAbrupt changes may be weakened, so compare against the raw results.',
    '相関重み付き時系列推定を計算中です。':
        'Correlation-weighted time-series estimation is being calculated.',
    '先に「相関重み付き時系列推定を使用」をチェックしてください。':
        "Select “Use time-series estimation” first.",
    '{count}枚': '{count} images',
    "時間窓: {window} / 遮断周波数: {cutoff}": "Temporal window: {window} / cutoff frequency: {cutoff}",
    '時間窓を設定すると、先頭と末尾で生の結果のまま残る枚数が表示されます。':
        'Set the temporal window to see how many images at each end retain their raw results.',
    '時間窓が未設定です。撮影速度と残したい変化に合わせて入力してください。':
        "The temporal window is not set. Enter a value suited to the frame rate and to the changes you need to keep.",
    '遮断周波数が未設定です。撮影速度と残したい変化に合わせて入力してください。':
        "The cutoff frequency is not set. Enter a value suited to the frame rate and to the changes you need to keep.",
    '時間窓と遮断周波数を撮影条件に合わせて設定してください。':
        'Set the temporal window and cutoff frequency to suit the recording conditions.',
    "解析結果{count}枚 / サンプリング周波数{fps:g} Hz / 時間窓{duration:g}秒": "Analysis results: {count} / sampling frequency: {fps:g} Hz / temporal window: {duration:g} s",
    "解析結果{count}枚、サンプリング周波数{fps:g} Hz。時間窓は{duration:g}秒で、先頭・末尾の各{edge}枚は生の結果です。遮断周波数は{limit:g} Hz未満にする必要があります。": "Analysis results: {count}; sampling frequency: {fps:g} Hz. The temporal window is {duration:g} s. Images that retain their raw results at each end: {edge}. The cutoff must be below {limit:g} Hz.",
    "分母は全{total}点時刻。補正量の制限を適用する前の最大変位差は{maximum:g} pxです。": "The denominator is all {total} point-times. The maximum displacement difference before applying the correction limit was {maximum:g} px.",
    '解析済みの横・縦変位を、各画像の相関値を重みにして前後の画像から推定し直します。画像の照合位置は選び直さないため、誤った追跡位置を直接直す機能ではありません。急な変化が弱まることがあるので、計算後は生の結果と比較してください。':
        "Re-estimates analyzed horizontal and vertical displacement from neighboring images, using each image's correlation value as a weight. It does not reselect matched positions and therefore does not directly repair an incorrect tracked position. Abrupt changes may be weakened, so compare the calculated result with the raw results.",
    '相関重み付き時系列推定は研究モードでのみ利用できます。':
        'Correlation-weighted time-series estimation is available only in Lab Mode.',
    '相関重み付き時系列推定を有効にしてください。':
        'Enable correlation-weighted time-series estimation.',
    '相関重み付き時系列推定には設定した時間窓以上の解析結果が必要です。':
        'Correlation-weighted time-series estimation requires at least as many analysis results as the configured temporal window.',
    'この結果には、相関重み付き時系列推定に必要な正の相関値がありません。\n時系列フィルタを使用してください。': 'These results do not contain the positive correlation values required for correlation-weighted time-series estimation.\nUse the time-series filter instead.',
    '相関値がないため計算できません。時系列フィルタを使用してください。':
        'Cannot calculate without correlation values. Use the time-series filter instead.',
    '相関重み付き時系列推定には、正の撮影速度が必要です。':
        "Correlation-weighted time-series estimation requires a positive frame rate.",
    '時系列推定の設定エラー': "Time-series estimation settings error",
    '相関重み付き時系列推定を計算中':
        'Calculating correlation-weighted time-series estimation',
    '相関重み付き時系列推定を計算中…':
        'Calculating correlation-weighted time-series estimation…',
    '時系列推定は適用されませんでした。入力条件を確認してください。':
        'Time-series estimation was not applied. Check the input conditions.',
    '計算済み。表示欄で生の結果と相関重み付き時系列推定を切り替えて確認してください。':
        "Calculated. Use the display selector to compare the raw results with the correlation-weighted time-series estimate.",
    '時系列推定の計算エラー': "Time-series estimation error",
    'データ量が時系列推定の上限を超えました。\n解析範囲（ROI）・グリッド間隔・フレーム範囲・時間窓を小さくしてください。':
        "The data size exceeds the limit for time-series estimation.\nReduce the ROI, step size, frame range, or temporal window.",
    '相関重み付き時系列推定に失敗しました:\n{message}':
        'Correlation-weighted time-series estimation failed:\n{message}',
    '研究モードで相関値を重みにして時間方向に推定した結果を表示します。\n設定を変えると選択肢から外れ、生の結果の表示に戻ります。': "Shows the correlation-weighted time-series estimate computed in Lab Mode.\nChanging the settings removes this choice and returns the display to the raw results.",
    '相関重み付き時系列推定（計算済み）': 'Correlation-weighted time-series estimation (computed)',
    '相関重み付き時系列推定 {count} フレーム':
        'Correlation-weighted time-series estimation (frames: {count})',
    'プロジェクトから相関重み付き時系列推定を復元しました':
        'Restored correlation-weighted time-series estimation from the project',
    '保存時の時系列推定条件と現在値が違うため再計算が必要です':
        'The saved time-series estimation conditions differ from the current values, so recalculation is required',
    '相関重み付き時系列推定の停止を待っています。もう一度閉じてください。':
        "Waiting for correlation-weighted time-series estimation to stop. Close the window again afterward.",
    # Batch validation for correlation-weighted time-series estimation.
    '相関重み付き時系列推定の時間窓と遮断周波数が未設定です。\n［シングル解析］タブで両方を入力するか、［相関重み付き時系列推定を使用］のチェックを外してください。':
        "The temporal window or the cutoff frequency for correlation-weighted time-series estimation is not set.\nEnter both values on the “Single analysis” tab, or clear “Use time-series estimation”.",
    "一括解析用の設定ファイルで、相関重み付き時系列推定の時間窓と遮断周波数が未設定です。\nファイルに両方を記入するか、［シングル解析と同期］でシングル解析の設定に戻してください。": "The batch settings file has no temporal window or cutoff frequency for correlation-weighted time-series estimation.\nEnter both values in the file, or press “Sync with single analysis” to use the single-analysis settings.",
    '{name}: 相関重み付き時系列推定を使うには、フレームの間引き幅を1以上にしてください。現在値: {step}':
        '{name}: To use correlation-weighted time-series estimation, set the frame step to at least 1. Current value: {step}',
    '{name}: 相関重み付き時系列推定には解析結果が少なくとも{window}枚必要ですが、この条件では{count}枚の見込みです。フレーム範囲を広げるか、時間窓を短くしてください。':
        "{name}: Correlation-weighted time-series estimation requires at least {window} analysis results, but these settings are expected to produce {count}. Expand the frame range or shorten the temporal window.",
    '{name}: この時系列推定設定は時間方向の全成分を残すため、生の結果と同じになり効果がありません。遮断周波数を下げてください。':
        '{name}: These time-series estimation settings retain every temporal component and therefore have no effect relative to the raw results. Lower the cutoff frequency.',
    "{name}: この時系列推定設定は時間方向の成分を{count}個使い、計算上限の{limit}個を超えます。時間窓または遮断周波数を小さくしてください。": "{name}: These time-series estimation settings use {count} temporal components, exceeding the computational limit of {limit}. Reduce the temporal window or cutoff frequency.",
    '相関重み付き時系列推定は適用されませんでした。有効な相関値と変位を確認してください。プロジェクトには生の結果だけを保存しました。':
        'Correlation-weighted time-series estimation was not applied. Check for valid correlation values and displacement. Only the raw results were saved in the project.',
    '選んだ適用範囲で変位を補正します。\n補正前の解析結果は保持されます。':
        'Correct displacement within the selected scope.\nThe uncorrected analysis results are retained.',
    '外れ値置換／全点フィット\n補正前の結果を保持します。':
        "Replace outliers / refit all points\nRaw results are retained.",
    "［外れ値のみ置換］は、標準解析で得た結果では周囲の変位を多項式で近似して補います。画像再照合の候補を保存した解析では、使える候補を先に反映し、再判定後の外れ値を補います。\n［全点を局所フィット］は画像候補を使わず全点を多項式で平滑化します。": "For results from Standard Mode, “Replace outliers only” interpolates a polynomial from neighboring displacements. For analyses that saved rematch candidates, it applies usable candidates first and rechecks outliers.\n“Refit all points” smooths all points with a polynomial without rematch candidates.",
    'CPUのみ': 'CPU only',
    'GPU必須': 'GPU required',
    '計算装置:': 'Compute device:',
    '自動: このPCにこの版のGPU確認記録があり、対応する条件のときだけGPUを使い、\nそれ以外はCPUで実行します。\nただし、起動確認が2分で終わらない場合はCPUへ切り替えず中止します。\nCPUのみ: GPUを検出・起動せず、すべてCPUで計算します。\nGPU必須: この版のGPU確認記録がない場合やGPUが使えない場合は、\nCPUへ切り替えず解析を開始しません。\n対応条件は詳細マニュアルの「計算装置」にあります。CPUで解析した理由は、ステータスバーに出ます。':
        "Auto: uses the GPU only under supported conditions when this computer has a GPU check record for this version;\notherwise runs on the CPU.\nHowever, if the start-up check takes over 2 minutes, analysis stops without switching to the CPU.\nCPU only: runs everything on the CPU without detecting or starting the GPU.\nGPU required: does not switch to the CPU and does not start analysis\nwhen this version has no GPU check record or the GPU is unavailable.\nThe supported conditions are in “Compute device” in the detailed manual. The status bar shows why an analysis ran on the CPU.",
    'GPUワーカーを起動中…': 'Starting the GPU worker…',
    'GPUの起動を確認中…（最大2分、停止できます）': "Checking GPU startup… (up to 2 minutes; you can stop it)",
    'GPUでの解析結果は正常に確定しましたが、GPUワーカーの終了処理で問題が発生しました。次の解析ではGPUを再起動します。':
        'GPU analysis results were finalized successfully, but the GPU worker did not shut down cleanly. The GPU worker will be restarted for the next analysis.',
    'GPU結果を破棄し、CPUで先頭から再実行中です…':
        "GPU results discarded; restarting from the beginning on the CPU…",
    'GPUを利用できなかったため、CPUで解析を開始します…':
        'The GPU was unavailable, so the analysis is starting on the CPU…',
    'CPUの並列実行を開始できなかったため、逐次実行へ切り替えます…':
        'CPU parallel execution could not start, so the analysis is switching to sequential execution…',
    "1件ずつ実行中 (0/{v} 完了)...": "Processing one input at a time (0/{v} complete)…",
    '計算装置を確認中…': 'Checking the compute device…',
    '計算装置の準備を完了できませんでした。\nもう一度一括解析を開始し、続く場合はログを添えて報告してください。':
        'The compute device could not be prepared.\nStart the batch analysis again; if this continues, report it with the log.',
    '計算装置の準備を完了できませんでした。\nもう一度解析を開始し、続く場合はログを添えて報告してください。':
        'The compute device could not be prepared.\nStart the analysis again; if this continues, report it with the log.',
    'CPUのみの指定です。': 'CPU-only mode was selected.',
    '停止処理中…': 'Stopping…',
    '停止: {n_success}/{n_total} 件保存':
        'Stopped (projects saved: {n_success}/{n_total})',
    '一括解析を停止しました': 'Batch analysis stopped',
    '明示的なGPU照合はTplMatchバックエンド専用です。':
        'Explicit GPU matching is available only with the TplMatch backend.',
    '明示的なGPU照合は固定参照のTplMatchでのみ使用できます。未対応設定: {settings}':
        'Explicit GPU matching is available only for fixed-reference TplMatch. Unsupported settings: {settings}',
    'GPU照合結果の点数が参照画像の格子点数と一致しません。':
        "The number of points in the GPU match result differs from the number of grid points in the reference image.",
    'GPU照合結果の形式が不正です（各点は6要素が必要です）。':
        'The GPU match result format is invalid; each point requires six values.',
    'GPU照合結果の形式が不正です（各点は12要素が必要です）。':
        "The GPU match result format is invalid; each point requires 12 values.",
    'GPU照合結果の点番号または順序が不正です。':
        'The GPU match point numbers or ordering are invalid.',
    'GPU照合結果の点番号が不正です。':
        'A GPU match point number is invalid.',
    'GPU照合結果の採否の情報が不正です。':
        "The accept/reject information in the GPU match result is invalid.",
    'GPU照合結果に数値でない値が含まれています。':
        'The GPU match result contains a non-numeric value.',
    '計算装置の設定を読み取れません。設定を選び直してください。':
        'The compute-device setting could not be read. Select it again.',
    '計算装置の設定形式がこの版に対応していません。設定を選び直してください。':
        "This version does not support the format of the compute-device setting. Select the compute device again.",
    '計算装置の指定が不正です。自動、CPUのみ、GPU必須から選んでください。':
        "The compute-device setting is invalid. Choose “Auto”, “CPU only”, or “GPU required”.",
    '対応条件とGPU用の実行環境を確認しました。':
        "The supported conditions and the GPU runtime were verified.",
    '解析量が変わったため、計算装置をもう一度選び直します。解析を再開してください。':
        "The workload changed, so the compute device will be selected again. Restart the analysis.",
    'GPUの待ち時間設定が不正です。':
        'The GPU timeout setting is invalid.',
    '解析画像の数が予定と一致しないため、結果を確定できません。':
        "The number of analysis frames does not match the expected number, so the results cannot be finalized.",
    '動画から読み込めた解析画像は{actual}枚で、予定の{expected}枚より{missing}枚少なくなりました。\n読み込めた先頭からの連続範囲を結果として確定しました。動画ファイルが途中で終わっていないか、最終フレーム番号を確認してください。':
        'Analysis frames decoded from the video: {actual}, {missing} fewer than the expected {expected}.\nThe contiguous range decoded from the start was finalized as the result. Check whether the video file ends early, and check the final frame number.',
    'GPU失敗後のCPU再実行も完了できませんでした。入力と解析設定を確認してください。':
        'The CPU retry after the GPU failure also did not complete. Check the input and analysis settings.',
    'CPUで解析を完了できませんでした。入力と解析設定を確認してください。':
        'The CPU analysis did not complete. Check the input and analysis settings.',
    'GPU用実行環境の版が製品と一致しません。setup.batを再実行してください。':
        'The GPU runtime version does not match the installed version of SHINARI-2D. Run setup.bat again.',
    'GPU用の実行環境とGPUを確認しました。':
        'The GPU runtime and GPU were verified.',
    'CPUのみが指定されています。GPUの検出や起動は行いません。':
        "“CPU only” is selected. The GPU will not be detected or started.",
    '解析を中止しました。':
        "The analysis was canceled.",
    '解析画像の数が予定より多いため、結果を確定できません。':
        "There are more analysis frames than expected, so the results cannot be finalized.",
    'GPUで解析を完了できませんでした。GPU必須のためCPUへ切り替えません。':
        "The analysis could not be completed on the GPU. It will not switch to the CPU because “GPU required” is selected.",
    '{reason} GPU必須のため解析を開始しません。':
        "{reason} The analysis will not start because “GPU required” is selected.",
    '解析方法:': 'Analysis method:',
    '画像の動きを求める解析方法です。\n'
    'ZNCCは標準の局所照合です。研究モードでは、\n'
    'muDICも選べます。':
        'Select how image motion is measured.\n'
        'ZNCC is the standard local-matching method. Lab Mode also offers\n'
        'muDIC.',
    "下に表示した探索中心から、X・Yの各方向に探す半径（px）です。狭すぎると欠測や誤照合が生じます。\n逐次初期値更新で大域動き補償も使うと、前の解から探索中心を決められない点だけに全体移動の予測を使います。": "Search radius along each axis (px). Too small a radius can miss the match or select the wrong pattern.\nWith an incremental initial guess, global motion prediction (if enabled) supplies the center only when no prior estimate is available.",
    '周囲の点と食い違う飛びを止めました（照合し直し{rematched}回、欠測{held}回）。':
        "Suppressed jumps inconsistent with neighboring points ({rematched} rematched, {held} left missing).",
    '探索中心: 初期位置': 'Search center: initial position',
    '探索中心: 前回の追跡位置\n累積変位の上限ではありません':
        'Search center: last tracked position\nNot a limit on total displacement',
    '探索中心: 前の画像で求めた位置\n累積変位の上限ではありません':
        'Search center: position in the previous image\nNot a limit on total displacement',
    '探索中心: 全体移動からの予測位置\n累積変位の上限ではありません':
        'Search center: predicted position\nNot a limit on total displacement',
    '探索位置を準備中…': 'Preparing search positions…',
    '画像の模様を追跡し、移動・回転・拡大縮小に合わせて探索位置を用意します。\n'
    '固定参照・逐次参照・逐次初期値更新と併用できます。muDICでは利用できません。':
        "Tracks image patterns to prepare search positions that follow translation, rotation, and scaling.\nCan be combined with a fixed reference, incremental correlation, or the incremental initial guess. Unavailable with muDIC.",
    'ひずみを求める前に変位分布を滑らかにします。\n'
    '単位はグリッド間隔です。値を大きくするとノイズは\n'
    '減りますが、局所的なひずみ変化も弱まります。0で無効です。':
        "Smooth the displacement field before calculating strain.\nThe unit is the step size. Larger values reduce noise but also weaken\nlocalized strain changes. Set to 0 to disable.",
    'ひずみ計算に使う周囲の変位点の広さです。\n'
    '1は隣接点の差、3以上の奇数はN×N点を使います。\n'
    '大きいほどノイズは減りますが、細かな変化も平均化されます。':
        "Sets the neighborhood of displacement points used to calculate strain.\n1 uses adjacent-point differences; odd values of 3 or more use N×N points.\nLarger values reduce noise but also average out fine changes.",
    'ひずみの定義を選びます。工学ひずみは小変形向けです。\n'
    '大きな変形や回転を含む場合はGreen-Lagrangeまたは\n'
    '真ひずみを選びます。表示と各出力にも同じ定義を使います。':
        "Select the strain measure. Small strain is intended for small\ndeformation. Use Green-Lagrange or true strain for large deformation or\nrotation. The same measure is used in the display and every export.",
    '変位分布の不自然な細かな曲がりを抑えてから、\n'
    'ひずみを計算します。一様な変形や平行移動は保ちますが、\n'
    '強くしすぎると小さな局所変形も弱まります。':
        'Suppress small, irregular bends in the displacement field before calculating\n'
        'strain. Uniform deformation and translation are retained, but excessive\n'
        'regularization can weaken small localized deformation.',
    '値を大きくすると変位場を強く平滑化します。\n小さい値から始め、必要な変形まで弱まらないか確認してください。': 'Larger values smooth the displacement field more strongly.\nStart with a small value and check that the deformation of interest is retained.',
    '変位分布を表すB-spline曲面の制御点数です。\n'
    '多いほど細かな変形を表せますが、ノイズの影響と計算量が増えます。':
        'Sets the number of control points for the B-spline surface representing\n'
        'the displacement field. More points resolve finer deformation but increase\n'
        'noise sensitivity and computation.',
    '変位曲面の滑らかさを決めます。\n'
    '高いほど滑らかですが、端部の振動と計算量が増えます。':
        'Controls the smoothness of the displacement surface.\n'
        'Higher values are smoother but increase edge oscillation and computation.',
    '解析領域の各軸方向で変位とひずみを評価する点数です。\n'
    '多いほど出力点が密になりますが、計算量が増えます。':
        "Sets the number of points along each axis of the ROI at which\ndisplacement and strain are evaluated. More points produce denser output\nbut require more computation.",
    '反復計算を終了する変化量のしきい値です。\n'
    '小さいほど判定が厳しくなり、計算時間が増える場合があります。':
        'Sets the change threshold that ends the iterative calculation.\n'
        'Smaller values are stricter and may increase computation time.',
    '1画像に許す反復回数の上限です。\n'
    '増やすと収束する場合がありますが、計算時間も増えます。':
        'Sets the maximum number of iterations allowed for one image.\n'
        'Increasing it may help convergence but also increases computation time.',
    '円形に近い局所変形域の半径を画像上のピクセル数で入力します。\n'
    '撮影した変形域に合わせて指定してください。円形でない変形では目安の精度は未検証です。':
        "Enter the radius of a roughly circular local deformation region, in image pixels.\nSet it to match the deformation region in your images. The guideline has not been validated for noncircular deformation.",
    '局所変形の半径を何区間で表すかを指定します。\n'
    '小さい値はノイズに強く、大きい値は細かな変形を表しやすくなります。':
        'Sets how many spans represent the radius of the localized deformation.\n'
        'Smaller values resist noise; larger values represent finer deformation.',
    '円形に近い局所変形の半径と現在の解析領域から、\n'
    '制御点数などの幾何学的な出発値を計算して入力します。\n'
    '実測画像での精度は保証しません。既知の変形で確認してください。':
        "Calculate geometric starting values such as control-point counts from the\nradius of a roughly circular local deformation and the current ROI.\nAccuracy on measured images is not guaranteed; check against a known deformation.",
    '設定目安: 制御点 X{v}×Y{v2}（有効区間 X{sx}×Y{sy}）、B-spline {b_spline_order}次、各軸の評価点数 {mudic_seed}。\n'
    '区間幅 約{element_size_px:.0f}px。局所解析の比較値: サブセット 約{subset_size_px}px、グリッド間隔 約{step_size_px}px。（{roi_note}）':
        "Guideline: control points X{v}×Y{v2} (active spans X{sx}×Y{sy}), B-spline degree {b_spline_order}, {mudic_seed} evaluation points per axis.\nSpan size ≈{element_size_px:.0f} px. Local-analysis comparison values: subset ≈{subset_size_px} px, step size ≈{step_size_px} px. ({roi_note})",
    '放物線とガウスは相関ピークを近似し、サブピクセル位置を求めます。\nIC-GNは画像の反復照合によって変位を求めます。': 'Parabolic and Gaussian fits estimate subpixel positions from the correlation peak.\nIC-GN estimates displacement by iterative image matching.',
    'IC-GNで画像の中間位置の値を求める補間方法です。\nbspline5は5次、bspline3は3次のBスプラインを用います。': 'Interpolation methods for evaluating image values between pixels in IC-GN.\nbspline5 uses a quintic B-spline; bspline3 uses a cubic B-spline.',
    "二次はサブセット内の変位勾配の変化を表せます。並進・回転・一様変形のCPU検証では、\n逐次初期値更新ありで同じサイズ（33～57 px）を比べると、二次の変位誤差は一次の約1.9倍でした。": "Second order allows a varying displacement gradient. CPU tests used translation, rotation and uniform deformation.\nWith incremental initial guess and equal subsets (33–57 px), its displacement error was about 1.9 times that of first order.",
    "照合する正方形の一辺（px）です。大きくすると模様を追いやすくなりますが、局所的な変形を平均化します。": "Side length of the square matched at each point (px). A larger subset helps track the pattern but averages local deformation.",
    "隣り合う測定点の間隔（px）です。小さくすると測定点が増えます。": "Distance between adjacent measurement points (px). A smaller step gives more measurement points.",
    "IC-GNでは毎フレーム全点、放物線・ガウスでは前の解がない点や探索に失敗した点だけを、大きいサブセットから順に照合します。\nGPUは、対応条件を満たし、このPCでの動作確認に合格した場合に使えます。": "With IC-GN, every point uses the progressive search in every frame. With Parabolic or Gaussian fit, only points without a previous solution or whose search failed use it.\nGPU use requires supported settings and a successful GPU check on this PC.",
    '格子微分は周囲のサブセット変位からひずみを求めます。\nIC-GN勾配は各サブセットで求めた変位勾配を使います。': "“Displacement field” computes strain from neighboring subset displacements.\n“Subset shape function” uses the displacement gradients that IC-GN estimates within each subset.",
    '既知変位の画像などを用いて、推定方法による違いを確認してください。\n操作方法は詳細マニュアルの「サブピクセル補間」を参照してください。': "Compare estimation methods using images with known displacements.\nFor instructions, see “Subpixel registration” in the detailed manual.",
    '線形近似は小さな変形向けです。\n'
    '有限変形式は面内変形勾配から厚さ方向の伸びを求めます。\n'
    'どちらも局所体積保存と面外せん断なしを仮定します。':
        "The linear approximation is intended for small deformation.\nThe finite-deformation formula derives the out-of-plane stretch from the in-plane deformation gradient.\nBoth assume local volume preservation and no out-of-plane shear.",
    "execution_backend は 'cpu' または 'gpu' が必要です。":
        "execution_backend must be 'cpu' or 'gpu'.",
    '参照画像を別に指定するときにONにします。\n'
    '1枚はそのまま使い、複数枚は平均して画像ノイズを減らします。\n'
    '解析画像とは別のファイルやフォルダも選べます。':
        "Enable this to specify the reference image separately. One image is used\nas-is; multiple images are averaged to reduce image noise. You can also\nchoose a file or folder other than the one holding the analysis frames.",
    '参照画像を作る元データを選びます。\n'
    '「解析と同じ」では、現在の入力データから指定範囲を使います。':
        'Select the source used to create the reference image. “Same as input” uses\n'
        'the specified range from the current input data.',
    '参照画像に使う範囲の先頭番号です。最初の画像は0です。':
        'Sets the first image number used for the reference. The first image is 0.',
    '参照画像に使う範囲の終了番号です。この番号の直前まで使います。\n'
    '-1では末尾まで、開始0・終了50では0〜49の50枚を使います。':
        "Sets the end number of the reference range; images before this number are\nused. -1 means through the end. With start 0 and end 50, the 50 images 0–49 are used.",
    '参照画像を平均するときに使う間隔です。通常は1です。\n'
    '2では1枚おきに使います。':
        'Sets the interval between images averaged into the reference. Normally use 1;\n'
        '2 uses every other image.',
    '現在の設定で参照画像を作り、画面に表示します。':
        'Create the reference image with the current settings and show it on screen.',
    '周囲3×3（自身を含む9点）の変位中央値を使って外れ値を判定します。\n値を小さくすると検出が増えます。初期値は2.0です。': 'Detects outliers using the median displacement in a 3×3 neighborhood, including the point itself.\nSmaller thresholds detect more outliers. The default is 2.0.',
    '外れ値を置き換えるため、周囲の変位へ当てはめる曲面の次数です。\n'
    '高いほど細かな変化を表せますが、周囲のノイズにも合わせやすくなります。':
        'Sets the degree of the surface fitted to neighboring displacement when\n'
        'replacing an outlier. Higher values represent finer changes but can also\n'
        'follow neighboring noise.',
    '外れ値の置換に使う周囲の広さです。単位はグリッド間隔です。\n'
    '2では中心の周囲5×5点を使います。\n'
    '広げるほど安定しますが、局所変形は平均化されます。':
        "Sets the neighborhood used to replace an outlier, in units of the step size.\n2 uses a 5×5 neighborhood around the center. A larger neighborhood is\nmore stable but averages out localized deformation.",
    '周囲の広さ:': 'Neighborhood size:',
    'ヒートマップの配色だけを変更し、数値は変えません。\n'
    'Viridis、Cividis、SHINARI Blue Glowは明るさが\n'
    '値とともに変わるため、滑らかな分布を読み取りやすい配色です。\n'
    'JetとTurboは色の変化を強調し、暖色系は高い値を目立たせます。':
        'Changes only heatmap colors, not numeric values.\n'
        'Viridis, Cividis, and SHINARI Blue Glow vary brightness with value, making\n'
        'smooth distributions easier to read. Jet and Turbo emphasize color changes,\n'
        'while warm palettes make high values stand out.',
    '現在の表示モード、配色、範囲、透明度をそのまま動画へ出力します。\n'
    '再生倍率も反映します。\n'
    '保存先とファイル名は出力時に選べます。':
        'Export a video with the current display mode, colors, range, and opacity.\n'
        'Playback speed is also applied.\n'
        'Choose the destination and file name when exporting.',
    'ワンクリックで保存する画面画像と時系列グラフの保存先です。\n'
    '「選択...」で変更でき、次回起動時も同じ場所を使います。':
        "Sets the destination for one-click screen images and time-series graphs.\nUse “Choose…” to change it; the same location is used on the next launch.",
    '表示と各出力で使うひずみの定義です。\n'
    '工学ひずみは小変形、Green-Lagrangeと真ひずみは\n'
    '大きな変形や回転を含む場合に使います。\n'
    '解析済み結果も、解析時のひずみ源（保存済みのサブセット内勾配または\n'
    '変位格子）を保って再計算し、切り替えます。':
        "Selects the strain measure used for display and every export. Small\nstrain is for small deformation; use Green-Lagrange or true strain for large\ndeformation or rotation. Existing results are switched by recalculating from\nthe strain source used during analysis: stored within-subset gradients or the\ndisplacement grid.",
    'AVI エクスポート': 'AVI export',
    '\n  ⚠ 出力速度の上限 ({max_fps:.0f}枚/秒) に合わせて自動調整しました。\n'
    '     希望 {desired_fps:.1f}枚/秒 → 出力 {out_fps:.1f}枚/秒\n'
    '     フレーム間引き {skip} → 自動調整後 {eff_skip}\n'
    '     再生時間は画面表示と同じです。\n':
        '\n  ⚠ Automatically adjusted to the output-rate limit '
        '({max_fps:.0f} images/s).\n'
        '     Requested {desired_fps:.1f} images/s → output '
        '{out_fps:.1f} images/s\n'
        '     Frame interval {skip} → adjusted {eff_skip}\n'
        '     Playback duration remains the same as on screen.\n',
    "同時に解析する入力の数です。1では1件ずつ解析します。\nこのPCでは最大{max_w}件を選べます（物理コア{phys}、メモリ{ram:.0f}GB）。\n増やすと処理が速くなる場合がありますが、使用メモリも増えます。": "Number of inputs to analyze concurrently. Select 1 to process one at a time.\nMaximum on this PC: {max_w} (physical cores: {phys}, memory: {ram:.0f} GB).\nA higher value may speed up processing but also uses more memory.",
    '解析設定エラー': 'Analysis settings error',
    '実行中に最適化の入力条件が変わったため、今回の結果はすべて破棄しました。':
        'The optimization inputs changed while the run was active, so all '
        'results from this run were discarded.',
    '有効': 'Enabled',
    '解析中: muDIC / 制御点 {nx}×{ny} / B-spline {degree}次 / '
    '各軸の評価点数 {seed} / 逐次参照 {reference_label}':
        'Analyzing: muDIC / {nx}×{ny} control points / B-spline degree {degree} / '
        '{seed} evaluation points per axis / incremental correlation: {reference_label}',
    '解析中: {method} / サブセット {subset_size}px / '
    'グリッド間隔 {step_size}px / 探索幅 {search_range}px / '
    '逐次参照 {reference_label}':
        "Analyzing: {method} / subset {subset_size} px / step size {step_size} px / search range {search_range} px / incremental correlation: {reference_label}",
    '{n_subsets}サブセット × {n_frames}フレーム':
        '{n_subsets} subsets × {n_frames} frames',
    '**{verdict}** — 推奨: **サブセット {subset}×{subset} px**':
        "**{verdict}** — Recommendation: **subset {subset}×{subset} px**",
    '開始サブセット [px]:': 'Initial subset [px]:',
    '縮小幅 [px]（偶数）:': 'Reduction step [px] (even):',
    '成分「{field}」を取得できないか、サブセット位置（行 {row}, 列 {col}）が解析範囲外です。解析範囲内のサブセットまたは別の成分を選択してください。':
        "Could not get the component “{field}”, or the subset (row {row}, column {col}) is outside the ROI. Select a subset inside the ROI or another component.",
    '時間': 'Time',
    'フレーム番号': 'Frame number',
    '外向き': 'Outward',
    '内向き': 'Inward',
    '右上': 'Upper right',
    '左上': 'Upper left',
    '左下': 'Lower left',
    '右下': 'Lower right',
    '右': 'Right',
    '左中央': 'Center left',
    '右中央': 'Center right',
    '下中央': 'Lower center',
    '上中央': 'Upper center',
    '中央': 'Center',
    'フレーム —': 'Frame —',
    'フレーム {absolute} / {last_abs}{time_part}':
        'Frame {absolute} / {last_abs}{time_part}',
    'フレーム {start_abs} / {last_abs}':
        'Frame {start_abs} / {last_abs}',
    'フレーム {current} / {total}': 'Frame {current} / {total}',
    '最小:': "Min:",
    '最大:': "Max:",
    '解析範囲（ROI）': "Region of interest (ROI)",
    '左端 X:': 'Left X:',
    '上端 Y:': 'Top Y:',
    '幅:': 'Width:',
    '高さ:': 'Height:',
    '基準画像番号:': "Image index:",
    '測定範囲を選択': 'Select measurement region',
    "補正範囲を選択": "Select correction region",
    '画像処理画面で設定と入力を読み込み直してください。':
        'Reload the settings and input in the image-processing window.',
    '動画・TIFF (*.avi *.mp4 *.mov *.mkv *.tif *.tiff);;すべてのファイル (*)':
        'Videos and TIFF (*.avi *.mp4 *.mov *.mkv *.tif *.tiff);;All files (*)',
    'JSONファイル (*.json);;すべてのファイル (*)':
        'JSON files (*.json);;All files (*)',
    'JSONファイル (*.json);;すべてのファイル (*.*)':
        'JSON files (*.json);;All files (*.*)',
    'JSONファイル (*.json)': 'JSON files (*.json)',
    'SHINARI-2Dプロジェクト (*.dicproj);;すべてのファイル (*)':
        'SHINARI-2D projects (*.dicproj);;All files (*)',
    '画像・動画 (*.tif *.tiff *.png *.jpg *.jpeg *.bmp *.avi *.mp4 *.mov *.mkv);;すべてのファイル (*)':
        'Images and videos (*.tif *.tiff *.png *.jpg *.jpeg *.bmp *.avi *.mp4 *.mov *.mkv);;All files (*)',
    '最初の画像を描画できませんでした。\n表示項目と入力範囲を確認してから、もう一度実行してください。':
        'The first image could not be rendered.\nCheck the display field and input range, then try again.',
    '値域: 最小={d_min:.4g}  平均={d_mean:.4g}  最大={d_max:.4g}':
        'Range: min={d_min:.4g}  mean={d_mean:.4g}  max={d_max:.4g}',
    '{n_out}枚 / {out_fps:.1f} fps': 'Images: {n_out} / {out_fps:.1f} fps',
    'ステータス: ✓ 適用済み（{n}枚）': 'Status: ✓ Applied ({n} images)',
    'ステータス: ⚠ 遮断周波数を下げて適用（{n}枚）':
        'Status: ⚠ Applied with a lowered cutoff ({n} images)',
    'ステータス: ⚠ 遮断周波数を下げて適用（プロジェクトから復元、{n}枚）':
        'Status: ⚠ Applied with a lowered cutoff (restored from project, {n} images)',
    "ローパスの遮断周波数{requested:g} Hzは、ナイキスト周波数{nyquist:g} Hz（サンプリング周波数{fps:g} Hzの半分）の99%を超えるため、{used:.4g} Hzで計算しました。": "The {requested:g} Hz low-pass cutoff exceeds 99% of the {nyquist:g} Hz Nyquist frequency (half the sampling frequency of {fps:g} Hz), so {used:.4g} Hz was used.",
    'ローパス{requested:g} Hz→{used:.4g} Hzで計算（ナイキスト{nyquist:g} Hz）':
        'Low-pass {requested:g} Hz → computed at {used:.4g} Hz (Nyquist {nyquist:g} Hz)',
    '（遮断周波数を下げて計算）': ' (calculated with a lowered cutoff)',
    '並列実行中（{n_workers}並列、0/{v} 完了）…':
        'Running in parallel ({n_workers} workers, 0/{v} complete)…',
    'TIFF画像または動画ファイルを開く': 'Open a TIFF image or video file',
    '画像・動画 (*.tif *.tiff *.avi *.mp4 *.mov *.mkv);;TIFF画像 (*.tif *.tiff);;動画 (*.avi *.mp4 *.mov *.mkv);;すべてのファイル (*.*)':
        'Images and videos (*.tif *.tiff *.avi *.mp4 *.mov *.mkv);;TIFF images (*.tif *.tiff);;Videos (*.avi *.mp4 *.mov *.mkv);;All files (*.*)',
    '別の書き出し処理を実行中です。\n進行中の処理を完了または中止してから、もう一度実行してください。':
        "Another export is already running.\nWait for it to finish or cancel it, then try again.",
    'TIFF画像 (*.tif *.tiff)': 'TIFF images (*.tif *.tiff)',
    'AVI動画 (*.avi)': 'AVI video (*.avi)',
    '一括処理': 'Batch processing',
    "プレビュー処理の完了を待っています。完了後、もう一度画面を閉じてください。": "Waiting for the preview to finish. Close the window again after it finishes.",
    '書き出しを停止中です。現在の画像の処理が終わってから、もう一度画面を閉じてください。':
        'The export is still stopping. Wait for the current image to finish, then close the window again.',
    '一括処理を実行中です。一括処理の画面で中止してから、もう一度画面を閉じてください。':
        'Batch processing is still running. Stop it in the batch window, then close this window again.',
    '画像を書き出し中: {cur}/{total}': 'Exporting images: {cur}/{total}',
    '入力と出力フォルダは同じ場所または親子関係にできません。':
        'The input and output folders cannot be the same or nested.',
    '出力先 {dest} が入力または他の出力 {src} と重なっています。\n別の出力先を選んでください。':
        'The destination {dest} overlaps the input or another destination {src}.\nChoose a different destination.',
    '画像を読み込めませんでした: {path}\nファイルの場所・アクセス権・画像形式を確認してください。':
        'Could not read the image: {path}\nCheck the file location, access permissions, and image format.',
    '有限ひずみキャッシュを開始できない状態のため':
        "The finite-strain cache could not be started in the current state",
    '出力先は既存の画像処理キャッシュではないため、上書きできません。':
        'The destination is not an existing image-processing cache and cannot be overwritten.',
    '処理済み画像の一覧を検証できませんでした。':
        'The processed-image inventory could not be verified.',
    '複数ファイルの書き出し先は同じフォルダ内に指定してください。':
        'Choose destinations in the same folder for a multi-file export.',
    '書き出し先には通常ファイルだけを指定できます: {path}':
        'Only regular files can be used as export destinations: {path}',
    'プレビュー処理が完了してから書き出してください。':
        'Wait for the preview to finish before exporting.',
    '撮影速度:': "Frame rate:",
    'ログ保存なし': 'File logging unavailable',
    '動作記録を保存できませんでした。アプリは使用できます。\n一時保存先の空き容量と書き込み権限を確認してください。':
        'The activity log could not be saved. You can still use the app.\nCheck the free space and write permissions of the temporary folder.',
    '実行に必要な部品を読み込めませんでした。\nアプリを閉じて setup.bat を実行し、環境を修復してください。':
        'A required application component could not be loaded.\nClose the app and run setup.bat to repair its environment.',
    '起動の準備を完了できませんでした。\nsetup.bat を再実行し、表示される原因と対処方法を確認してください。':
        'The app could not finish preparing to start.\nRun setup.bat again and follow the explanation and next steps shown there.',
    '起動できませんでした': 'Could not start',
    '画像の{page}枚目を読み込めませんでした。\nファイルの破損や保存形式を確認し、別のTIFF形式で保存し直してください。':
        'Could not read image {page}.\nCheck for a damaged or unsupported file and save it again in another TIFF format.',
    "出力先フォルダを連番TIFFの保存先として使用できません。\n空のフォルダを選んでください。": "This folder cannot be used to save the TIFF sequence.\nChoose an empty folder.",
    '出力先が入力または他の出力と重なっています。\n元画像を保護するため、別の出力先を選んでください。':
        'The destination overlaps an input or another output.\nChoose a different destination to protect the source images.',
    'フォルダ {folder} は空ではありません。\n既存の連番画像を完成した画像一式へ置き換えます。続行しますか？':
        'The folder {folder} is not empty.\nThe existing image sequence will be replaced with the completed new sequence. Continue?',
    '書き出しを中断しました。不完全な出力は破棄し、既存の保存先は変更していません。':
        "Export canceled. Incomplete output was discarded and the existing destinations were not changed.",
    'CPUで解析: {reason}': 'Running on the CPU: {reason}',
    'GPUの結果を破棄してCPUで解析: {reason}': 'GPU results discarded; running on the CPU: {reason}',
    '解析方法「{method}」はGPUの対象外です。': 'The analysis method “{method}” is not supported on the GPU.',
    '［逐次参照更新］はGPUの対象外です。': "“Incremental correlation” is not supported on the GPU.",
    '［大域動き補償］はGPUの対象外です。': "“Global motion prediction” is not supported on the GPU.",
    '［適応参照更新］はGPUの対象外です。': "“Adaptive reference update” is not supported on the GPU.",
    '段階的解析と［逐次初期値更新］の併用はGPUの対象外です。': "Progressive analysis with “Incremental initial guess” is not supported on the GPU.",
    '選択した補間方法はGPUの対象外です。': "The selected subpixel method is not supported on the GPU.",
    'IC-GN 補間「{interp}」はGPUの対象外です。': 'The IC-GN interpolation “{interp}” is not supported on the GPU.',
    'IC-GNの詳細設定の値が範囲の外です。': "An advanced IC-GN setting is outside the supported range.",
    '選択したGPU計算方式には対応していません。': 'The selected GPU calculation mode is not supported.',
    'この画像の型（{dtype}）はGPUの対象外です。': "This pixel type ({dtype}) is not supported on the GPU.",
    '参照画像の配列の形に対応していません。': 'The array shape of the reference image is not supported.',
    'サブセット{S} px・探索範囲{R} pxはGPUの作業領域に収まりません。\n探索範囲を{Rmax} px以下にするとGPUを使えます。': "A {S} px subset with a {R} px search range does not fit the GPU work area.\nTo use the GPU, set the search range to {Rmax} px or less.",
    'サブセット{S} px・探索範囲{R} pxはGPUの作業領域に収まりません。\nサブセットを105 px以下にするとGPUを使えます。': "A {S} px subset with a {R} px search range does not fit the GPU work area.\nTo use the GPU, set the subset to 105 px or less.",
    '解析する画像がありません。': 'There are no images to analyze.',
    '解析量が小さく、GPUの起動時間の方が長くなる見込みです。': 'The analysis is small, and starting the GPU would take longer than it saves.',
    'このPCにはGPU用の実行環境がありません。': 'This PC has no GPU runtime.',
    'GPU用プログラムが不完全です。\nSHINARI-2Dを閉じて setup.bat を実行してください。': 'The GPU program is incomplete.\nClose SHINARI-2D and run setup.bat.',
    'このPCはGPUの確認が済んでいません。\nSHINARI-2Dを閉じて setup.bat を実行すると確認します。': 'The GPU has not been checked on this PC.\nClose SHINARI-2D and run setup.bat to check it.',
    'GPUの確認記録がこの版と一致しません。\nSHINARI-2Dを閉じて setup.bat を実行すると確認し直します。': 'The GPU check record does not match this version.\nClose SHINARI-2D and run setup.bat to repeat the check.',
    '起動後に製品が更新されました。\nSHINARI-2Dを再起動するとGPUを使えます。': 'The product was updated after it started.\nRestart SHINARI-2D to use the GPU.',
    'このPCのGPU確認で次が不合格です: {capability}\nsetup.bat の表示で結果を確かめてください。': 'The GPU check on this PC failed for: {capability}\nSee the result that setup.bat prints.',
    # Part of a GPU capability name (IC-GN with icgn_shape="quadratic").
    '二次形状関数': 'Second-order shape function',
    'このPCではIC-GN 補間「{interp}」のCPUとGPUの計算が一致しません。': 'On this PC the CPU and GPU calculations of the IC-GN interpolation “{interp}” do not match.',
    'GPUの起動確認が2分以内に終わりませんでした。\n時間をおいて再試行するか、CPUを明示して解析してください。': "The GPU start-up check did not finish within 2 minutes.\nTry again later, or select “CPU only” to analyze on the CPU.",
    'GPU用の実行環境を確認できません。\nSHINARI-2Dを閉じて setup.bat を実行してください。': 'The GPU runtime could not be verified.\nClose SHINARI-2D and run setup.bat.',
    'GPUまたはGPU用の実行環境が確認時と違います。\nSHINARI-2Dを閉じて setup.bat を実行してください。': 'The GPU or its runtime differs from the one that was checked.\nClose SHINARI-2D and run setup.bat.',
    'ほかのSHINARIの解析がGPUを使用中です。\n終了後に再実行してください。': 'Another SHINARI analysis is using the GPU.\nRun again when it finishes.',
    'GPU用の実行環境の版が製品と一致しません。\nSHINARI-2Dを閉じて setup.bat を実行してください。': 'The GPU runtime version does not match the product.\nClose SHINARI-2D and run setup.bat.',
    '{frame}枚目に模様の弱い探索窓がありました。\n解析範囲から無地の部分を外すとGPUで完走しやすくなります。': "Frame {frame} had a search window with too little texture.\nExcluding plain areas from the ROI helps the GPU finish.",
    'このGPUの作業領域にサブセットと探索範囲が収まりません。': 'The subset and search range do not fit the work area of this GPU.',
    'GPUのメモリが足りません。\n点数を減らす（間隔を広げる）か、サブセットを小さくしてください。': "The GPU does not have enough memory.\nReduce the number of points by increasing the step size, or use a smaller subset.",
    'GPUの計算を開始できませんでした。\n続く場合は setup.bat を実行し、ログを添えて報告してください。': "The GPU calculation could not start.\nIf this continues, run setup.bat and report it with the log.",
    'GPUの計算が{frame}枚目で失敗しました。\n続く場合はログを添えて報告してください。': "The GPU calculation failed at frame {frame}.\nIf this continues, report it with the log.",
    '先の件でGPUが故障と判定されたため、残りはCPUで実行します。': 'An earlier job found a GPU fault, so the remaining jobs run on the CPU.',
    "muDICの結果には相関係数がありません。": "muDIC results have no correlation coefficients.",
    "{columns} 列・概算 {size:.2f} MB（参照行を含む）": "{columns} columns, about {size:.2f} MB (including the reference row)",
    "ひずみ測度: {measure}": "Strain measure: {measure}",
    "サブセット別 CSV の保存先を選択": "Choose a destination for the per-subset CSV",
    "主軸方向": "Principal direction",
    "保存": "Save",
    "全サブセットの変位・ひずみ・相関係数から、成分と出力状態を選びます。\n研究モードで時系列推定が計算済みなら、その結果も選べます。": "Choose components and an output state for displacement, strain, and correlation at every subset.\nIn Lab Mode, a calculated time-series estimate is also available.",
    "出力状態": "Output state",
    "取消し": "Cancel",
    "成分選択": "Selected components",
    "派生ひずみ": "Derived strain",
    "生": "Raw",
    "相関係数": "Correlation coefficient",
    "値域: 最小={d_min:.4g}  平均=—  最大={d_max:.4g}": "Range: min={d_min:.4g}  mean=—  max={d_max:.4g}",
    "主軸の向きが打ち消し合うため、平均方向を定められません。": "The principal-axis directions cancel, so their mean direction is undefined.",
}

# Later entries. A key repeated here replaces its translation above.
EN.update({
    "解析結果の保存先を選択してください。": "Choose a destination for the analysis results.",
    "編集した内容は未送信です。受付番号は前回送信した内容のものです。": "The edited report has not been sent. The receipt number belongs to the previous submission.",
    "前回送信した内容の受付番号。選択してコピーできます。": "Receipt number for the previous submission. You can select and copy it.",
    "画像 {name}: {reason}": "Image {name}: {reason}",
    "返信先メール（任意）": "Reply email (optional)",
    "正方形近傍の半径 r です。近傍の大きさは (2r+1)×(2r+1) 画素です。": "Radius r of a square neighborhood, measuring (2r+1)×(2r+1) pixels.",
    "TIFF (*.tif *.tiff);;すべて (*.*)": "TIFF (*.tif *.tiff);;All files (*.*)",
    "{done} / {total}枚（フレーム {index}）": "{done} / {total} images (frame {index})",
    "入力系列を含む親フォルダ": "Parent folder containing input sequences",
    "短波長応答": "Short-wavelength response",
    "報告窓口の設定を確認できないため送信できません。\n入力を控え、配布元に窓口の設定を確認してください。": "The report cannot be sent because the feedback service configuration could not be verified.\nKeep a copy of your report and ask the distributor to check the configuration.",
    "推定 {integrated}/{total}（測定点×画像） / 情報不足 {insufficient} / 欠測 {invalid}\n生の変位を保持: 端部 {edge} / 補正量>2.0 px {fallback}（{fallback_frames}枚）": "Estimated {integrated}/{total} (points × images) / insufficient information {insufficient} / missing {invalid}\nRaw displacement retained: edges {edge} / correction > 2.0 px {fallback} (images: {fallback_frames})",
    "補正の閾値と安定化定数は、有限の正の値にしてください。": "Use finite positive values for the correction threshold and stabilization constant.",
    "サブセット幅・グリッド間隔・探索半径は整数で指定してください。": "Specify the subset size, step size, and search range as integers.",
    "サブセット幅とグリッド間隔は1以上、探索半径は0以上にしてください。": "Use a subset size and step size of at least 1, and a search range of at least 0.",
    "解析の追加設定は辞書形式で指定してください。": "Specify additional analysis settings as a dictionary.",
    "解析結果がありません。解析を完了してから書き出してください。": "No analysis results are available. Complete the analysis before exporting.",
    "注意事項がある結果が{count}件あります。一覧の「保存完了（注意あり）」へマウスを重ねると理由を確認できます。": "Results with warnings: {count}. Hover over “Saved (with warning)” in the list to see the reasons.",
    "上書き確認": "Confirm overwrite",
    "{path} を上書きしますか？": "Overwrite {path}?",
    "TIFFの出力先を選択（空または置換可能な連番TIFFのみ）": "Choose a TIFF destination (empty, or containing only a replaceable TIFF sequence)",
    "段階的解析の開始サブセット・縮小幅・局所探索半径を確認してください。": "Check the initial subset, reduction step, and local search radii for progressive analysis.",
    "ハンペルフィルタ": "Hampel filter",
    "同梱サンプルを読み込みました: {name}（数式で与えた変位から、体積一定を仮定して推定した奥行き方向ひずみを表示）": "Loaded the bundled sample: {name} (showing the out-of-plane strain estimated from formula-defined displacement, assuming constant volume).",
    "開始サブセットは最終サブセットより大きい奇数にしてください。": "Use an odd initial subset size larger than the final subset.",
    "小さい半径から順に探索し、探索端にピークが残る場合は次の半径で再探索します。": "Radii are tried from the smallest upward; if the peak remains at the search edge, the next radius is used.",
    "ZNCC・固定参照で使用できます。": "Available with ZNCC and a fixed reference.",
    "サブピクセルは放物線・ガウス・IC-GNから選びます。\nGPUは、対応条件を満たし、このPCでの動作確認に合格した場合に使えます。": "Choose Parabolic fit, Gaussian fit, or IC-GN for subpixel registration.\nGPU use requires supported settings and a successful GPU check on this PC.",
    "入力: {source}": "Input: {source}",
    "○は探索範囲未確認": "○: search range not verified",
    "同梱サンプルを開けませんでした。アプリは使用できます。次回起動時に再試行します。": "Could not open the bundled sample. You can still use the app. It will be retried at the next startup.",
    "同梱サンプルを表示しましたが、表示済み状態を保存できませんでした。次回起動時にも開く可能性があります。": "The bundled sample was displayed, but the app could not record that it was shown. It may open again at the next startup.",
    "予期しない問題で処理を完了できませんでした。\n再実行しても解決しない場合は、メイン画面の［ヘルプ］メニューの［不具合報告・要望…］から操作手順と表示内容を送ってください。": "An unexpected problem prevented the operation from completing.\nIf retrying does not help, use “Report a bug or request a feature…” in the Help menu of the main window to report the steps and displayed message.",
    "解析を完了できませんでした。\n入力データと解析設定を確認し、解決しない場合は、メイン画面の［ヘルプ］メニューの［不具合報告・要望…］から操作手順と表示内容を送ってください。": "The analysis could not be completed.\nCheck the input and analysis settings; if the problem persists, use “Report a bug or request a feature…” in the Help menu of the main window to report the steps and displayed message.",
    "出力を完了できませんでした。\n出力設定と保存先を確認し、解決しない場合は、メイン画面の［ヘルプ］メニューの［不具合報告・要望…］から操作手順と表示内容を送ってください。": "The export could not be completed.\nCheck the export settings and destination; if the problem persists, use “Report a bug or request a feature…” in the Help menu of the main window to report the steps and displayed message.",
    "画像の展開に必要な部品がありません。\nアプリを閉じて setup.bat を実行し、起動し直してください。": "A component required to decode the image is missing.\nClose the app, run setup.bat, and restart it.",
    "{bits} bitのTIFF画像を元の値で読めないため、読み込みを止めました。\nアプリを閉じて setup.bat を実行し、起動し直してください。": "Could not read the {bits}-bit TIFF image with its original values, so loading stopped.\nClose the app, run setup.bat, and restart it.",
    "処理が完了してから入力を開き直してください。": "Wait for processing to finish, then open the input again.",
    "既存のログファイルには追記します。": "Appends to the log file if it already exists.",
    "中止を受け付けました。実行中の系列が終わるまで待ちます。": "Cancellation requested. Waiting for the running sequences to finish.",
    "中止を受け付けました。現在の画像処理の区切りまで待ちます。": "Cancellation requested. Waiting for the current image preprocessing to reach a stopping point.",
    "時系列推定に必要な相関値がありません": "Correlation values required for time-series estimation are unavailable",
    "相関重み付き時系列推定（研究モード）": "Time-series estimation (Lab Mode)",
    "相関重み付き時系列推定を使用": "Use time-series estimation",
    "時系列推定を計算": "Run time-series estimation",
    "(保存済みの設定なし)": "(no saved settings)",
    "参照画像を読み込めません。入力画像を確認してから再実行してください。": "The reference image could not be read. Check the input images and try again.",
    "書き出し前の状態へ自動復元できませんでした。\n保存先の復旧用ファイルを残し、一時フォルダのshinari/shinari.logを添えて報告してください。": "The state before export could not be restored automatically.\nKeep the recovery files at the destination and report the problem with shinari/shinari.log from the temporary folder.",
    "処理済み画像を保護できません。別の処理の終了後に再実行してください。": "The processed images could not be protected. Wait for the other process to finish, then try again.",
    "保存先を別の処理が使用しています。その処理の終了後に書き出し直してください。": "Another process is using the destination. Wait for it to finish, then export again.",
    "解析は完了しましたが、CPUの終了処理に失敗しました。アプリを再起動してください。": "Analysis completed, but CPU cleanup failed. Restart the app.",
    "局所的なコントラスト強調を抑える制限値です。\nCLAHEの値で、他ソフトの制限値とは尺度が異なる場合があります。\n値が大きいほど制限が緩くなり、ノイズも強調されることがあります。": "Limit on local contrast enhancement.\nThis is a CLAHE value; its scale may differ from that in other software.\nLarger values relax the limit and may amplify noise.",
    "図の数値または目盛り書式を確認してください。": "Check the numeric figure settings or the tick-label format.",
    "Cividis（色覚多様性配慮）": "Cividis (designed for color vision accessibility)",
    "画像番号は0から始まり、終了番号の画像は含みません。": "Image indices start at 0. The image at the end index is excluded.",
    "先頭から末尾までの時間間隔は（枚数−1）/サンプリング周波数です。": "The interval from the first image to the last is (image count − 1) / sampling frequency.",
    "解析プロジェクトは保存しましたが、CSVの一部または全部を保存できませんでした。\nCSVの設定と保存先を確認し、保存済みプロジェクトから再出力してください。": "The analysis project was saved, but some or all CSV files could not be saved.\nCheck the CSV settings and destination, then export again from the saved project.",
    '全体値は、ひずみの真値がある{count}種類の変形（短波長・中波長・長波長と局所3種）を同じ重みで平均した値です。真のひずみが0の一様移動2種類は含めません。ノイズありは変形ごとに3試行です。ひずみ誤差は真値のひずみ大きさの95百分位（下限10⁻⁵）で正規化し、0から1へ制限します。解析失敗は1として残します。':
        "The overall value is the equal-weight average over the {count} deformations that have a ground-truth strain (short, medium, and long wavelengths and three local deformations). The two uniform translations, whose ground-truth strain is 0, are not included. “With noise” uses three trials per deformation. Strain error is normalized by the 95th percentile of the ground-truth strain magnitude (floor 10⁻⁵) and limited to 0–1. Analysis failures are kept as 1.",
    "入力に使えない制御文字が含まれています。\n該当する文字を取り除いてから送信してください。": "The input contains unsupported control characters.\nRemove those characters before sending.",
    "保存先に未復旧の作業があります。\n別のフォルダへ保存し、保存先の作業フォルダを残して不具合報告してください。": "The destination contains unfinished recovery work.\nSave to another folder, keep the working folder at the original destination, and report the issue.",
    "書き出し中に、保存先の同じ名前の出力が別の処理で変更されたため、書き出しを完了できませんでした。\n保存先の内容を確認して、やり直してください。上書き前の出力は、名前の末尾に「.recovered」が付いて残ることがあります。": "The export could not be completed because another process changed an output with the same name in the destination during the export.\nCheck the contents of the destination and try again. The output from before the overwrite may remain with “.recovered” added to the end of its name.",
    "出力を保存先へ確定中…": "Finalizing the output in the destination…",
    "{n_success} / {n_total} 件のプロジェクトを保存しました。\n処理済み: {done} / {total} フレーム\n保存先: {v}\n集計されていない処理の出力が残る場合があります。保存先を確認してください。": "Projects saved: {n_success} of {n_total}.\nFrames processed: {done} / {total}\nDestination: {v}\nOutput from work not included in this count may remain. Check the destination.",
    'IC-GNは逆合成ガウス・ニュートン法です。bspline3は3次、bspline5は5次のBスプライン補間です。サブセットは比較する画像領域、グリッド間隔は測定点の間隔で、単位は画素です。': "IC-GN is the inverse compositional Gauss-Newton method. bspline3 uses third-degree B-spline interpolation; bspline5 uses fifth-degree B-spline interpolation. The subset is the image region being compared, and the step size is the distance between measurement points, both in pixels.",
    "入力画像の内容を確認中…": "Checking input image contents…",
    "処理済み画像の内容を確認中…": "Checking processed image contents…",
    "入力画像の変更を確認中…": "Checking for changes to input images…",
    "書き出した画像の内容を確認中…": "Checking exported image contents…",
    "記録なし": "Not recorded",
    "時間窓と遮断周波数に共通の推奨値はありません。計算後は、生の結果と比較してください。": "No temporal window or cutoff frequency is recommended for all cases. Compare the calculated result with the raw results.",
    "現在の生の結果から時系列推定を計算できるようにします。画像を再照合せず、相関ピークも選び直さないため、選択済みの誤った位置を直接修復する機能ではありません。チェックを入れただけでは計算せず、下の計算ボタンを押します。既定はOFFです。": "Enables time-series estimation from the current raw results. It neither rematches images nor reselects correlation peaks, so it cannot directly repair an already selected incorrect position. Selecting this option does not calculate anything; press the calculation button below. It is off by default.",
    "各解析フレームで求めた生の横・縦変位と相関値を使います。後処理・補正と時系列フィルタの結果は入力にしません。推定結果と一緒に表示される相関値は元の画像照合の値で、時系列推定の信頼度ではありません。": "Uses each analyzed frame’s raw horizontal and vertical displacements and correlation value, before correction or time-series filtering. The correlation shown with the estimate describes the original image match, not confidence in the estimate.",
    "現在の生の結果から、生の結果とは別の時系列推定結果を計算します。画像を再照合せず、相関ピークも選び直しません。結果は計算完了後に利用でき、中止した場合も生の結果は変わりません。": "Calculates a separate time-series estimate from the current raw results. Images are not rematched and correlation peaks are not reselected. Results become available after calculation completes; cancellation leaves the raw results unchanged.",
    "時系列推定結果が未計算か古いため、生の結果へ戻しました。": "The time-series estimate is missing or stale, so the display returned to the raw results.",
    "{name}: 相関重み付き時系列推定を使うには、サンプリング周波数が0より大きい必要があります。現在値: {fps} Hz": "{name}: Correlation-weighted time-series estimation requires a positive sampling frequency. Current value: {fps} Hz",
    "{name}: 相関重み付き時系列推定で残す変化の速さの上限（遮断周波数）は、サンプリング周波数の半分より小さくしてください。現在値: {cutoff} Hz、上限: {limit} Hz未満": "{name}: Set the cutoff frequency for correlation-weighted time-series estimation below half the sampling frequency. Current value: {cutoff} Hz; limit: below {limit} Hz",
    "ノイズなし": "Without noise",
    "ノイズあり": "With noise",
    "待機・処理中": "Queued or processing"
})

# Finite intensity overflow is not an original NaN/Inf replacement.
EN.update({
    '画像の有限な画素値が float32 で扱える範囲を超えています。\nfloat32 で扱える値に変換した画像を用意してから、もう一度解析してください。': 'Finite image intensities exceed the range supported by float32.\nPrepare images converted to values representable in float32, then run the analysis again.',
    '画像の値が明るさの変換で扱える範囲を超えました。\n入力画像と補正値を確認してから、もう一度解析してください。': 'Image intensities overflowed during the intensity transform.\nCheck the input images and correction values, then run the analysis again.',
})

# Arrays mapped from a project file are checked against their CRC-32 after opening.
EN.update({
    'プロジェクトの破損': 'Damaged project',
    '{name} の一部が壊れています（照合値が一致しません）。\n表示や出力の値が正しくない可能性があります。バックアップから開き直してください。': 'Part of {name} is damaged (its checksums do not match).\nDisplayed and exported values may be wrong. Reopen the project from a backup.',
})

# Relinking moved source images to restored project results.
EN.update({
    "元画像の場所を選ぶ…": "Locate source images…",
    "移動先のフォルダ（動画・TIFF はファイル）を選ぶと、\n結果を残したまま元画像の背景と再解析が使えます。": "Select the moved folder (or the file for video/TIFF)\nto use the source images as the background and for re-analysis, keeping the results.",
    "元画像なし: {name}\n結果 {n} フレーム・背景なし": "Source missing: {name}\nResults: {n}, no background",
    "元画像なし: {name}\n結果 {n} フレーム・背景は参照画像": "Source missing: {name}\nResults: {n}, reference image as background",
    "元画像のフォルダを選ぶ（{name}）": "Select the source image folder ({name})",
    "元画像のファイルを選ぶ（{name}）": "Select the source file ({name})",
    "元画像の場所": "Source image location",
    "元画像の場所を更新しました: {name}（結果の枚数より {k} フレーム多い入力です。上書き保存で新しい場所を記録します）": "Source location updated: {name} (extra input frames beyond the results: {k}; Save to record the new location)",
    "元画像の場所を更新しました: {name}（上書き保存で新しい場所を記録します）": "Source location updated: {name} (Save to record the new location)",
    "元画像が見つかりません": "Source images not found",
    "{name} が記録された場所にありません。\n移動先を選ぶと、元画像の背景と再解析が使えるようになります。": "{name} is not at the recorded location.\nLocate it to use the source images as the background and for re-analysis.",
    "場所を選ぶ…": "Locate…",
    "結果のみ表示": "Show results only",
    "元画像が見つからないため、解析できません。\n［入力］タブの［元画像の場所を選ぶ…］で場所を指定してください。": "Analysis cannot start because the source images were not found.\nLocate them with “Locate source images…” on the “Input” tab.",
    "元画像が見つからないため、最適化できません。\n［入力］タブの［元画像の場所を選ぶ…］で場所を指定してください。": "Optimization cannot start because the source images were not found.\nLocate them with “Locate source images…” on the “Input” tab.",
    "元画像として使う": "Use as source images",
    "結果を破棄して開く": "Discard results and open",
    "選んだ入力は、表示中の結果の元画像と一致しません。\n結果を破棄して、この入力を開きますか？": "The selected input does not match the source of the displayed results.\nDiscard the results and open this input?",
    "プロジェクト読込: {name}（{v} フレーム、元画像なし・背景なしで表示）": "Project loaded: {name} (frames: {v}; source images missing, shown without background)",
    "プロジェクト読込: {name}（{v} フレーム、元画像なし・背景は参照画像）": "Project loaded: {name} (frames: {v}; source images missing, reference image as background)",
    "保存時の入力は動画ファイルです。\n動画ファイルを選んでください。": "The saved input is a video file.\nSelect a video file.",
    "保存時の入力は複数ページTIFFです。\nそのTIFFファイルを選んでください。": "The saved input is a multi-page TIFF.\nSelect that TIFF file.",
    "保存時の入力は画像フォルダです。\nフォルダを選んでください。": "The saved input is an image folder.\nSelect a folder.",
    "選んだ入力は {n} フレームで、保存時の {m} フレームより少なくなっています。\n同じ入力を選んでください。": "The selected input has fewer frames than the saved results require (selected: {n}, required: {m}).\nSelect the same input.",
    "画像の大きさ（{w}×{h}）が保存時（{w0}×{h0}）と違います。\n同じ入力を選んでください。": "The image size ({w}×{h}) differs from the saved size ({w0}×{h0}).\nSelect the same input.",
    "画像の型（{dtype}）が保存時（{dtype0}）と違います。\n画像処理の前のフォルダを選んでいないか確かめてください。": "The pixel type ({dtype}) differs from the saved type ({dtype0}).\nCheck that this is not the folder from before image preprocessing.",
    "参照画像の内容が保存時と一致しません。\n別の撮影や、処理の違う画像を選んでいないか確かめてください。": "The reference image does not match the saved one.\nCheck that this is the same recording with the same processing.",
    "選んだ入力の画像を読み込めませんでした。\n場所と画像の形式を確かめてください。": "The images of the selected input could not be read.\nCheck the location and the image format.",
    "画像処理かゴースト除去を使った結果のため、内容は照合できません。": "The results used image preprocessing or static artifact removal, so the content cannot be compared.",
    "参照画像を別の入力から作った結果のため、内容は照合できません。": "The reference image was made from another input, so the content cannot be compared.",
    "参照画像に使った枚数が多いため、内容は照合していません。": "The reference averages many frames, so the content was not compared.",
    "参照画像が保存されていないため、内容は照合できません。": "No reference image is saved, so the content cannot be compared.",
    "フレーム数などは一致しました。この入力を元画像として使いますか？": "The frame count and other properties match. Use this input as the source images?",
    "解析中は解析条件を変更できません": "Analysis settings are locked during the analysis.",
    "実行中は処理内容を変更できません": "Processing steps are locked during a run.",
    "最適化中は設定を変更できません。停止は［最適化］タブです。": "Settings are locked during optimization. Stop it on the Optimization tab.",
})

# Long field names of the field selector (OVERLAY_LONG_LABELS).
EN.update({
    "Exx（x方向縦ひずみ）": "Exx (normal strain in x)",
    "Eyy（y方向縦ひずみ）": "Eyy (normal strain in y)",
    "Exy（せん断ひずみ）": "Exy (shear strain)",
    "ε1（最大主ひずみ）": "ε1 (maximum principal strain)",
    "ε2（最小主ひずみ）": "ε2 (minimum principal strain)",
    "θ_p（主軸の角度）": "θ_p (principal-axis angle)",
    "相関（模様の一致度）": "Correlation (pattern similarity)",
    "U（x方向変位）": "U (displacement in x)",
    "旧版の時系列推定に複数のひずみ源が含まれる可能性があります。時系列推定を再計算してください。": "The saved time-series estimate may mix strain sources. Recalculate the estimate.",
    "IC-GNの変位勾配を取得できませんでした。解析設定を確認してください。": "The IC-GN displacement gradients could not be obtained. Check the analysis settings.",
    "次の解析で使うひずみ源です。表示中の結果には解析時の方式を使います。": "Strain source for the next run. The displayed results use their original strain source.",
    "この参照・探索設定では、格子微分でひずみを計算します。": "These reference and search settings use displacement-field strain.",
    "IC-GN勾配の参照幅はサブセット幅 {subset}pxです。": "The IC-GN VSG size is the subset width, {subset} px.",
    "\n表示中の結果の参照幅です。ひずみ源の選択は次の解析に使います。": "\nThis is the VSG size of the displayed results. The strain source selection applies to the next run.",
    "V（y方向変位）": "V (displacement in y)",
    "ε_zz 線形（奥行き方向ひずみ）": "ε_zz (linear, out-of-plane strain)",
    "ε_zz 有限（奥行き方向ひずみ）": "ε_zz (finite, out-of-plane strain)",
    "γ_eq（等価せん断ひずみ）": "γ_eq (equivalent shear strain)",
})

# X-ray OD preprocessing, fixed uint16 encoding, and range controls.
EN.update({
    "ガウシアンブラー減算": "Gaussian blur subtraction",
    "ぼかす方向:": "Blur direction:",
    "縦横": "Both directions",
    "横のみ": "Horizontal only",
    "差し引く像のぼかし方です。\n［横のみ］は横方向にだけぼかした像を引き、縦方向の濃淡は残します。": (
        "How the subtracted image is blurred.\n"
        "“Horizontal only” subtracts an image blurred along rows only; vertical variations remain."
    ),
    "差し引く σ [px]:": "Subtracted σ [px]:",
    "この σ のガウシアンでぼかした像を画像から引き、緩やかな濃淡を落とします。\nスペックルの大きさより十分大きい値にします。": (
        "Subtracts the image blurred with a Gaussian of this σ, removing slow intensity variations.\n"
        "Use a value much larger than the speckle size."
    ),
    "平滑 σ [px]:": "Smoothing σ [px]:",
    "平滑なし": "No smoothing",
    "画素ごとのノイズを抑える小さいガウシアンブラーです。0 は平滑なしです。\n平滑ありの結果は、2 つのガウシアンブラーの差に当たります。": (
        "A small Gaussian blur that suppresses pixel noise. 0 turns smoothing off.\n"
        "With smoothing, the result is a difference of two Gaussian blurs."
    ),
    "設定ファイルの幅を使用中（{widths} px）": "Using file kernel width ({widths} px)",
    "読み込んだ設定ファイルが、ぼかしの計算の幅を指定しています。\nσ を変えると、その σ に合う自動の幅に戻ります。": (
        "The loaded settings file specifies the kernel width used for the blur.\n"
        "Changing σ returns to the automatic width for that σ."
    ),
    "時間方向外れ値除去": "Temporal outlier removal",
    "前後のフレームと周囲の中央値のすべてを、この値より大きく超えた画素を置き換えます。\n入力の画像と同じ輝度の単位で指定します。": (
        "Replaces a pixel that exceeds the previous frame, the next frame, and the local median by more than this value.\n"
        "Use the same intensity unit as the input images."
    ),
    "明るさ比例の除数:": "Brightness divisor:",
    "閾値に「周囲の中央値 ÷ この値」（小数切り捨て、負の中央値は0）を足し、明るい所ほど判定を厳しくします。\n値を大きくすると、足す分が小さくなります。": (
        "Adds floor(local median ÷ this value) to the threshold (0 where the median is negative), so brighter areas need a larger excess.\n"
        "A larger value makes this addition smaller."
    ),
    "1フレームだけに現れた点を、周囲の中央値に置き換えます。\n先頭と末尾のフレームは判定できないので、そのまま通します。": (
        "Replaces points that appear in a single frame with the local median.\n"
        "The first and last frames cannot be judged and pass through unchanged."
    ),
    "値が小さく、この閾値では置換されません": "Values are small; this threshold replaces nothing",
    "［光学濃度（OD）］、対数変換、［I0 補正］の後では、画像の値が小さくなります。\n［閾値:］を画像の値の大きさに合わせて下げてください。": (
        "After Optical density (OD), a log transform, or Flat-field correction (I/I0), the image values are small.\n"
        "Lower “Threshold” to match the image values."
    ),
    "置換位置": "Replaced pixels",
    "書き出す先頭のフレーム番号です（1始まり）。\n時間方向の処理は、範囲の外の前後のフレームも使います。": (
        "First frame to export (1-based).\n"
        "Temporal steps also read frames outside the range."
    ),
    "時間方向のガウシアンの広がり σ（フレーム単位）です。\n［平均枚数:］は 6σ+1 枚以上にします。少ないとガウシアンが途中で切れます。": (
        "Spread σ of the temporal Gaussian, in frames.\n"
        "Set “Images” to at least 6σ+1; fewer frames truncate the Gaussian."
    ),
    "［等重み］は単純平均、［ガウス重み］は時間方向のガウシアンブラーで、中心のフレームほど重くします。\n撮影の端では、使える画像だけで重みを正規化します。": (
        "“Uniform weights” is a plain average; “Gaussian weights” is a temporal Gaussian blur that weights the center frame most.\n"
        "At the ends of the recording, the weights are normalized over the available images."
    ),
    "近傍の中央値との輝度差です。入力の画像と同じ輝度の単位で指定します。\n初期値の 0.10 は対数変換後の値向けです。整数の画像では輝度に合わせて上げます。": (
        "Intensity difference from the local median, in the same unit as the input images.\n"
        "The initial 0.10 suits log-transformed values; raise it for integer images."
    ),
    "［固定スケール16 bit OD保存］の後ろに［{step}］は置けません。\n［{step}］を削除し、［追加:］から足し直してください（保存の前に入ります）。": (
        "“{step}” cannot follow “Fixed 16-bit OD encoding”.\n"
        "Remove “{step}” and add it again from “Add”; it is inserted before the encoding step."
    ),
    "［固定スケール16 bit OD保存］を使えない組合せです。\nこのステップは1つだけにし、［I0 補正］の［16 bit整数で保存］をOFF、後ろは［表示輝度範囲の測定］だけにしてください。": (
        "“Fixed 16-bit OD encoding” cannot be used with this combination.\n"
        "Keep a single encoding step, turn off “Save as 16-bit integers” in “Flat-field correction (I/I0)”, and keep only “Display range” after it."
    ),
    "TIFF圧縮に必要な部品（imagecodecs）を読み込めませんでした。\n［TIFF圧縮:］を［非圧縮］にするか、アプリを閉じて setup.bat で環境を修復してください。": (
        "The component required for TIFF compression, imagecodecs, could not be loaded.\n"
        "Set “TIFF compression” to “Uncompressed”, or close the app and repair the environment with setup.bat."
    ),
    "TIFF圧縮（{mode}）に必要な部品（imagecodecs）を読み込めませんでした。\n［TIFF圧縮:］を［非圧縮］にするか、アプリを閉じて setup.bat で環境を修復してください。": (
        "The component required for TIFF compression ({mode}), imagecodecs, could not be loaded.\n"
        "Set “TIFF compression” to “Uncompressed”, or close the app and repair the environment with setup.bat."
    ),
    "測定値: 最小 {minimum} / 最大 {maximum}": "Measured range: minimum {minimum} / maximum {maximum}",
    "画像処理済みの入力": "Input already processed",
    "この入力は、画像処理を済ませて書き出した画像です。もう一度画像処理をかけますか？\n［いいえ］を選ぶと、［解析前に画像処理を実行］をOFFにして解析します。": (
        "This input was written by image processing. Apply image processing again?\n"
        "Choosing No turns off “Process images first” and starts the analysis."
    ),
    "画像処理済みの入力なので、［解析前に画像処理を実行］をOFFにして解析します。": "The input is already processed; “Process images first” was turned off for the analysis.",
    "注: {path} は画像処理を済ませて書き出した画像です（{frames}枚、{width}×{height} px）。同じ処理を重ねないよう注意してください。": "Note: {path} was written by image processing (frames: {frames}, {width}×{height} px). Take care not to apply the same processing twice.",
    "フォルダ": "Folder",
    "間隔:": "Step:",
    "背景フォルダの画像を何枚おきに使うかです。1 はすべて、4 は 4 枚ごとに 1 枚を使います。": "Uses every N-th image of the background folder. 1 uses all images; 4 uses one in four.",
    "処理の記録をTIFFに書く": "Write processing record to TIFF",
    "元のファイル名、保存の式、時間平均に使った範囲などを、各TIFFのImageDescriptionに書きます。": "Writes the source file name, the encoding formula, and the frames used for temporal averaging to each TIFF’s ImageDescription.",
    "書出し (1始まり):": "Export (1-based):",
    "書き出す先頭のフレーム番号です（1始まり。上のフレーム欄は0始まりなので1を足した値）。\n時間方向の処理は、範囲の外の前後のフレームも使います。": (
        "First frame to export (1-based; the frame box above is 0-based, so add 1).\n"
        "Temporal steps also read frames outside the range."
    ),
    "書出し範囲 {start}〜{end} が、入力の枚数（{total}枚）に合いません。\n開始は1以上、終了は{total}以下（0は末尾）にしてください。": (
        "The export range {start}–{end} does not fit the input ({total} frames).\n"
        "Use a start of at least 1 and an end of at most {total} (0 means the last frame)."
    ),
    "［光学濃度（OD）］の背景フォルダは{total}枚ですが、設定の範囲は{start}〜{end}です。\n［開始番号:］［終了番号:］をフォルダの枚数に合わせてください。": (
        "The configured range {start}–{end} does not fit the “Optical density (OD)” background folder (images: {total}).\n"
        "Set “Start index” and “End index” within the number of images in the folder."
    ),
    "［光学濃度（OD）］の背景が未指定です。\n［背景パス:］で背景の画像かフォルダを選んでください。": (
        "No background is set for “Optical density (OD)”.\n"
        "Select a background image or folder in “Background path”."
    ),
    "［光学濃度（OD）］の背景ファイルまたはフォルダが見つかりません。\n［背景パス:］で選び直してから実行してください。": (
        "The “Optical density (OD)” background file or folder was not found.\n"
        "Select it again in “Background path” and retry."
    ),
    "［光学濃度（OD）］の背景フォルダの枚数が、設定の範囲より少ないです。\n［開始番号:］［終了番号:］をフォルダの枚数に合わせてください。": (
        "The “Optical density (OD)” background folder has fewer images than the configured range.\n"
        "Set “Start index” and “End index” within the number of images in the folder."
    ),
    "［書出し範囲 (1始まり):］が、この系列の枚数を超えています。\n範囲を系列の枚数以内にするか、終了を0（末尾）にしてください。": (
        "“Frame range (1-based)” exceeds the number of frames in this series.\n"
        "Keep the range within the series, or set the end to 0 (last frame)."
    ),
    "［I0 補正］または［光学濃度（OD）］の背景画像の大きさが、この系列の画像と違います。\n背景画像と同じ大きさの画像の系列だけで実行してください。": (
        "The background image of “Flat-field correction (I/I0)” or “Optical density (OD)” differs in size from the images of this series.\n"
        "Run only series whose images match the background size."
    ),
    "背景フォルダは{total}枚です。範囲を{total}枚以内にしてください。": "Images in the background folder: {total}. Keep the range within {total}.",
    " 間隔{step}": " step {step}",
    "1 つのパイプラインに 1 つだけ有効にできます": "Only one instance can be enabled in a pipeline",
    "Deflate": "Deflate",
    "Deflate + Predictor=2": "Deflate + Predictor=2",
    "I0 16 bit整数保存と併用できません": "Cannot be combined with “Save as 16-bit integers” in “Flat-field correction (I/I0)”",
    "TIFF圧縮:": "TIFF compression:",
    "オフセット:": "Offset:",
    "ガウス重み": "Gaussian weights",
    "フォルダ平均: {start}〜{end}{step_txt} ({n}枚)": "Folder average: {start}–{end}{step_txt} (images: {n})",
    "フォルダ背景時の終了番号（1始まり、0 は末尾）。": "1-based end index for folder background (0 means last image).",
    "フォルダ背景時の開始番号（1始まり）。": "1-based start index for folder background.",
    "中央値幅 [px]:": "Median width [px]:",
    "保存形式: 固定16 bit OD（Q = rint({off} + {sc} × S), {n} 枚）": "Format: Fixed 16-bit OD (Q = rint({off} + {sc} × S), images: {n})",
    "倍率:": "Scale:",
    "元ファイル名を維持": "Preserve source filenames",
    "光学濃度（OD）": "Optical density (OD)",
    "単一の背景画像ファイルを選択": "Select a single background image file",
    "単一背景ファイル: {name}": "Single background file: {name}",
    "固定スケール16 bit OD保存": "Fixed 16-bit OD encoding",
    "圧縮TIFFに imagecodecs が必要です": "imagecodecs is required for compressed TIFF",
    "変換式: Q = rint({off} + {sc} × S)": "Formula: Q = rint({off} + {sc} × S)",
    "後ろに［{step}］を置けません": "Cannot be followed by “{step}”",
    "指定された背景パスが見つかりません。": "The specified background path was not found.",
    "時間 σ [frame]:": "Temporal σ [frame]:",
    "書き出す終了フレーム番号（1始まり）。0 は末尾まで書き出します。": (
        "1-based inclusive last output frame (0 writes through the end)."
    ),
    "書出し範囲 (1始まり):": "Frame range (1-based):",
    "書出し終了フレームは開始フレーム以上にしてください（0 は末尾）。": "The end frame must be >= the start frame (0 means last frame).",
    "未評価（前後フレームなし）": "Unassessed (single frame)",
    "末尾": "End",
    "画像": "File",
    "画像ファイル (*.tif *.tiff *.png *.bmp);;すべてのファイル (*)": "Image files (*.tif *.tiff *.png *.bmp);;All files (*)",
    "空間中央値フィルタの奇数カーネル幅（例: 3 = 3×3）です。": "Odd kernel width of the spatial median filter (e.g., 3 for 3×3).",
    "等重み": "Uniform weights",
    "範囲外 (0〜65535) でエラー停止": "Stop on out-of-range (0–65535)",
    "終了番号:": "End index:",
    "置換: {n} px": "Replaced: {n} px",
    "背景パス:": "Background path:",
    "背景ファイルまたはフォルダを指定してください。": "Specify a background image file or folder.",
    "背景フォルダを選択": "Select background folder",
    "背景フォルダ範囲が無効です。": "The background folder range is invalid.",
    "背景未指定（指定範囲: {start}〜{end}{step_txt} / {n}枚）": "No background path (selected range: {start}–{end}{step_txt} / images: {n})",
    "背景画像ファイルまたは背景フォルダを指定し、OD = ln(B) − ln(max(I, 下限)) を計算します。": (
        "Choose a background file or folder to compute OD = ln(B) − ln(max(I, floor))."
    ),
    "背景画像フォルダを選択": "Select background image folder",
    "試料下限:": "Sample floor:",
    "試料側の対数下限カウント [count]（既定 1.0）。": "Lower count bound [count] before sample logarithm (default 1.0).",
    "重み付け:": "Weights:",
    "開始番号:": "Start index:",
    "除去した低周波像": "Removed low-frequency background",
    "非圧縮": "Uncompressed",
    "［I0 補正］または［光学濃度（OD）］の背景画像・フォルダが見つかりません。\n背景設定でファイルまたはフォルダを選び直してから実行してください。": (
        "The background image or folder for Flat-field correction (I/I0) or Optical density (OD) was not found.\n"
        "Select the background path again and re-run."
    ),
    "［光学濃度（OD）］の背景に0以下または無効な値の画素が{count}個あります（例: {coords}）。\nすべて正の検出器カウントを持つ背景ファイル・フォルダを選び直してください。": (
        "The Optical density (OD) background contains {count} non-positive or non-finite pixels (e.g., {coords}).\n"
        "Select a background image or folder with strictly positive detector counts."
    ),
    "［光学濃度（OD）］の背景に0以下または無効な値の画素が含まれています。\nすべて正の検出器カウントを持つ背景画像・フォルダを選び直してください。": (
        "The Optical density (OD) background contains non-positive or non-finite pixels.\n"
        "Select a background image or folder with strictly positive detector counts."
    ),
    "［光学濃度（OD）］の背景画像の大きさが、入力の画像と違います。\n入力と同じ大きさの背景ファイル・フォルダを選び直してください。": (
        "The Optical density (OD) background image size differs from the input frames.\n"
        "Select a background file or folder matching the input image size."
    ),
    "［固定スケール16 bit OD保存］に無効な値（NaN・無限大）が含まれました。\n入力画像と［光学濃度（OD）］の背景設定を確認してください。": (
        "Fixed 16-bit OD encoding encountered non-finite (NaN or Inf) values.\n"
        "Check the input images and the Optical density (OD) background settings."
    ),
    "［固定スケール16 bit OD保存］の量子化値が 0〜65535 の範囲を超えました。\n背景画像の範囲または倍率・オフセット設定を確認してください。": (
        "Fixed 16-bit OD encoded values exceeded the 0–65535 range.\n"
        "Check the optical-density background range or the offset and scale parameters."
    ),
    "［固定スケール16 bit OD保存］の量子化値が 0〜65535 の範囲を超えました。\n背景範囲・倍率・オフセット設定を確認してから再実行してください。": (
        "Fixed 16-bit OD encoded values exceeded the 0–65535 range.\n"
        "Check the background range, offset, and scale settings before re-running."
    ),
    "［固定スケール16 bit OD保存］は 1 つのパイプラインに 1 つだけ有効にできます。\n重複しているステップを削除または無効にしてください。": (
        "Only one Fixed 16-bit OD encoding step can be enabled per pipeline.\n"
        "Disable or remove the duplicate step."
    ),
    "［固定スケール16 bit OD保存］は、［I0 補正］の［16 bit整数で保存］と併用できません。\nどちらか一方を無効にしてから実行してください。": (
        "Fixed 16-bit OD encoding cannot be combined with “Save as 16-bit integers” in “Flat-field correction (I/I0)”.\n"
        "Disable one of them before running."
    ),
})
