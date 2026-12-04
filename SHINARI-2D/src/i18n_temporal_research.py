"""English translations for research-mode temporal controls."""

from __future__ import annotations

TEMPORAL_RESEARCH_EN: dict[str, str] = {
    "変更できる設定": "Adjustable settings",
    "時間窓 [枚]:": "Temporal window [images]:",
    "遮断周波数 [Hz]:": "Cutoff frequency [Hz]:",
    "現在方式の固定動作（変更不可）": "Fixed behavior of the current method (not adjustable)",
    "入力結果:": "Input results:",
    "生の結果の横・縦変位と相関値": "Horizontal/vertical displacement and correlation of the raw results",
    "系列の端:": "Sequence edges:",
    "欠測・情報不足:": "Missing or insufficient information:",
    "欠測は残し、情報不足・計算不能では生の変位を保持": "Keep missing values; retain raw displacement when information is insufficient or the fit cannot be solved",
    "補正量の制限:": "Correction limit:",
    "生の変位から2.0 pxを超える推定値は適用しない": "Estimates more than 2.0 px from the raw displacement are not applied",
    (
        "中央の1枚を推定するために使う連続画像の枚数です。"
        "3以上の奇数を指定します。"
        "例えば5枚なら中央と前後2枚ずつを使います。"
        "大きいほど長い時間範囲でばらつきを抑えやすい一方、短い急変を弱め、計算量が増えます。"
        "系列の先頭と末尾の各（時間窓−1）/2枚は生の結果を保持します。"
        "初期状態は未設定です。"
        "解析結果は時間窓以上の枚数が必要です。"
    ): (
        "The number of consecutive images used to estimate the center image. Choose an odd number of at least 3; a window of 5 uses the center and two images on each side. A larger window suppresses variation over a longer time span more easily, but it weakens brief changes and increases computation. The first and last (window − 1)/2 images retain their raw results. Not set by default. The number of analysis results must be at least the window size."
    ),
    (
        "これより速い時間変化を主に抑えます。"
        "小さいほど強く滑らかにし、大きいほど速い変化を残します。"
        "撮影速度を解析のフレーム間隔で割ったサンプリング周波数の半分未満にしてください。"
        "0 Hzは時間窓内を一定とみなす最も強い設定です。"
        "初期状態は未設定です。"
        "サンプリング周波数の半分に近い値では生の結果とほぼ同じになり得ます。"
    ): (
        "Mainly suppresses temporal changes faster than this frequency. Lower values smooth more strongly; higher values retain faster changes. Keep it below half the sampling frequency (the frame rate divided by the analysis frame interval). 0 Hz, the strongest setting, treats the values in the temporal window as constant. Not set by default. Values close to half the sampling frequency can make the output nearly identical to the raw results."
    ),
    (
        "系列の先頭と末尾の各（時間窓−1）/2枚は推定せず、生の結果を使います。"
        "時間窓を大きくすると、生の結果のまま残る端部も増えます。"
    ): (
        "The first and last (window − 1)/2 images are not estimated and retain their raw results. "
        "Increasing the window also increases the number of unchanged images at each end."
    ),
    (
        "中央の生の変位が欠測なら欠測のまま残し、推定に使える値が不足する場合や数値的に解けない場合も生の変位を保持します。"
        "欠測を補間する機能ではありません。"
        "同じ画像の別の点に推定値を適用した場合、ひずみは変位場全体から再計算されるため、生の変位を保持した点でもひずみが変わることがあります。"
    ): (
        "A missing raw center displacement remains missing. "
        "The raw displacement is also retained when usable values are insufficient or the fit cannot be solved numerically. "
        "This does not fill missing values. "
        "If an estimate is applied to another point in the same image, strain is recalculated from the complete displacement field and may change even where the displacement was retained."
    ),
    (
        "推定変位と生の変位の二次元距離が2.0 pxを超える点では、推定値を適用せず生の変位を保持します。"
        "2.0 pxちょうどは受理します。"
        "これは補正量の制限で、誤りの検出や精度の保証ではありません。"
        "上限は固定値で、変更できません。"
    ): (
        "If the two-dimensional distance between the estimated and raw displacements exceeds 2.0 px, the raw displacement is retained. "
        "Exactly 2.0 px is accepted. "
        "This limits the correction; it does not detect errors or guarantee accuracy. "
        "The limit is fixed and cannot be changed."
    ),
    (
        "サンプリング周波数は、撮影速度を解析のフレーム間隔で割った、1秒あたりの解析画像数です。"
        "単位はHzです。"
        "正の値が必要で、遮断周波数はその半分未満にします。"
        "解析結果の枚数、時間窓の長さ、周波数の上限、保持する成分数と、計算できない理由を確認できます。"
    ): (
        "The sampling frequency is the frame rate divided by the analysis frame interval: the number of analysis frames per second, in Hz. It must be positive, and the cutoff must be below half of it. This shows the result count, window duration, frequency limit, retained component count, and any reason the calculation is unavailable."
    ),
    (
        "1点時刻は、1つの測定点を1枚の画像で数えた1件です。"
        "全点時刻を分母として、推定した件数と、端部・欠測・情報不足・補正量が2.0 pxを超えたため生の変位を保持した件数を示します。"
        "補正上限を超えた件数は精度指標ではありません。"
        "該当画像を生の結果と比較してください。"
    ): (
        "One point-time is one measurement point in one image. Out of all point-times (the denominator), the counts show how many were estimated and how many kept the raw displacement (edges, missing values, insufficient information, or a correction above 2.0 px). The count above the correction limit is not an accuracy measure; compare the affected images with the raw results."
    ),
    "{base}\n\n現在は計算できません：{reason}": "{base}\n\nCalculation is currently unavailable: {reason}",
    "先頭・末尾の各{count}枚は生の結果": "Images that retain their raw results at each end: {count}",
    "サンプリング周波数が不明です。入力設定で正の撮影速度を設定してください。": "The sampling frequency is unavailable. Set a positive frame rate in the input settings.",
    "解析結果の枚数が未設定です。先にDIC解析を実行してください。": "The analysis result count is unavailable. Run DIC analysis first.",
    "計算条件：{reason}": "Calculation conditions: {reason}",
    "保持する時間成分は{modes}/{window}個です（一定値と、あれば周波数の異なる余弦波）。": "{modes}/{window} temporal components are retained: the constant and, if any, cosine waves at different frequencies.",
    "解析結果は{count}枚ですが、時間窓{window}枚以上が必要です。": "Analysis results: {count}. The temporal window requires at least {window}.",
    "遮断周波数は{limit:g} Hz未満にしてください。現在値は{cutoff:g} Hzです。": "The cutoff must be below {limit:g} Hz. The current value is {cutoff:g} Hz.",
    "現在のサンプリング周波数・時間窓・遮断周波数から計算条件を作れません。": "The calculation cannot be set up with the current sampling frequency, temporal window, and cutoff frequency.",
    "{window}個すべての時間成分を残す設定のため、生の結果と同じになります。遮断周波数を下げてください。": "This setting retains all {window} temporal components, so the result would be identical to the raw results. Lower the cutoff frequency.",
    "保持する時間成分が{modes}個で、計算上限{limit}個を超えます。時間窓または遮断周波数を下げてください。": "The {modes} retained temporal components exceed the computation limit of {limit}. Reduce the temporal window or cutoff frequency.",
    "計算不可：{reason}": "Calculation unavailable: {reason}",
    "この条件で計算できます。": "Calculation is available with these conditions.",
    "全測定点を対象に、周囲の変位を多項式で近似します。": "Fits a polynomial to neighboring displacements at every measurement point.",
    "外れ値と判定した点の変位だけを置き換えます。": "Replaces displacement only at points flagged as outliers.",
    "補正後の分布を表示します。補正前の結果も保持します。\n{scope}": "Shows the corrected field and keeps the original results.\n{scope}",
    "各画像で求めた、空間補正前の追跡位置を表示します。": "Shows the tracked positions in each image before spatial correction.",
    "補正後の追跡位置を表示します。補正前の結果も保持します。\n{scope}": "Shows the corrected positions and keeps the original results.\n{scope}",
    "横・縦変位を矢印で表示します。後処理の有効状態に従います。": "Shows horizontal and vertical displacement as arrows, with post-processing applied when it is on.",
}

__all__ = ["TEMPORAL_RESEARCH_EN"]
