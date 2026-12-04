"""Subset-size comparison charts and JSON, Markdown and HTML reports."""

from __future__ import annotations

from datetime import datetime
from html import escape
import math
import os
from pathlib import Path
import re
from typing import Optional
import uuid

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.core.simple_optimizer_stage2 import (
    Stage2CandidateEvidence,
    Stage2NoRecommendationResult,
    Stage2SimpleOptimizationResult,
)
from src.gui import save_locations, theme
from src.i18n import get_language, tr


_SMALL_TEXT_CONTRAST = 4.5
_GRAPHIC_CONTRAST = 3.0

Stage2ReportResult = (
    Stage2SimpleOptimizationResult | Stage2NoRecommendationResult
)


def _relative_luminance(color: str) -> float:
    """Return WCAG relative luminance for a Qt-readable opaque color."""

    value = QColor(color)
    if not value.isValid():
        raise ValueError(f"invalid report color: {color!r}")

    def linear(channel: float) -> float:
        return (
            channel / 12.92
            if channel <= 0.04045
            else ((channel + 0.055) / 1.055) ** 2.4
        )

    return (
        0.2126 * linear(value.redF())
        + 0.7152 * linear(value.greenF())
        + 0.0722 * linear(value.blueF())
    )


def _contrast_ratio(first: str, second: str) -> float:
    lighter, darker = sorted(
        (_relative_luminance(first), _relative_luminance(second)),
        reverse=True,
    )
    return (lighter + 0.05) / (darker + 0.05)


def _readable_foreground(
    foreground: str,
    background: str,
    minimum: float = _SMALL_TEXT_CONTRAST,
) -> str:
    """Try darker or lighter foregrounds to reach the minimum contrast."""

    if _contrast_ratio(foreground, background) >= minimum:
        return foreground
    normalized = QColor(foreground).name()
    adjust = theme.darken if _relative_luminance(background) > 0.5 else theme.lighten
    for percentage in range(1, 101):
        candidate = adjust(normalized, percentage / 100.0)
        if _contrast_ratio(candidate, background) >= minimum:
            return candidate
    return adjust(normalized, 1.0)


def _readable_badge_background(background: str, foreground: str) -> str:
    """Darken a status badge only when its bold label is below 4.5:1."""

    if _contrast_ratio(foreground, background) >= _SMALL_TEXT_CONTRAST:
        return background
    normalized = QColor(background).name()
    for percentage in range(1, 101):
        candidate = theme.darken(normalized, percentage / 100.0)
        if _contrast_ratio(foreground, candidate) >= _SMALL_TEXT_CONTRAST:
            return candidate
    return theme.darken(normalized, 1.0)


def _pct(value: float, digits: int = 1) -> str:
    return f"{100.0 * float(value):.{int(digits)}f}%"


def _axis_label(label: str) -> str:
    """Replace a trailing ``[unit]`` with ``, unit`` in an axis label."""

    return re.sub(r"\s*\[([^\]]+)\]$", r", \1", label)


def _plateau_y_scale(
    rows: tuple[Stage2CandidateEvidence, ...],
) -> tuple[float, float, tuple[float, ...]]:
    """Choose an axis based on the lowest success rate, ending just above 100%."""

    raw_minimum = min(float(row.valid_point_ratio) for row in rows)
    requested_minimum = 100.0 * max(
        0.0, min(0.985, raw_minimum - 0.004))
    target_step = max(0.1, (100.0 - requested_minimum) / 3.0)
    step = next(
        value for value in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
                            10.0, 20.0, 25.0, 50.0, 100.0)
        if value >= target_step
    )
    tick_minimum = max(0.0, math.floor(requested_minimum / step) * step)
    ticks = []
    value = tick_minimum
    while value < 100.0 - 1.0e-9:
        ticks.append(value / 100.0)
        value += step
    ticks.append(1.0)
    return tick_minimum / 100.0, 1.0005, tuple(ticks)


def _spaced_x_tick_rows(
    rows: tuple[Stage2CandidateEvidence, ...],
    plot_width: float,
    *,
    minimum_spacing: float = 52.0,
) -> tuple[Stage2CandidateEvidence, ...]:
    """Keep endpoint ticks and thin interior ticks using a minimum pixel spacing."""

    if len(rows) <= 2:
        return rows
    x_min = float(rows[0].subset_size_px)
    x_max = float(rows[-1].subset_size_px)

    def position(row: Stage2CandidateEvidence) -> float:
        return (
            (float(row.subset_size_px) - x_min)
            / max(1.0, x_max - x_min)
            * float(plot_width)
        )

    selected = [rows[0]]
    for row in rows[1:-1]:
        if position(row) - position(selected[-1]) >= minimum_spacing:
            selected.append(row)
    last = rows[-1]
    while len(selected) > 1 and (
            position(last) - position(selected[-1]) < minimum_spacing):
        selected.pop()
    if selected[-1] is not last:
        selected.append(last)
    return tuple(selected)


def _dic_success_rate_summary() -> str:
    return tr(
        "DIC解析成功率 [%]＝比較に用いた画像の予定点のうち解析に成功した割合。"
        "失敗も分母に含み、高いほど良好です。"
    )


def _dic_success_rate_tooltip() -> str:
    return tr(
        "この比較でのデジタル画像相関（DIC）の成功条件：横変位 u・縦変位 v・相関値が有限、"
        "相関値0.60以上、探索端でないこと。\n"
        "近傍から離れた外れ値は、DIC解析成功率には未反映です。"
    )


def _source_title(result: Stage2ReportResult) -> str:
    path = Path(result.source_path) if result.source_path else None
    return path.name if path is not None and path.name else tr("現在の入力系列")


def _safe_stem(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._")
    return cleaned or "subset_comparison"


def _has_recommendation(result: Stage2ReportResult) -> bool:
    return (
        result.selected_subset_size_px is not None
        and bool(result.step2_passed)
    )


def _failed_full_recording(result: Stage2ReportResult) -> bool:
    """Return whether a provisional choice failed the all-image check."""

    return (
        result.selected_subset_size_px is not None
        and not bool(result.step2_passed)
    )


def _no_recommendation_explanation(result: Stage2ReportResult) -> str:
    if _failed_full_recording(result):
        adjacent = result.adjacent_reference
        if adjacent.pair_count == 1:
            return tr("画像が2枚のため、全画像確認で動きの傾向を判定できません。3枚以上の画像で比較してください。")
        if adjacent.classification == "unknown" and adjacent.state_counts.get("active_ambiguous", 0):
            return tr("動きのある画像の組で変形の種類を特定できず、サブセットを推奨できませんでした。")
        return tr(
            "代表画像では候補を選べましたが、全画像確認に合格しなかったため、"
            "サブセットは推奨していません。"
        )
    if result.plateau_selection.reason == "no_search_resolved_candidate":
        return tr(
            "探索範囲を確認できなかったため、サブセットは推奨していません。"
        )
    if result.plateau_selection.reason == (
            "no_search_resolved_candidate_with_all_points_valid"):
        return tr(
            "この保存結果の規則では、全予定点を解析できる候補がなかったため、"
            "サブセットは推奨していません。"
        )
    evidence = tuple(result.plateau_selection.candidates)
    resolved = tuple(item for item in evidence if item.search_resolved)
    if not resolved:
        return tr(
            "探索範囲を確認できる候補がなかったため、"
            "サブセットは推奨していません。"
        )
    minimum = result.plateau_selection.minimum_valid_point_ratio
    above_minimum = tuple(
        item for item in resolved
        if item.meets_minimum_valid_point_ratio
    )
    if not above_minimum:
        return tr(
            "DIC解析成功率が{minimum}に達する候補がなかったため、"
            "サブセットは推奨していません。"
        ).format(minimum=_pct(minimum, 1))
    compared = tuple(
        item for item in above_minimum
        if item.has_required_larger_comparators
    )
    if not compared:
        return tr(
            "より大きい探索確認済み候補を{count}件以上比較できなかったため、"
            "サブセットは推奨していません。"
        ).format(
            count=result.plateau_selection.required_larger_resolved_comparators
        )
    if not any(item.within_maximum_gap for item in compared):
        maximum_gap_points = (
            result.plateau_selection.maximum_gap_to_best_larger_ratio * 100.0
        )
        return tr(
            "大きい候補の最高成功率を下回る幅が{gap}パーセントポイント以内に収まる候補が"
            "なかったため、サブセットは推奨していません。"
        ).format(gap=f"{maximum_gap_points:.3f}")
    return tr(
        "選定条件を満たす候補がなかったため、"
        "サブセットは推奨していません。"
    )


def _selected_evidence(
    result: Stage2SimpleOptimizationResult,
) -> tuple[Stage2CandidateEvidence, Optional[float]]:
    selected = next(
        row for row in result.candidates
        if row.subset_size_px == result.selected_subset_size_px)
    detail = next(
        row for row in result.plateau_selection.candidates
        if row.subset_size == result.selected_subset_size_px)
    gap = (
        float(detail.gap_to_best_larger_ratio)
        if detail.within_maximum_gap else None)
    return selected, gap


def is_provisional_recommendation(result: Stage2SimpleOptimizationResult) -> bool:
    selected, _gap = _selected_evidence(result)
    return (
        result.plateau_selection.reason == "smallest_candidate_on_valid_point_plateau"
        and selected.valid_point_count < selected.expected_point_count
    )


def _recommendation_reason(
    result: Stage2SimpleOptimizationResult,
) -> str:
    if is_provisional_recommendation(result):
        return tr(
            "全予定点で解析に成功する候補がなかったため、DIC解析成功率が{minimum}以上の中から"
            "選んだ暫定の値です。一部の点で解析に失敗します。"
        ).format(minimum=_pct(result.plateau_selection.minimum_valid_point_ratio, 1))
    _selected, gap = _selected_evidence(result)
    if result.plateau_selection.reason == (
            "smallest_search_resolved_candidate_with_all_points_valid"):
        return tr(
            "全予定点で解析に成功した候補のうち、最小のサブセットです。"
        )
    if gap is None:
        return tr("DIC解析成功率と探索範囲の確認から選んだ最小値です。")
    selection = result.plateau_selection
    return tr(
        "DIC解析成功率が{minimum}以上で、より大きい探索確認済み候補を"
        "{comparators}件以上比較し、その中の最高成功率を下回る幅が{gap}パーセントポイント以内となる"
        "最小値です。"
    ).format(
        minimum=_pct(selection.minimum_valid_point_ratio, 1),
        comparators=selection.required_larger_resolved_comparators,
        gap=f"{selection.maximum_gap_to_best_larger_ratio * 100.0:.3f}",
    )


def _markdown_candidate_chart(result: Stage2ReportResult) -> list[str]:
    """Render candidate success rates and search status as text bars."""

    rows = tuple(result.candidates)
    minimum = min(float(row.valid_point_ratio) for row in rows)
    maximum = max(1.0, max(float(row.valid_point_ratio) for row in rows))
    width = 24
    raw_span = maximum - minimum
    span = max(1.0e-9, raw_span)
    lines = [
        "```text",
        f"{tr('表示範囲')} {_pct(minimum, 1)} ─ {_pct(maximum, 1)} / "
        f"{tr('○は探索範囲未確認')}",
    ]
    for row in rows:
        filled = (
            width if raw_span <= 1.0e-9 else
            round((float(row.valid_point_ratio) - minimum) / span * width)
        )
        marker = "█" * filled + "·" * (width - filled)
        point = "●" if row.search_resolved else "○"
        lines.append(
            f"{point} {row.subset_size_px:>3}×{row.subset_size_px:<3} "
            f"{marker} {_pct(row.valid_point_ratio, 3):>8}"
        )
    lines.append("```")
    return lines


def render_stage2_markdown(result: Stage2ReportResult) -> str:
    """Render the comparison summary, candidate chart and JSON reference."""

    has_recommendation = _has_recommendation(result)
    verdict = (
        tr("比較完了")
        if result.step2_passed else
        tr("推奨なし")
    )
    if has_recommendation:
        summary = (
            (tr("**{verdict}** — 暫定の推奨: **サブセット {subset}×{subset} px**")
             if is_provisional_recommendation(result) else
             tr("**{verdict}** — 推奨: **サブセット {subset}×{subset} px**"))
            .format(verdict=verdict, subset=result.selected_subset_size_px)
            + f" — {_recommendation_reason(result)}"
        )
    else:
        summary = f"**{verdict}** — {_no_recommendation_explanation(result)}"
    image_summary = (
        tr("解析画像: **{frames:,}枚**　探索範囲: **±{search} px**")
        if has_recommendation else
        tr("入力範囲: **{frames:,}枚**　探索範囲: **±{search} px**")
    ).format(frames=result.frame_count, search=result.search_range_px)
    lines = [
        f"# {tr('サブセットサイズの比較')}",
        "",
        summary,
        "",
        tr("入力: {source}").format(source=_source_title(result).replace("`", "\\`")),
        image_summary,
        "",
        f"## {tr('比較結果')}",
        "",
        _dic_success_rate_summary(),
        _dic_success_rate_tooltip(),
    ]
    lines.extend(_markdown_candidate_chart(result))
    lines.extend((
        "",
        (
            tr("入力内容の照合用ハッシュを記録しています。詳細な計算記録は result.json に保存しています。")
            if result.input_content_sha256 else
            tr("入力照合記録がない保存結果です。詳細は result.json に保存しています。")
        ),
        "",
    ))
    return "\n".join(lines)


def _svg_plateau(result: Stage2ReportResult) -> str:
    rows = tuple(result.candidates)
    width, height = 780, 330
    left, right, top, bottom = 90, 24, 38, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    x_min, x_max = rows[0].subset_size_px, rows[-1].subset_size_px
    y_min, y_max, y_ticks = _plateau_y_scale(rows)

    def x(value: float) -> float:
        return left + (value - x_min) / max(1.0, x_max - x_min) * plot_w

    def y(value: float) -> float:
        return top + (y_max - value) / max(1.0e-9, y_max - y_min) * plot_h

    points = " ".join(f"{x(row.subset_size_px):.2f},{y(row.valid_point_ratio):.2f}" for row in rows)
    colors = theme.current_theme()
    small_text = _readable_foreground(colors.text_muted, colors.bg_alt)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(tr("サブセットごとのDIC解析成功率"), quote=True)}">',
        f'<title>{escape(_dic_success_rate_tooltip())}</title>',
        f'<rect class="plot-bg" width="{width}" height="{height}" rx="14" fill="{colors.bg_alt}"/>',
        f'<text class="axis-text chart-note" x="{left}" y="22" fill="{small_text}" font-size="12">{escape(tr("高いほど良好"))} / {escape(tr("○は探索範囲未確認"))}</text>',
    ]
    for value in y_ticks:
        yy = y(value)
        parts.append(
            f'<line class="axis" x1="{left-6}" y1="{yy:.2f}" '
            f'x2="{left}" y2="{yy:.2f}" stroke="{small_text}" '
            'stroke-width="1.4"/>'
        )
        parts.append(
            f'<text class="axis-text y-tick" x="{left-10}" y="{yy+4:.2f}" '
            f'text-anchor="end" fill="{small_text}" font-size="12">'
            f'{value*100.0:.1f}%</text>'
        )
    parts.extend((
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" '
        f'y2="{top+plot_h}" stroke="{small_text}" stroke-width="1.4"/>',
        f'<line class="axis" x1="{left}" y1="{top+plot_h}" '
        f'x2="{width-right}" y2="{top+plot_h}" stroke="{small_text}" '
        'stroke-width="1.4"/>',
    ))
    parts.append(f'<polyline class="series" points="{points}" fill="none" stroke="{colors.accent_bright}" stroke-width="3" stroke-linejoin="round"/>')
    for row in rows:
        cx, cy = x(row.subset_size_px), y(row.valid_point_ratio)
        fill = colors.bg_alt if not row.search_resolved else colors.accent_bright
        stroke = colors.status_warn if not row.search_resolved else colors.accent_bright
        parts.append(f'<circle class="point" cx="{cx:.2f}" cy="{cy:.2f}" r="4.5" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
    for row in _spaced_x_tick_rows(rows, plot_w):
        cx = x(row.subset_size_px)
        parts.append(
            f'<line class="axis" x1="{cx:.2f}" y1="{top+plot_h}" '
            f'x2="{cx:.2f}" y2="{top+plot_h+6}" stroke="{small_text}" '
            'stroke-width="1.4"/>'
        )
        parts.append(
            f'<text class="axis-text x-tick" x="{cx:.2f}" '
            f'y="{top+plot_h+22}" text-anchor="middle" fill="{small_text}" '
            f'font-size="12">{row.subset_size_px}</text>'
        )
    parts.append(
        f'<text class="axis-text x-label" x="{left+plot_w/2:.2f}" '
        f'y="{height-10}" text-anchor="middle" fill="{small_text}" '
        f'font-size="12">{escape(_axis_label(tr("サブセットサイズ [px]")))}</text>'
    )
    parts.append(
        f'<text class="axis-text y-label" '
        f'transform="translate(20 {top+plot_h/2:.2f}) rotate(-90)" '
        f'text-anchor="middle" fill="{small_text}" font-size="12">'
        f'{escape(_axis_label(tr("DIC解析成功率 [%]")))}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_stage2_html(result: Stage2ReportResult) -> str:
    """Render a standalone HTML report with an embedded SVG chart."""

    colors = theme.current_theme()
    has_recommendation = _has_recommendation(result)
    verdict = (
        tr("比較完了")
        if result.step2_passed else
        tr("推奨なし")
    )
    badge_base = (
        colors.status_ok
        if result.step2_passed else
        colors.status_error
        if _failed_full_recording(result) else
        colors.status_warn
    )
    badge = _readable_badge_background(badge_base, colors.on_accent)
    muted_base = _readable_foreground(colors.text_muted, colors.bg_base)
    muted_panel = _readable_foreground(colors.text_muted, colors.bg_panel)
    candidate_cards = "".join(
        '<div class="choice"><strong>{}×{}</strong><span>{}</span></div>'.format(
            row.subset_size_px,
            row.subset_size_px,
            _pct(row.valid_point_ratio, 3),
        ) for row in result.candidates
    )
    language = get_language()
    title = tr("サブセットサイズの比較")
    success_tooltip = escape(
        _dic_success_rate_tooltip(), quote=True).replace("\n", "&#10;")
    if has_recommendation:
        label = tr("暫定の推奨") if is_provisional_recommendation(result) else tr("推奨")
        conclusion = (
            f'<strong>{escape(label)}: '
            f'{result.selected_subset_size_px}×'
            f'{result.selected_subset_size_px} px</strong> — '
            f'{escape(_recommendation_reason(result))}'
        )
    else:
        conclusion = (
            f"<strong>{escape(_no_recommendation_explanation(result))}</strong>"
        )
    return f"""<!doctype html>
<html lang="{language}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title>
<style>
:root{{--bg:{colors.bg_base};--panel:{colors.bg_panel};--alt:{colors.bg_alt};--text:{colors.text_primary};--muted-base:{muted_base};--muted-panel:{muted_panel};--border:{colors.border};--accent:{colors.accent_bright};}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 "Yu Gothic UI","Noto Sans JP",sans-serif}} main{{max-width:960px;margin:28px auto;padding:0 24px 44px}} h1{{font-size:30px;line-height:1.25;margin:0 0 6px}} h2{{font-size:19px;margin:0 0 12px}} p{{margin:9px 0}} .sub{{color:var(--muted-base);word-break:break-all}} .badge{{display:inline-block;margin-top:10px;padding:6px 12px;border-radius:999px;background:{badge};color:{colors.on_accent};font-weight:700}} .panel{{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:16px;margin-top:14px}} .definition{{color:var(--muted-panel)}} .choices{{display:grid;grid-template-columns:repeat(auto-fit,minmax(112px,1fr));gap:8px;margin-top:12px}} .choice{{background:var(--alt);border:1px solid var(--border);border-radius:10px;padding:10px 12px}} .choice strong,.choice span{{display:block}} .choice span{{color:var(--muted-panel);font-size:12px}} .recommendation{{border-left:4px solid var(--accent);padding:9px 13px;background:var(--alt);border-radius:0 10px 10px 0}} svg .axis-text{{font-family:"Yu Gothic UI","Noto Sans JP",sans-serif}} @media(max-width:680px){{main{{padding:0 14px 32px}}}} @media print{{body{{background:#fff;color:#000;font-family:"Times New Roman","Yu Mincho",serif}}.panel{{break-inside:avoid;background:#fff;border-color:#777}}svg .plot-bg{{fill:#fff}}svg .axis{{stroke:#000}}svg .axis-text{{fill:#000}}svg .axis-text{{font-family:"Times New Roman","Yu Mincho",serif}}}}
</style></head><body><main>
<h1>{escape(title)}</h1>
<div class="sub" title="{escape(_source_title(result), quote=True)}">{escape(_source_title(result))} · {escape(tr("{count:,}枚").format(count=result.frame_count))} · {escape(tr("探索範囲"))} ±{result.search_range_px} px</div><div class="badge">{escape(verdict)}</div>
<section class="panel"><h2>{escape(tr("比較結果"))}</h2>
<p class="definition" title="{success_tooltip}">{escape(_dic_success_rate_summary())}<br>{escape(_dic_success_rate_tooltip()).replace(chr(10), "<br>")}</p>
{_svg_plateau(result)}
<div class="choices">{candidate_cards}</div>
<p class="recommendation">{conclusion}</p>
</section>
</main></body></html>"""


def write_stage2_result_bundle(
    result: Stage2ReportResult,
    output_root: Path,
) -> Path:
    """Write three reports in a temporary directory, then rename the directory."""

    root = Path(os.path.abspath(os.fspath(output_root)))
    if _has_redirecting_output_component(root):
        raise OSError(
            "Report output must not be a symbolic link or junction")
    root.mkdir(parents=True, exist_ok=True)
    if _has_redirecting_output_component(root):
        raise OSError(
            "Report output must not be a symbolic link or junction")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{_safe_stem(_source_title(result))}_{stamp}"
    staging = root / f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    try:
        _write_text_fsynced(staging / "result.json", result.to_json())
        _write_text_fsynced(
            staging / "report.md", render_stage2_markdown(result))
        _write_text_fsynced(
            staging / "report.html", render_stage2_html(result))
        suffix = 0
        while True:
            if _has_redirecting_output_component(root):
                raise OSError(
                    "Report output changed to a link or junction")
            final = root / (name if suffix == 0 else f"{name}_{suffix:02d}")
            suffix += 1
            if _is_redirecting_output_path(final):
                continue
            try:
                os.rename(staging, final)
                break
            except OSError:
                # Retry with another suffix if the destination exists;
                # propagate other rename failures.
                if final.exists() or _is_redirecting_output_path(final):
                    continue
                raise
    except Exception:
        if (
                staging.exists()
                and not _has_redirecting_output_component(staging)
                and staging.resolve(strict=False).parent == root.resolve(strict=False)):
            for child in staging.iterdir():
                if not _has_redirecting_output_component(child):
                    child.unlink(missing_ok=True)
            staging.rmdir()
        raise
    return final


def _is_redirecting_output_path(path: Path) -> bool:
    is_junction = getattr(path, "is_junction", None)
    return bool(
        path.is_symlink()
        or (callable(is_junction) and is_junction())
    )


def _has_redirecting_output_component(path: Path) -> bool:
    absolute = Path(os.path.abspath(os.fspath(path)))
    return any(
        _is_redirecting_output_path(component)
        for component in (absolute, *absolute.parents)
    )


def _write_text_fsynced(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


class Stage2PlateauChart(QWidget):
    """Compact chart whose points can also choose a tested subset size."""

    subset_selected = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._result: Optional[Stage2ReportResult] = None
        self._selected_subset_size_px: Optional[int] = None
        self.setMinimumHeight(250)
        self.setMaximumHeight(420)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tr("点をクリックしてサブセットを選べます。"))

    def set_result(self, result: Stage2ReportResult) -> None:
        self._result = result
        self._selected_subset_size_px = result.selected_subset_size_px
        self.update()

    def set_selected_subset(self, subset_size_px: int) -> None:
        if self._result is None:
            return
        tested = {
            int(row.subset_size_px) for row in self._result.candidates}
        if int(subset_size_px) not in tested:
            raise ValueError("selected subset must be one of the tested sizes")
        self._selected_subset_size_px = int(subset_size_px)
        self.update()

    def _plot_area(self) -> QRectF:
        return QRectF(
            86,
            34,
            max(1, self.width() - 110),
            max(1, self.height() - 96),
        )

    def _label_font(self) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(max(9.0, font.pointSizeF()))
        return font

    def mousePressEvent(self, event: object) -> None:  # noqa: N802 - Qt API
        result = self._result
        if result is None or not result.candidates:
            return
        rows = tuple(result.candidates)
        area = self._plot_area()
        x_min = rows[0].subset_size_px
        x_max = rows[-1].subset_size_px
        position = event.position()  # type: ignore[attr-defined]
        chosen = min(
            rows,
            key=lambda row: abs(
                position.x() - (
                    area.left()
                    + (row.subset_size_px - x_min)
                    / max(1, x_max - x_min)
                    * area.width()
                )
            ),
        )
        self.subset_selected.emit(int(chosen.subset_size_px))
        event.accept()  # type: ignore[attr-defined]

    def paintEvent(self, _event: object) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        colors = theme.current_theme()
        small_text = _readable_foreground(colors.text_muted, colors.bg_alt)
        chosen_color = _readable_foreground(
            colors.accent_bright, colors.bg_alt)
        painter.fillRect(self.rect(), QColor(colors.bg_alt))
        result = self._result
        if result is None or not result.candidates:
            return
        rows = tuple(result.candidates)
        area = self._plot_area()
        x_min, x_max = rows[0].subset_size_px, rows[-1].subset_size_px
        y_min, y_max, y_ticks = _plateau_y_scale(rows)

        def point(row: Stage2CandidateEvidence) -> QPointF:
            x = area.left() + (row.subset_size_px - x_min) / max(1, x_max - x_min) * area.width()
            y = area.top() + (y_max - row.valid_point_ratio) / max(1.0e-9, y_max - y_min) * area.height()
            return QPointF(x, y)

        axis_pen = QPen(QColor(small_text), 1.4)
        painter.setFont(self._label_font())
        painter.setPen(QColor(small_text))
        painter.drawText(
            QRectF(area.left(), 5, area.width(), 22),
            Qt.AlignLeft | Qt.AlignVCenter,
            f"{tr('高いほど良好')} / {tr('○は探索範囲未確認')}",
        )
        for value in y_ticks:
            y = area.top() + (y_max - value) / (y_max - y_min) * area.height()
            painter.setPen(axis_pen)
            painter.drawLine(QPointF(area.left() - 6, y), QPointF(area.left(), y))
            painter.setPen(QColor(small_text))
            painter.drawText(
                QRectF(30, y - 9, area.left() - 40, 18),
                Qt.AlignRight | Qt.AlignVCenter,
                f"{value*100.0:.1f}%",
            )
        painter.setPen(axis_pen)
        painter.drawLine(area.topLeft(), area.bottomLeft())
        painter.drawLine(area.bottomLeft(), area.bottomRight())
        path = QPainterPath()
        path.moveTo(point(rows[0]))
        for row in rows[1:]:
            path.lineTo(point(row))
        painter.setPen(QPen(QColor(theme.c("accent_bright")), 2.5))
        painter.drawPath(path)
        for row in rows:
            pos = point(row)
            painter.setPen(QPen(QColor(
                theme.c("accent_bright") if row.search_resolved else theme.c("status_warn")), 2))
            painter.setBrush(QColor(
                theme.c("accent_bright") if row.search_resolved else theme.c("bg_alt")))
            painter.drawEllipse(pos, 4, 4)
        for row in _spaced_x_tick_rows(rows, area.width()):
            pos = point(row)
            painter.setPen(axis_pen)
            painter.drawLine(
                QPointF(pos.x(), area.bottom()),
                QPointF(pos.x(), area.bottom() + 6),
            )
            painter.setPen(QColor(small_text))
            painter.drawText(
                QRectF(pos.x() - 24, area.bottom() + 7, 48, 18),
                Qt.AlignCenter,
                str(row.subset_size_px),
            )
        default_choice = next(
            (
                row for row in rows
                if row.subset_size_px == result.selected_subset_size_px
            ),
            None,
        )
        chosen = next(
            (
                row for row in rows
                if row.subset_size_px == self._selected_subset_size_px
            ),
            default_choice,
        )
        if chosen is not None:
            chosen_pos = point(chosen)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(chosen_color), 3))
            if _has_recommendation(result):
                painter.drawEllipse(chosen_pos, 7, 7)
            else:
                painter.drawRect(QRectF(
                    chosen_pos.x() - 7,
                    chosen_pos.y() - 7,
                    14,
                    14,
                ))
        painter.setPen(QColor(small_text))
        painter.drawText(
            QRectF(area.left(), self.height() - 24, area.width(), 18),
            Qt.AlignCenter,
            _axis_label(tr("サブセットサイズ [px]")),
        )
        painter.save()
        painter.translate(18, area.center().y())
        painter.rotate(-90)
        painter.drawText(
            QRectF(-area.height() / 2.0, -10, area.height(), 20),
            Qt.AlignCenter,
            _axis_label(tr("DIC解析成功率 [%]")),
        )
        painter.restore()


class SimpleOptimizerReportDialog(QDialog):
    """Compare the tested subset sizes in a chart; the user picks the final size."""

    stage3_requested = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        colors = theme.current_theme()
        small_on_base = _readable_foreground(
            colors.text_muted, colors.bg_base)
        self._result: Optional[Stage2ReportResult] = None
        self._bundle_dir: Optional[Path] = None
        self.setWindowTitle(tr("サブセットサイズの比較"))
        self.resize(900, 680)
        self.setMinimumSize(680, 460)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(10)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        self._title = QLabel()
        self._title.setWordWrap(True)
        self._title.setStyleSheet(
            f"color:{theme.c('text_bright')};font-size:25px;font-weight:700;")
        self._subtitle = QLabel()
        self._subtitle.setWordWrap(True)
        self._subtitle.setStyleSheet(f"color:{small_on_base};font-size:11px;")
        title_box.addWidget(self._title)
        title_box.addWidget(self._subtitle)
        header.addLayout(title_box, 1)
        self._badge = QLabel()
        self._badge.setAlignment(Qt.AlignCenter)
        self._badge.setMinimumWidth(150)
        header.addWidget(self._badge)
        outer.addLayout(header)

        self._overview = QWidget()
        overview_layout = QVBoxLayout(self._overview)
        overview_layout.setContentsMargins(8, 8, 8, 8)
        overview_layout.setSpacing(10)

        self._interpretation = QLabel()
        self._interpretation.setWordWrap(True)
        self._interpretation.setStyleSheet(
            f"background:{theme.c('bg_alt')};border-left:4px solid {theme.c('accent_bright')};"
            f"padding:10px;color:{theme.c('text_primary')};")
        overview_layout.addWidget(self._interpretation)

        chooser = QFrame()
        chooser.setObjectName("subsetChoice")
        chooser.setStyleSheet(
            f"QFrame#subsetChoice{{background:{theme.c('bg_alt')};"
            f"border:1px solid {theme.c('border')};border-radius:10px;}}")
        chooser_layout = QVBoxLayout(chooser)
        chooser_layout.setContentsMargins(12, 10, 12, 10)
        chooser_layout.setSpacing(6)
        chooser_row = QHBoxLayout()
        self._chooser_label = QLabel(tr("比較するサブセット"))
        self._chooser_label.setStyleSheet(
            f"color:{theme.c('text_primary')};font-weight:700;")
        chooser_row.addWidget(self._chooser_label)
        self._subset_combo = QComboBox()
        self._subset_combo.setAccessibleName(tr("比較するサブセット"))
        self._subset_combo.currentIndexChanged.connect(
            self._on_subset_choice_changed)
        chooser_row.addWidget(self._subset_combo, 1)
        self._choice_value = QLabel()
        self._choice_value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        chooser_row.addWidget(self._choice_value)
        chooser_layout.addLayout(chooser_row)
        overview_layout.addWidget(chooser)

        self._chart = Stage2PlateauChart()
        self._chart.subset_selected.connect(self._select_subset_from_chart)
        overview_layout.addWidget(self._chart)

        self._metric_definition = QLabel(_dic_success_rate_summary())
        self._metric_definition.setWordWrap(True)
        self._metric_definition.setToolTip(_dic_success_rate_tooltip())
        self._metric_definition.setStyleSheet(
            f"color:{small_on_base};font-size:11px;")
        overview_layout.addWidget(self._metric_definition)

        self._overview_scroll = QScrollArea()
        self._overview_scroll.setWidgetResizable(True)
        self._overview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._overview_scroll.setFrameShape(QFrame.NoFrame)
        self._overview_scroll.setWidget(self._overview)
        outer.addWidget(self._overview_scroll, 1)

        self._record_label = QLabel(self)
        self._record_label.hide()
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._start_stage3 = QPushButton(
            tr("選んだサブセットで位置・空間処理を比較…"))
        self._start_stage3.setEnabled(False)
        self._start_stage3.clicked.connect(self._request_next_comparison)
        buttons.addWidget(self._start_stage3)
        self._save_html = QPushButton(tr("HTML保存…"))
        self._save_html.clicked.connect(self._save_html_report)
        buttons.addWidget(self._save_html)
        self._save_json = QPushButton(tr("JSON保存…"))
        self._save_json.clicked.connect(self._save_json_report)
        buttons.addWidget(self._save_json)
        close = QPushButton(tr("閉じる"))
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        outer.addLayout(buttons)

    @property
    def selected_subset_size_px(self) -> Optional[int]:
        """Return the user's current choice, or ``None`` before a result."""

        value = self._subset_combo.currentData()
        return None if value is None else int(value)

    @property
    def available_subset_sizes_px(self) -> tuple[int, ...]:
        """Return every evaluated size offered to the user."""

        return tuple(
            int(self._subset_combo.itemData(index))
            for index in range(self._subset_combo.count())
        )

    def set_selected_subset(self, subset_size_px: int) -> None:
        """Restore a choice only when that size was evaluated in this result."""

        index = self._subset_combo.findData(int(subset_size_px))
        if index < 0:
            raise ValueError("subset size was not evaluated in this result")
        self._subset_combo.setCurrentIndex(index)

    def set_result(
        self,
        result: Stage2ReportResult,
        *,
        bundle_dir: Optional[Path] = None,
    ) -> None:
        self._result = result
        self._bundle_dir = Path(bundle_dir) if bundle_dir is not None else None
        self._title.setText(tr("サブセットサイズの比較"))
        self._subtitle.setText(
            f"{_source_title(result)} · "
            + tr("{count:,}枚").format(count=result.frame_count)
            + f" · {tr('探索範囲')} ±{result.search_range_px} px"
        )
        self._subtitle.setToolTip(result.source_path)
        has_recommendation = _has_recommendation(result)
        if result.step2_passed:
            self._badge.setText(tr("比較完了"))
            badge_base = theme.c("status_ok")
        elif _failed_full_recording(result):
            self._badge.setText(tr("推奨なし"))
            badge_base = theme.c("status_error")
        else:
            self._badge.setText(tr("推奨なし"))
            badge_base = theme.c("status_warn")
        badge_color = _readable_badge_background(
            badge_base, theme.c("on_accent"))
        self._badge.setStyleSheet(
            f"background:{badge_color};color:{theme.c('on_accent')};"
            "padding:9px 14px;border-radius:14px;font-weight:700;")
        if has_recommendation:
            label = tr("暫定の推奨") if is_provisional_recommendation(result) else tr("推奨")
            self._interpretation.setText(
                f"{label}: "
                f"{result.selected_subset_size_px}×"
                f"{result.selected_subset_size_px} px"
                f" — {_recommendation_reason(result)}"
            )
            self._chooser_label.setText(tr("比較するサブセット"))
            self._subset_combo.setAccessibleName(tr("比較するサブセット"))
        else:
            self._interpretation.setText(
                _no_recommendation_explanation(result))
            self._chooser_label.setText(tr("比較するサブセット"))
            self._subset_combo.setAccessibleName(tr("比較するサブセット"))

        self._subset_combo.blockSignals(True)
        self._subset_combo.clear()
        for row in result.candidates:
            suffix = ""
            if not row.search_resolved:
                suffix += tr("（探索範囲を再確認）")
            label = tr("{size}×{size} px — {ratio}{suffix}").format(
                size=row.subset_size_px,
                ratio=_pct(row.valid_point_ratio, 3),
                suffix=suffix,
            )
            self._subset_combo.addItem(label, int(row.subset_size_px))
        selected_index = (
            self._subset_combo.findData(int(result.selected_subset_size_px))
            if result.selected_subset_size_px is not None else
            -1
        )
        self._subset_combo.setCurrentIndex(max(0, selected_index))
        self._subset_combo.blockSignals(False)
        self._chart.set_result(result)
        self._on_subset_choice_changed(self._subset_combo.currentIndex())
        if not has_recommendation:
            self._start_stage3.setEnabled(False)
            self._start_stage3.setToolTip(
                _no_recommendation_explanation(result))
        record_tooltip = (
            str(self._bundle_dir)
            if self._bundle_dir is not None else (
                tr("入力照合記録なし")
                if not result.input_content_sha256 else ""
            )
        )
        self._record_label.clear()
        self._record_label.setToolTip(record_tooltip)
        self._save_html.setToolTip(record_tooltip)
        self._save_json.setToolTip(record_tooltip)

    def _select_subset_from_chart(self, subset_size_px: int) -> None:
        self.set_selected_subset(subset_size_px)

    def _on_subset_choice_changed(self, _index: int) -> None:
        result = self._result
        subset = self.selected_subset_size_px
        if result is None or subset is None:
            self._choice_value.clear()
            return
        evidence = next(
            row for row in result.candidates
            if row.subset_size_px == subset)
        choice_text = _pct(evidence.valid_point_ratio, 3)
        if not evidence.search_resolved:
            choice_text += tr(" · 探索範囲を再確認")
        self._choice_value.setText(choice_text)
        self._chart.set_selected_subset(subset)
        self._start_stage3.setText(
            tr("{size}×{size}で位置・空間処理を比較…").format(size=subset))

    def _request_next_comparison(self) -> None:
        if self._result is None or not _has_recommendation(self._result):
            return
        subset = self.selected_subset_size_px
        if subset is not None:
            self.stage3_requested.emit(subset)

    def set_stage3_start_enabled(self, enabled: bool, reason: str = "") -> None:
        """Use the caller's availability flag; also require a recommendation."""

        has_recommendation = (
            self._result is not None
            and _has_recommendation(self._result)
        )
        self._start_stage3.setEnabled(bool(enabled) and has_recommendation)
        tooltip = str(reason)
        if self._result is not None and not has_recommendation:
            tooltip = _no_recommendation_explanation(self._result)
        self._start_stage3.setToolTip(tooltip)

    def _save_html_report(self) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("HTMLレポートを保存"),
            save_locations.start_path("reports", "subset_comparison_report.html"),
            "HTML (*.html)")
        if not path:
            return
        save_locations.remember("reports", path)
        try:
            Path(path).write_text(
                render_stage2_html(self._result), encoding="utf-8", newline="\n")
        except OSError:
            QMessageBox.critical(
                self, tr("保存エラー"),
                tr("ファイルを保存できませんでした。保存先とアクセス権を確認してください。"))

    def _save_json_report(self) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("JSONを保存"),
            save_locations.start_path("reports", "subset_comparison_result.json"),
            "JSON (*.json)")
        if not path:
            return
        save_locations.remember("reports", path)
        try:
            Path(path).write_text(
                self._result.to_json(), encoding="utf-8", newline="\n")
        except OSError:
            QMessageBox.critical(
                self, tr("保存エラー"),
                tr("ファイルを保存できませんでした。保存先とアクセス権を確認してください。"))

__all__ = [
    "SimpleOptimizerReportDialog",
    "Stage2PlateauChart",
    "render_stage2_html",
    "render_stage2_markdown",
    "write_stage2_result_bundle",
]
