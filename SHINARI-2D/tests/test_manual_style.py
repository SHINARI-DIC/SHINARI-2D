"""Check the terminology, structure, links and figures of the built-in manuals."""

from __future__ import annotations

import html
import re
import struct
from pathlib import Path

import pytest

from src.gui.help_text import get_help

_ROOT = Path(__file__).resolve().parents[1]
_ASSETS = _ROOT / "assets" / "manual"
_MAX_IMAGE_WIDTH = 740

_KINDS = ("simple", "detailed")
_LANGUAGES = ("ja", "en")
_MANUALS = [(kind, language) for kind in _KINDS for language in _LANGUAGES]
# The French manuals follow the English ones; they share the structural checks
# (figures, references, headings, tags), not the Japanese/English terminology checks.
_STRUCTURE_LANGUAGES = ("ja", "en", "fr")
_STRUCTURE_MANUALS = [(kind, language) for kind in _KINDS for language in _STRUCTURE_LANGUAGES]

_QT_TAGS = {
    "a", "b", "br", "code", "div", "h1", "h2", "h3", "h4", "i", "img", "li", "ol", "p",
    "span", "table", "td", "th", "tr", "ul",
}
_VOID_TAGS = {"br", "img", "hr"}
_JAPANESE = re.compile(r"[　-〿぀-ヿ㐀-鿿＀-￯]")

# Words that belong to Lab Mode. The quick manual stays with Standard Mode.
_LAB_MODE_WORDS = {
    "ja": (
        "muDIC", "段階的", "逐次参照", "大域動き", "変位平滑", "ゴースト", "ひずみ源", "非圧縮",
        "相関重み", "時系列推定", "位置・空間", "真値", "研究モード", "IC-GN", "ε_zz", "適応参照",
    ),
    "en": (
        "muDIC", "rogressive", "ncremental correlation", "lobal motion", "isp. smooth",
        "isplacement smoothing", "tatic artifact", "train source", "ubset shape function",
        "ncompressib", "orrelation-weighted", "ime-series estimation",
        "patial processing comparison", "ground truth", "ground-truth", "Lab Mode",
        "IC-GN", "ε_zz", "daptive ref",
    ),
}

# Terminology table: (forbidden forms, strings blanked first, sections allowed, sections searched).
# A form with Japanese searches the Japanese manuals and an ASCII form the English ones;
# "ja:" and "both:" name the languages. Update this table when the manual terminology changes.
_FORBIDDEN = (
    (('元データ', '元入力', 'source data', 'source media', 'source video', 'source frame',),
     ('［元データ］',), (), ()),
    (('各コマ',),
     (), (), ()),
    (('TIFFの連番', 'PNGの連番', '連番画像', 'numbered images', 'numbered sequence image',),
     (), (), ()),
    (('マルチページTIFF',),
     (), (), ()),
    (('参照フレーム', '基準画像', '基準フレーム', '基準として', '基準状態', 'reference frame', 'Reference frame',),
     ('［参照フレーム］', '［基準画像番号:］', '基準画像番号',), (), ()),
    (('対象画像', 'analyzed image', 'analysis image', 'target image',),
     (), (), ()),
    (('現在フレーム',),
     (), (), ()),
    (('背景の明るさの基準画像', 'background intensity reference image',),
     (), (), ()),
    (('公式ロゴサンプル', 'ロゴサンプル', 'official logo sample', 'logo sample',),
     (), (), ()),
    (('スペックル模様', 'スペックルパターン',),
     (), (), ()),
    (('ピクセル',),
     ('サブピクセル',), (), ()),
    (('雑音',),
     ('信号対雑音比',), (), ()),
    (('解析点', '処理点', '計測点', '追跡点', 'analysis point', 'tracking point', 'attempted point', 'evaluation point',),
     (), (), ()),
    (('解析グリッド', 'グリッドセル',),
     (), (), ()),
    (('observation point',),
     (), (), ()),
    (('評価点',),
     ('各軸の評価点数',), ('sec-9',), ()),
    (('欠損', '無効値', '値を得られなかった点', '値を得られない点', 'missing measurement', 'missing point',),
     (), (), ()),
    (('測定位置', 'measured position',),
     (), (), ()),
    (('matching position',),
     (), (), ()),
    (('探索位置', 'search position',),
     (), (), ()),
    (('探索窓', 'search window',),
     (), (), ()),
    (('十字マーカー', '中心十字', '中心マーク', 'center marker', 'center cross',),
     (), (), ()),
    (('テンプレート', 'template', 'the reference of the subset',),
     (), (), ()),
    (('格子間隔', 'grid spacing', 'Grid spacing', 'grid step', 'Grid step',),
     (), (), ()),
    (('解析領域', '関心領域', '解析対象', 'analysis region', 'Analysis region',),
     ('関心領域（Region of Interest', 'ROI（関心領域）',), (), ()),
    (('解析範囲', '入力範囲', '選択範囲', '解析する範囲', 'analysis range', 'input range', 'selected range',),
     ('解析範囲（ROI）',), (), ()),
    (('フレームレート', '撮影FPS', '撮影速度（FPS）', 'recording rate', 'capture rate', 'Capture rate',),
     (), (), ()),
    (('実効サンプリング周波数', 'effective sampling frequency',),
     (), (), ()),
    (('解析に使ったフレーム間隔', 'frame interval used for analysis',),
     (), (), ()),
    (('時間フィルタ', '時間処理', '時間方向の後処理', 'temporal filter', 'temporal processing', 'temporal post-processing',),
     (), (), ()),
    (('時間統合', 'temporal integration', 'temporal estimation', 'Temporal estimation',),
     (), (), ()),
    (('DIC生結果', 'DIC結果', '元の結果', '元のDIC', '原測定', 'original result', 'original DIC', 'original measurement', 'raw DIC result',),
     (), (), ()),
    (('空間補正', '空間方向の補正', '空間方向の後処理', '後処理・補正', 'spatial correction', 'spatial post-processing',),
     (), (), ()),
    (('置換候補', 'rematching evidence',),
     (), (), ()),
    (('画像置換', 'image replacement', 'replacement candidate', 'image candidate',),
     (), (), ()),
    (('来歴', 'source 1', 'source 2', 'source 3',),
     (), (), ()),
    (('フィッティング', 'polynomial fitting',),
     (), (), ()),
    (('ひずみ分布', 'ひずみマップ', '変位マップ', '変位分布',),
     (), (), ()),
    (('相関の良否', '相関の品質', 'correlation score', 'matching score', '相関係数',),
     (), ('sec-11',), ()),
    (('異常値', '異常点',),
     (), (), ()),
    (('垂直ひずみ', '法線ひずみ', '横/縦のひずみ',),
     (), (), ()),
    (('厚さ方向ひずみ', '奥行き方向のひずみ', '面外ひずみ', 'thickness-direction strain',),
     (), (), ()),
    (('ひずみの定義', 'strain definition',),
     (), (), ()),
    (('both:Green–Lagrange',),
     (), (), ()),
    (('真のひずみ', 'true strain',),
     (), (), ('sec-9',)),
    (('ガウスローパス', 'Gaussian low-pass',),
     (), (), ()),
    (('公称VSG', 'nominal local VSG width', 'strain footprint', 'Strain footprint',),
     (), (), ()),
    (('トレードオフ',),
     (), (), ()),
    (('サブピクセル推定', 'サブピクセル位置推定', 'subpixel position-estimation', 'subpixel interpolation', 'Subpixel interpolation',),
     (), (), ()),
    (('Bスプライン',),
     (), (), ()),
    (('既知変位', '既知変形', '既知信号', 'known signal',),
     (), (), ()),
    (('標準モード', '通常モード', '通常解析', 'Standard mode', 'Normal mode', 'Standard analysis',),
     (), (), ()),
    (('ja:Lab Mode', 'Research mode', 'research mode',),
     (), (), ()),
    (('研究機能', '研究用', '実験的', '検証中', 'research feature', 'research method', 'research control', 'experimental feature', 'under validation',),
     (), (), ()),
    (('パラメータ最適化', 'Parameter optimization', 'optimizer',),
     (), (), ()),
    (('真値付き比較', '拡張最適化', '研究モードの最適化', 'Extended optimization', 'ground-truth comparison', 'Lab Mode optimization', 'position and spatial processing comparison', 'Position and spatial processing comparison',),
     (), (), ()),
    (('known-truth image',),
     (), (), ()),
    (('known truth', 'Known truth',),
     (), (), ()),
    (('結果の報告', '比較レポート', 'result report', 'comparison report', 'result screen', 'Result screen',),
     (), (), ()),
    (('解析のプリセット', '設定JSON', 'JSON設定ファイル', '一括用の設定', 'settings JSON', 'JSON settings file', 'batch settings',),
     (), (), ()),
    (('画像処理のプリセット',),
     (), (), ()),
    (('図のスタイル', 'graph style',),
     (), (), ()),
    (('出力先',),
     (), (), ()),
    (('エクスポート',),
     ('動画エクスポート', '静止画エクスポート',), (), ()),
    (('前処理',),
     (), (), ()),
    (('パイプライン', 'pipeline',),
     ('処理パイプライン',), (), ()),
    (('結果フォルダ', '処理後の画像フォルダ', 'result folder', 'processed folder',),
     (), (), ()),
    (('単独解析',),
     (), (), ()),
    (('both:Portable',),
     (), (), ()),
    (('メイン画面', '主画面',),
     (), (), ()),
    (('画像ビュー', '画像表示部', 'ビュー領域',),
     (), (), ()),
    (('サイドバー', '左ペイン', 'left panel', 'sidebar',),
     (), (), ()),
    (('スピンボックス', 'ドロップダウン', 'spin box', 'dropdown',),
     (), (), ()),
    (('チェックを入れ', 'チェックを外', 'チェックが入', 'ON', 'OFF',),
     (), (), ()),
    (('初期設定', '既定', 'デフォルト',),
     (), (), ()),
    (('確認画面',),
     (), (), ()),
    (('このマニュアル', '本マニュアル',),
     (), (), ()),
    (('本ソフト', '本アプリ',),
     (), (), ()),
    (('パソコン',),
     (), (), ()),
    (('導入',),
     (), (), ()),
    (('ja:GUI',),
     (), (), ()),
    (('ghost', 'Ghost',),
     (), (), ()),
    (('sequential reference update', 'Sequential reference update', 'Sequential ref update',),
     (), (), ()),
    (('motion compensation', 'Global motion comp.',),
     (), (), ()),
    (('Engineering',),
     (), (), ()),
    (('Grid diff', 'IC-GN gradient',),
     (), (), ()),
    (('fixed to initial position', 'follow deformation',),
     (), (), ()),
)


def _body(kind: str, language: str) -> str:
    return re.sub(r"<style>.*?</style>", "", get_help(kind, language), flags=re.S)


def _visible(fragment: str) -> str:
    """Return the text a reader sees, without tags or code."""
    text = re.sub(r"<code\b[^>]*>.*?</code>", " ", fragment, flags=re.S)
    text = re.sub(r"</(?:td|th|p|li|div|h[1-4])>|<br\s*/?>", "\n", text)
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def _sections(kind: str, language: str) -> dict[str, str]:
    """Split a manual at its chapter anchors; the quick manual is one section."""
    body = _body(kind, language)
    if kind == "simple":
        return {"simple": body}
    pieces = re.split(r'<a name="(sec-[^"]+)"></a>', body)
    sections = {"front": pieces[0]}
    sections.update(zip(pieces[1::2], pieces[2::2]))
    return sections


def _headings(body: str) -> list[tuple[str, str]]:
    return [
        (level, " ".join(_visible(title).split()))
        for level, title in re.findall(r"<(h[1-4])\b[^>]*>(.*?)</h[1-4]>", body, flags=re.S)
    ]


def _section_numbers(language: str) -> set[str]:
    numbers = set()
    for level, title in _headings(_body("detailed", language)):
        match = re.match(r"(\d+(?:\.\d+)?)[. ]", title)
        if match and level in ("h2", "h3"):
            numbers.add(match.group(1))
    return numbers


def _images(kind: str, language: str) -> list[str]:
    return re.findall(r"<img\b[^>]*>", _body(kind, language))


def _source(tag: str) -> str:
    return re.search(r'src="([^"]+)"', tag).group(1)


def _png_width(path: Path) -> int:
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">I", header[16:20])[0]


@pytest.mark.parametrize("kind,language", _STRUCTURE_MANUALS)
def test_manual_image_tags_follow_the_figure_rule(kind, language):
    for tag in _images(kind, language):
        assert _source(tag).startswith(f"{language}/"), tag
        assert 'style="max-width:100%"' in tag, tag
        assert "width=" not in tag.replace("max-width", ""), tag


@pytest.mark.parametrize("kind", _KINDS)
def test_manuals_show_the_same_figures_in_both_languages(kind):
    names = [
        [Path(_source(tag)).name for tag in _images(kind, language)]
        for language in _STRUCTURE_LANGUAGES
    ]
    assert all(other == names[0] for other in names[1:])


@pytest.mark.parametrize("kind,language", _STRUCTURE_MANUALS)
def test_manual_images_exist_and_fit_the_page(kind, language):
    if not _ASSETS.is_dir():
        pytest.skip("assets/manual is not present")
    for tag in _images(kind, language):
        path = _ASSETS / _source(tag)
        assert path.is_file(), path
        assert _png_width(path) <= _MAX_IMAGE_WIDTH, path


@pytest.mark.parametrize("kind,language", _STRUCTURE_MANUALS)
def test_manual_section_references_and_links_resolve(kind, language):
    body = _body(kind, language)
    numbers = _section_numbers(language)
    missing = [ref for ref in re.findall(r"§(\d+(?:\.\d+)?)", _visible(body)) if ref not in numbers]
    assert missing == []
    anchors = set(re.findall(r'<a name="([^"]+)"', body))
    assert set(re.findall(r'href="#([^"]+)"', body)) <= anchors


@pytest.mark.parametrize("kind,language", _STRUCTURE_MANUALS)
def test_manual_section_references_are_not_in_parentheses(kind, language):
    assert re.findall(r"[（(]\s*§[^）)]*[）)]", _visible(_body(kind, language))) == []


@pytest.mark.parametrize("kind", _KINDS)
def test_manual_headings_match_between_languages(kind):
    ja, en, fr = (_headings(_body(kind, language)) for language in _STRUCTURE_LANGUAGES)
    assert [level for level, _title in ja] == [level for level, _title in en]
    assert [level for level, _title in fr] == [level for level, _title in en]
    number = re.compile(r"\d+(?:\.\d+)?(?=[. ])")
    for (_level, ja_title), (_level, en_title), (_level, fr_title) in zip(ja, en, fr):
        ja_number, en_number = number.match(ja_title), number.match(en_title)
        fr_number = number.match(fr_title)
        assert (ja_number and ja_number.group(0)) == (en_number and en_number.group(0))
        assert (fr_number and fr_number.group(0)) == (en_number and en_number.group(0))


@pytest.mark.parametrize("kind,language", _STRUCTURE_MANUALS)
def test_manual_tags_are_known_and_balanced(kind, language):
    stack: list[str] = []
    for closing, tag, self_closing in re.findall(
        r"<(/?)([a-zA-Z0-9]+)[^>]*?(/?)>", _body(kind, language)
    ):
        tag = tag.lower()
        assert tag in _QT_TAGS
        if tag in _VOID_TAGS or self_closing:
            continue
        if closing:
            assert stack and stack[-1] == tag, (tag, stack[-3:])
            stack.pop()
        else:
            stack.append(tag)
    assert stack == []


@pytest.mark.parametrize("language", _LANGUAGES)
def test_quick_manual_has_no_lab_mode_words(language):
    text = _visible(_body("simple", language))
    assert [word for word in _LAB_MODE_WORDS[language] if word in text] == []


def _form_plan(form: str) -> tuple[tuple[str, ...], re.Pattern]:
    languages = None
    if form.startswith("ja:"):
        languages, form = ("ja",), form[3:]
    elif form.startswith("both:"):
        languages, form = _LANGUAGES, form[5:]
    japanese = bool(_JAPANESE.search(form))
    if languages is None:
        languages = ("ja",) if japanese else ("en",)
    if japanese:
        return languages, re.compile(re.escape(form))
    return languages, re.compile(rf"(?<![A-Za-z0-9]){re.escape(form)}s?(?![A-Za-z0-9])")


@pytest.mark.parametrize("language", _LANGUAGES)
def test_manuals_avoid_the_forbidden_terms(language):
    sections = {
        name: _visible(text)
        for kind in _KINDS
        for name, text in _sections(kind, language).items()
    }
    found = []
    for forms, excluded, allowed, only in _FORBIDDEN:
        for form in forms:
            languages, pattern = _form_plan(form)
            if language not in languages:
                continue
            for name, text in sections.items():
                if name in allowed or (only and name not in only):
                    continue
                for item in excluded:
                    text = text.replace(item, " " * len(item))
                found.extend((name, form) for _match in pattern.finditer(text))
    assert found == []
