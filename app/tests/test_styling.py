"""Chrome tokens meet WCAG AA. Figure colours are untouched."""

from pathlib import Path

from utils.styling import (
    ACCENT,
    BORDER,
    INK,
    MUTED,
    ON_ACCENT,
    ON_SIDEBAR,
    SIDEBAR,
    SURFACE,
    chrome_css,
)

_FIGURE_HUES = {
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#bcbd22",
    "#17becf",
    "#1f77b4",
}
_CMS2_2 = "#9467bd"
_CMS4_1 = "#e377c2"
_RETIRED_GOLD = "D4" + "AF37"
_RETIRED_TEAL = "1B" + "5E4E"
_RETIRED_GOLD_SYM = "CHU" + "LA_GOLD"
_RETIRED_TEAL_SYM = "CHU" + "LA_TEAL"
_OWNER_GREP = (_RETIRED_GOLD, _RETIRED_TEAL, _RETIRED_GOLD_SYM, _RETIRED_TEAL_SYM)
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _srgb_to_lin(channel: float) -> float:
    if channel <= 0.04045:
        return channel / 12.92
    return ((channel + 0.055) / 1.055) ** 2.4


def _rel_luminance(hex_color: str) -> float:
    value = hex_color.lstrip("#")
    red = int(value[0:2], 16) / 255
    green = int(value[2:4], 16) / 255
    blue = int(value[4:6], 16) / 255
    return 0.2126 * _srgb_to_lin(red) + 0.7152 * _srgb_to_lin(green) + 0.0722 * _srgb_to_lin(blue)


def contrast_ratio(foreground: str, background: str) -> float:
    lighter = max(_rel_luminance(foreground), _rel_luminance(background))
    darker = min(_rel_luminance(foreground), _rel_luminance(background))
    return (lighter + 0.05) / (darker + 0.05)


def test_no_brand_symbol_names():
    import utils.styling as styling

    marker = "CHU" + "LA_"
    banned = [name for name in dir(styling) if name.startswith(marker) or name.startswith("MUIC_")]
    assert banned == []


def test_tokens_are_not_figure_or_retired_hues():
    tokens = {INK, SURFACE, MUTED, ACCENT, BORDER, SIDEBAR, ON_ACCENT, ON_SIDEBAR}
    lowered = {token.lower() for token in tokens}
    assert lowered.isdisjoint(_FIGURE_HUES)
    assert ("#" + _RETIRED_GOLD.lower()) not in lowered
    assert ("#" + _RETIRED_TEAL.lower()) not in lowered


def test_palette_matches_sourced_hexes():
    assert SIDEBAR.lower() == "#502b80"
    assert ACCENT.lower() == "#db5f8e"
    assert SURFACE.lower() == "#ffffff"
    assert ON_SIDEBAR == SURFACE
    assert ON_ACCENT == INK


def test_wcag_aa_body_and_sidebar_text():
    assert contrast_ratio(INK, SURFACE) >= 4.5
    assert contrast_ratio(ON_SIDEBAR, SIDEBAR) >= 4.5
    assert contrast_ratio(MUTED, SURFACE) >= 4.5
    assert contrast_ratio(ON_ACCENT, ACCENT) >= 4.5


def test_chrome_css_uses_tokens_not_old_palette():
    css = chrome_css().lower()
    assert ("#" + _RETIRED_GOLD.lower()) not in css
    assert ("#" + _RETIRED_TEAL.lower()) not in css
    assert SIDEBAR.lower() in css
    assert ACCENT.lower() in css
    assert SURFACE.lower() in css
    assert ON_SIDEBAR.lower() in css


def test_main_chips_are_not_accent_or_sidebar():
    css = chrome_css()
    start = css.index('[data-testid="stMain"] [data-baseweb="tag"] {')
    end = css.index("}", start)
    block = css[start:end]
    assert ACCENT not in block
    assert SIDEBAR not in block
    assert BORDER in block


def test_streamlit_config_matches_tokens():
    text = (_REPO_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert f'primaryColor = "{ACCENT}"' in text
    assert f'backgroundColor = "{SURFACE}"' in text
    assert f'textColor = "{INK}"' in text
    assert f'secondaryBackgroundColor = "{SURFACE}"' in text
    assert ("#" + _RETIRED_GOLD) not in text
    assert ("#" + _RETIRED_TEAL) not in text


def test_sidebar_module_has_no_hex_literals():
    text = (_REPO_ROOT / "utils" / "sidebar.py").read_text(encoding="utf-8")
    assert "chrome_css" in text
    assert "ACCENT" in text
    assert "ON_SIDEBAR" in text
    assert "#502B80" not in text
    assert "#DB5F8E" not in text
    assert ("#" + _RETIRED_GOLD) not in text
    assert ("#" + _RETIRED_TEAL) not in text


def test_sidebar_purple_is_darker_than_cms2_2():
    assert _rel_luminance(SIDEBAR) < _rel_luminance(_CMS2_2)
    assert contrast_ratio(SIDEBAR, _CMS2_2) >= 2.0


def test_accent_is_not_cms4_1():
    assert ACCENT.lower() != _CMS4_1


# Prose records (plan, changelog, gate notes) legitimately NAME the retired
# tokens as evidence that they were removed. The guard is that the palette is
# not USED, not that it is never mentioned, so scan code and config only.
_PROSE_EXEMPT = {"PLAN.md", "CHANGE_LOG.md", "HANDOFF.md"}


def test_repo_has_no_retired_palette_tokens():
    hits = []
    for path in _REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in {".py", ".toml", ".md"}:
            continue
        if ".venv" in path.parts:
            continue
        if path.name in _PROSE_EXEMPT or "audit" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for needle in _OWNER_GREP:
            if needle in text:
                hits.append(f"{path.relative_to(_REPO_ROOT)}:{needle}")
    assert hits == []
