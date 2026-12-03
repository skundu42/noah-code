"""Shared semantic color palettes for Noah Code frontends."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

BuiltinThemeName = Literal[
    "atom-one-dark",
    "noah-ocean",
    "graphite",
    "high-contrast",
    "daylight",
    "tokyo-night",
    "catppuccin-mocha",
    "catppuccin-latte",
    "dracula",
    "nord",
    "gruvbox-dark",
    "rose-pine",
    "one-light",
]

# ThemeName admits built-in themes, "auto", and user-defined custom JSON themes.
ThemeName = str

AUTO_THEME_NAME = "auto"
DEFAULT_DARK_THEME: BuiltinThemeName = "atom-one-dark"
DEFAULT_LIGHT_THEME: BuiltinThemeName = "daylight"

_COLOR_FIELDS: tuple[str, ...] = (
    "canvas",
    "surface",
    "raised",
    "border",
    "text",
    "muted",
    "accent",
    "success",
    "warning",
    "error",
)
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_THEME_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class ThemePalette:
    name: ThemeName
    label: str
    description: str
    canvas: str
    surface: str
    raised: str
    border: str
    text: str
    muted: str
    accent: str
    success: str
    warning: str
    error: str
    code_theme: str = "monokai"
    is_light: bool = False

    def css_variables(self) -> dict[str, str]:
        return {
            "nc-canvas": self.canvas,
            "nc-surface": self.surface,
            "nc-raised": self.raised,
            "nc-border": self.border,
            "nc-text": self.text,
            "nc-muted": self.muted,
            "nc-accent": self.accent,
            "nc-success": self.success,
            "nc-warning": self.warning,
            "nc-error": self.error,
        }


THEMES: dict[ThemeName, ThemePalette] = {
    "atom-one-dark": ThemePalette(
        name="atom-one-dark",
        label="Atom One Dark",
        description="Noah's original lavender and teal cockpit",
        canvas="#101012",
        surface="#17171a",
        raised="#222226",
        border="#303036",
        text="#d1d1d6",
        muted="#868690",
        accent="#b8a9ff",
        success="#8bd5ca",
        warning="#e6b673",
        error="#ed8796",
        code_theme="one-dark",
        is_light=False,
    ),
    "noah-ocean": ThemePalette(
        name="noah-ocean",
        label="Noah Ocean",
        description="Deep harbor blue with sea-glass cyan",
        canvas="#07151d",
        surface="#0b202b",
        raised="#12303d",
        border="#245064",
        text="#d7edf2",
        muted="#86a8b2",
        accent="#5bd1d7",
        success="#91d6a8",
        warning="#f3c969",
        error="#ff8178",
        code_theme="nord",
        is_light=False,
    ),
    "graphite": ThemePalette(
        name="graphite",
        label="Graphite",
        description="Neutral charcoal with a precise amber signal",
        canvas="#111111",
        surface="#1a1a1a",
        raised="#282828",
        border="#3b3b3b",
        text="#e4e4e4",
        muted="#969696",
        accent="#f0b35a",
        success="#8dcc8a",
        warning="#f2cb6b",
        error="#f07f82",
        code_theme="github-dark",
        is_light=False,
    ),
    "high-contrast": ThemePalette(
        name="high-contrast",
        label="High Contrast",
        description="Maximum separation for low-vision and bright terminals",
        canvas="#000000",
        surface="#0b0b0b",
        raised="#1c1c1c",
        border="#b8b8b8",
        text="#ffffff",
        muted="#d0d0d0",
        accent="#00e5ff",
        success="#00f59b",
        warning="#ffd400",
        error="#ff6685",
        code_theme="native",
        is_light=False,
    ),
    "daylight": ThemePalette(
        name="daylight",
        label="Daylight",
        description="Crisp paper daylight with deep ink and cobalt signal",
        canvas="#f7f7f9",
        surface="#ffffff",
        raised="#ededf2",
        border="#cfd2dc",
        text="#1b1d24",
        muted="#5f6575",
        accent="#2b59c3",
        success="#1b7f5a",
        warning="#b26a00",
        error="#c43242",
        code_theme="friendly",
        is_light=True,
    ),
    "tokyo-night": ThemePalette(
        name="tokyo-night",
        label="Tokyo Night",
        description="Deep indigo night sky with electric blue and lavender accents",
        canvas="#1a1b26",
        surface="#1f2335",
        raised="#292e42",
        border="#3b4261",
        text="#c0caf5",
        muted="#787c99",
        accent="#7aa2f7",
        success="#9ece6a",
        warning="#e0af68",
        error="#f7768e",
        code_theme="one-dark",
        is_light=False,
    ),
    "catppuccin-mocha": ThemePalette(
        name="catppuccin-mocha",
        label="Catppuccin Mocha",
        description="Soothing pastel dark palette with warm mauve highlights",
        canvas="#1e1e2e",
        surface="#181825",
        raised="#313244",
        border="#45475a",
        text="#cdd6f4",
        muted="#9399b2",
        accent="#cba6f7",
        success="#a6e3a1",
        warning="#f9e2af",
        error="#f38ba8",
        code_theme="dracula",
        is_light=False,
    ),
    "catppuccin-latte": ThemePalette(
        name="catppuccin-latte",
        label="Catppuccin Latte",
        description="Warm daylight pastel palette with crisp sapphire and mauve",
        canvas="#eff1f5",
        surface="#e6e9ef",
        raised="#dce0e8",
        border="#bcc0cc",
        text="#4c4f69",
        muted="#6c6f85",
        accent="#8839ef",
        success="#40a02b",
        warning="#df8e1d",
        error="#d20f39",
        code_theme="friendly",
        is_light=True,
    ),
    "dracula": ThemePalette(
        name="dracula",
        label="Dracula",
        description="Classic vampire twilight with vivid purple and cyan",
        canvas="#282a36",
        surface="#21222c",
        raised="#343746",
        border="#44475a",
        text="#f8f8f2",
        muted="#8b93b8",
        accent="#bd93f9",
        success="#50fa7b",
        warning="#f1fa8c",
        error="#ff5555",
        code_theme="dracula",
        is_light=False,
    ),
    "nord": ThemePalette(
        name="nord",
        label="Nord",
        description="Arctic bluish-grey calm with frost cyan focus",
        canvas="#2e3440",
        surface="#272c36",
        raised="#3b4252",
        border="#4c566a",
        text="#eceff4",
        muted="#9aa5b8",
        accent="#88c0d0",
        success="#a3be8c",
        warning="#ebcb8b",
        error="#bf616a",
        code_theme="nord",
        is_light=False,
    ),
    "gruvbox-dark": ThemePalette(
        name="gruvbox-dark",
        label="Gruvbox Dark",
        description="Retro warm espresso contrast with earthy amber and aqua",
        canvas="#282828",
        surface="#1d2021",
        raised="#3c3836",
        border="#504945",
        text="#ebdbb2",
        muted="#a89984",
        accent="#fabd2f",
        success="#b8bb26",
        warning="#fe8019",
        error="#fb4934",
        code_theme="gruvbox-dark",
        is_light=False,
    ),
    "rose-pine": ThemePalette(
        name="rose-pine",
        label="Rosé Pine",
        description="Soho velvet dark with soft rose, iris, and pine accents",
        canvas="#191724",
        surface="#1f1d2e",
        raised="#26233a",
        border="#403d52",
        text="#e0def4",
        muted="#908caa",
        accent="#ebbcba",
        success="#9ccfd8",
        warning="#f6c177",
        error="#eb6f92",
        code_theme="dracula",
        is_light=False,
    ),
    "one-light": ThemePalette(
        name="one-light",
        label="One Light",
        description="Balanced studio paper light with sharp cobalt and emerald",
        canvas="#fafafa",
        surface="#f0f0f1",
        raised="#e5e5e6",
        border="#d0d0d4",
        text="#383a42",
        muted="#696c77",
        accent="#4078f2",
        success="#50a14f",
        warning="#c18401",
        error="#e45649",
        code_theme="xcode",
        is_light=True,
    ),
}

THEME_NAMES: tuple[ThemeName, ...] = tuple(THEMES)


def custom_themes_dir() -> Path:
    """Return the user custom theme directory (~/.config/noah-code/themes)."""

    return Path.home() / ".config" / "noah-code" / "themes"


def _ansi_bg_is_light(color_index: int) -> bool:
    """Estimate whether an xterm/ANSI background color index is light."""

    if 0 <= color_index <= 15:
        return color_index in {7, 9, 10, 11, 12, 13, 14, 15}
    if 16 <= color_index <= 231:
        offset = color_index - 16
        r = offset // 36
        g = (offset % 36) // 6
        b = offset % 6
        luminance = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 5.0
        return luminance >= 0.55
    if 232 <= color_index <= 255:
        return color_index >= 244
    return False


def detect_terminal_polarity(
    env: Mapping[str, str] | None = None,
) -> Literal["dark", "light"]:
    """Detect whether the host terminal prefers a dark or light palette.

    Inspects explicit hint variables and standard ``COLORFGBG`` (``fg;bg``),
    falling back safely to ``"dark"`` when unknown or malformed.
    """

    source = os.environ if env is None else env

    for hint_key in ("NOAH_TERMINAL_THEME", "TERM_BACKGROUND", "COLORTERM_THEME"):
        raw_hint = source.get(hint_key, "").strip().lower()
        if raw_hint in {"light", "day", "white"}:
            return "light"
        if raw_hint in {"dark", "night", "black"}:
            return "dark"

    vscode_kind = source.get("VSCODE_THEME_KIND", "").strip().lower()
    if "light" in vscode_kind:
        return "light"
    if "dark" in vscode_kind:
        return "dark"

    colorfgbg = source.get("COLORFGBG", "").strip()
    if colorfgbg:
        parts = [part.strip() for part in colorfgbg.split(";") if part.strip()]
        if parts:
            bg_token = parts[-1]
            try:
                bg_code = int(bg_token)
            except ValueError:
                bg_code = -1
            if bg_code >= 0:
                return "light" if _ansi_bg_is_light(bg_code) else "dark"

    apple_style = source.get("APPLE_INTERFACE_STYLE", "").strip().lower()
    if apple_style == "light":
        return "light"
    if apple_style == "dark":
        return "dark"

    return "dark"


def resolve_auto_theme_name(
    env: Mapping[str, str] | None = None,
    *,
    dark_theme: str = DEFAULT_DARK_THEME,
    light_theme: str = DEFAULT_LIGHT_THEME,
) -> str:
    """Resolve ``"auto"`` to a concrete dark or light built-in theme name."""

    return light_theme if detect_terminal_polarity(env) == "light" else dark_theme


def _normalize_hex_color(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not _HEX_COLOR_RE.fullmatch(stripped):
        return None
    if len(stripped) == 4:
        r, g, b = stripped[1], stripped[2], stripped[3]
        return f"#{r}{r}{g}{g}{b}{b}".lower()
    return stripped.lower()


def _safe_code_theme(raw: Any, *, is_light: bool, fallback: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return fallback
    candidate = raw.strip()
    try:
        from pygments.styles import get_style_by_name  # type: ignore[import-untyped]

        get_style_by_name(candidate)
    except Exception:  # noqa: BLE001
        return "friendly" if is_light else "monokai"
    return candidate


def _parse_custom_theme_file(path: Path) -> ThemePalette | None:
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict):
        return None

    raw_name = data.get("name")
    slug_source = raw_name if isinstance(raw_name, str) and raw_name.strip() else path.stem
    name = slug_source.strip().lower()
    if not name or name == AUTO_THEME_NAME or not _THEME_SLUG_RE.fullmatch(name):
        return None

    extends_raw = data.get("extends")
    base_palette: ThemePalette | None = None
    if extends_raw is not None:
        if not isinstance(extends_raw, str):
            return None
        base_palette = THEMES.get(extends_raw.strip().lower())
        if base_palette is None:
            return None

    nested_colors = data.get("colors")
    if nested_colors is not None and not isinstance(nested_colors, dict):
        return None

    resolved_colors: dict[str, str] = {}
    for field_name in _COLOR_FIELDS:
        raw_val: Any = None
        if isinstance(nested_colors, dict) and field_name in nested_colors:
            raw_val = nested_colors[field_name]
        elif field_name in data:
            raw_val = data[field_name]

        if raw_val is not None:
            normalized = _normalize_hex_color(raw_val)
            if normalized is None:
                return None
            resolved_colors[field_name] = normalized
        elif base_palette is not None:
            resolved_colors[field_name] = getattr(base_palette, field_name)
        else:
            return None

    raw_light = data.get("is_light")
    if raw_light is None:
        is_light = base_palette.is_light if base_palette is not None else False
    elif isinstance(raw_light, bool):
        is_light = raw_light
    else:
        return None

    fallback_code_theme = (
        base_palette.code_theme
        if base_palette is not None
        else ("friendly" if is_light else "monokai")
    )
    code_theme = _safe_code_theme(
        data.get("code_theme"),
        is_light=is_light,
        fallback=fallback_code_theme,
    )

    raw_label = data.get("label")
    label = (
        raw_label.strip()
        if isinstance(raw_label, str) and raw_label.strip()
        else name.replace("-", " ").replace("_", " ").title()
    )
    raw_description = data.get("description")
    description = (
        raw_description.strip()
        if isinstance(raw_description, str) and raw_description.strip()
        else f"Custom theme from {path.name}"
    )

    return ThemePalette(
        name=name,
        label=label,
        description=description,
        canvas=resolved_colors["canvas"],
        surface=resolved_colors["surface"],
        raised=resolved_colors["raised"],
        border=resolved_colors["border"],
        text=resolved_colors["text"],
        muted=resolved_colors["muted"],
        accent=resolved_colors["accent"],
        success=resolved_colors["success"],
        warning=resolved_colors["warning"],
        error=resolved_colors["error"],
        code_theme=code_theme,
        is_light=is_light,
    )


def load_custom_themes(themes_dir: Path | None = None) -> dict[str, ThemePalette]:
    """Load user JSON themes from ``~/.config/noah-code/themes/*.json``.

    Malformed, unreadable, or invalid theme files are skipped without raising.
    """

    directory = custom_themes_dir() if themes_dir is None else themes_dir
    try:
        if not directory.is_dir():
            return {}
        entries = sorted(directory.glob("*.json"), key=lambda item: item.name.lower())
    except OSError:
        return {}

    loaded: dict[str, ThemePalette] = {}
    for entry in entries:
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        palette = _parse_custom_theme_file(entry)
        if palette is not None:
            loaded[palette.name] = palette
    return loaded


def available_themes(
    *,
    themes_dir: Path | None = None,
    include_custom: bool = True,
) -> dict[str, ThemePalette]:
    """Return all built-in themes merged with valid custom user themes."""

    merged: dict[str, ThemePalette] = dict(THEMES)
    if include_custom:
        merged.update(load_custom_themes(themes_dir=themes_dir))
    return merged


def resolve_theme_name(
    name: str,
    *,
    themes_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve a theme name (including ``"auto"``) to a concrete palette name."""

    return get_theme(name, themes_dir=themes_dir, env=env).name


def get_theme(
    name: str,
    *,
    themes_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> ThemePalette:
    """Look up a built-in, custom, or ``"auto"`` theme palette by name."""

    normalized = name.strip().lower()
    if normalized == AUTO_THEME_NAME:
        resolved = resolve_auto_theme_name(env)
        return THEMES[resolved]

    custom = load_custom_themes(themes_dir=themes_dir)
    if normalized in custom:
        return custom[normalized]
    if normalized in THEMES:
        return THEMES[normalized]

    all_names = (*THEME_NAMES, AUTO_THEME_NAME, *(k for k in custom if k not in THEMES))
    choices = ", ".join(all_names)
    raise ValueError(f"unknown theme {name!r}; choose one of: {choices}")
