"""StegaFusion UI theme: palette, fonts and ttk styling (presentation only)."""

from __future__ import annotations

from tkinter import ttk

# ---- Palette ---------------------------------------------------------------
BG = "#0a0d12"
SURFACE = "#10151c"
SURFACE_2 = "#151c26"
BORDER = "#1e2a38"
BORDER_STRONG = "#2c3e52"

TEXT = "#e6edf3"
MUTED = "#93a1b3"
DIM = "#64748b"

ACCENT = "#38bdf8"
ACCENT_SOFT = "#2a8fb8"
ACCENT_DIM = "#0e4a66"
ACCENT_BG = "#0f3a52"

SUCCESS = "#34d399"
WARNING = "#fbbf24"
ERROR = "#f87171"
ERROR_BG = "#241216"

TONES = {
    None: TEXT,
    "ok": SUCCESS,
    "bad": ERROR,
    "warn": WARNING,
    "accent": ACCENT,
    "muted": MUTED,
    "dim": DIM,
}

# ---- Fonts -----------------------------------------------------------------
UI_FONT = "Segoe UI"
MONO_FONT = "Consolas"


def ui(size: int = 10, weight: str = "normal"):
    return (UI_FONT, size, weight)


def mono(size: int = 9, weight: str = "normal"):
    return (MONO_FONT, size, weight)


# ---- ttk styling -----------------------------------------------------------
def apply_theme(root) -> None:
    """Configure the root window and the ttk styles used by the application."""
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure(".", background=BG, foreground=TEXT, font=ui(10),
                    bordercolor=BORDER, focuscolor=BG)

    field = dict(fieldbackground=SURFACE_2, foreground=TEXT, bordercolor=BORDER,
                 lightcolor=BORDER, darkcolor=BORDER, insertcolor=TEXT)
    style.configure("TEntry", padding=6, **field)
    style.map("TEntry",
              bordercolor=[("focus", ACCENT)],
              lightcolor=[("focus", ACCENT)],
              darkcolor=[("focus", ACCENT)])

    style.configure("TCombobox", background=SURFACE_2, arrowcolor=MUTED, padding=5, **field)
    style.map("TCombobox",
              fieldbackground=[("readonly", SURFACE_2), ("disabled", SURFACE)],
              foreground=[("disabled", DIM)],
              selectbackground=[("readonly", SURFACE_2)],
              selectforeground=[("readonly", TEXT)],
              bordercolor=[("focus", ACCENT)])
    root.option_add("*TCombobox*Listbox.background", SURFACE_2)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DIM)
    root.option_add("*TCombobox*Listbox.selectForeground", TEXT)
    root.option_add("*TCombobox*Listbox.font", ui(10))

    style.configure("Vertical.TScrollbar", background=SURFACE_2, troughcolor=BG,
                    bordercolor=BG, arrowcolor=MUTED, lightcolor=SURFACE_2,
                    darkcolor=SURFACE_2)

    style.configure("Accent.Horizontal.TProgressbar", troughcolor=BORDER,
                    background=ACCENT, bordercolor=BORDER, lightcolor=ACCENT,
                    darkcolor=ACCENT)

    style.configure("Primary.TButton", background=ACCENT_BG, foreground=TEXT,
                    bordercolor=ACCENT, lightcolor=ACCENT_BG, darkcolor=ACCENT_BG,
                    focuscolor=ACCENT_BG, padding=(18, 11), font=ui(11, "bold"))
    style.map("Primary.TButton",
              background=[("disabled", SURFACE), ("pressed", "#0c2f44"), ("active", "#145070")],
              foreground=[("disabled", DIM)],
              bordercolor=[("disabled", BORDER)],
              lightcolor=[("disabled", SURFACE)], darkcolor=[("disabled", SURFACE)])

    style.configure("Ghost.TButton", background=SURFACE_2, foreground=TEXT,
                    bordercolor=BORDER_STRONG, lightcolor=SURFACE_2, darkcolor=SURFACE_2,
                    focuscolor=SURFACE_2, padding=(10, 4), font=ui(9))
    style.map("Ghost.TButton",
              background=[("disabled", SURFACE), ("active", "#1b2533")],
              foreground=[("disabled", DIM)],
              bordercolor=[("disabled", BORDER), ("active", ACCENT_SOFT)])

    style.configure("Dark.TRadiobutton", background=SURFACE, foreground=TEXT,
                    focuscolor=SURFACE, indicatorcolor=SURFACE_2, font=ui(9))
    style.map("Dark.TRadiobutton",
              background=[("active", SURFACE)],
              foreground=[("disabled", DIM)],
              indicatorcolor=[("selected", ACCENT), ("disabled", BORDER)])
