"""Reusable Tkinter widgets for the StegaFusion UI (presentation only)."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from ui import theme as T
from ui.state import NOT_MEASURED, Phase, UiError


def separator(parent) -> tk.Frame:
    return tk.Frame(parent, bg=T.BORDER, height=1)


def autowrap(label: tk.Label, pad: int = 4) -> tk.Label:
    """Make a label wrap to its allocated width (pack it with fill='x')."""
    label.bind("<Configure>", lambda e: label.configure(wraplength=max(e.width - pad, 60)))
    return label


# ---------------------------------------------------------------------------
class Card(tk.Frame):
    """Bordered surface with an uppercase title and an optional right-hand slot."""

    def __init__(self, parent, title: str, pad: int = 14):
        super().__init__(parent, bg=T.SURFACE, highlightthickness=1,
                         highlightbackground=T.BORDER)
        head = tk.Frame(self, bg=T.SURFACE)
        head.pack(fill="x", padx=pad, pady=(pad - 2, 0))
        tk.Label(head, text=title.upper(), bg=T.SURFACE, fg=T.TEXT,
                 font=T.ui(9, "bold")).pack(side="left")
        self.header_right = tk.Frame(head, bg=T.SURFACE)
        self.header_right.pack(side="right")
        self.body = tk.Frame(self, bg=T.SURFACE)
        self.body.pack(fill="both", expand=True, padx=pad, pady=(8, pad))


class KeyValueList(tk.Frame):
    def __init__(self, parent, keys, bg=T.SURFACE, mono_values: bool = True):
        super().__init__(parent, bg=bg)
        self._values = {}
        self._bg = bg
        for row, key in enumerate(keys):
            tk.Label(self, text=key, bg=bg, fg=T.MUTED, font=T.ui(9),
                     anchor="w").grid(row=row, column=0, sticky="w", padx=(0, 14), pady=1)
            value = tk.Label(self, text="—", bg=bg, fg=T.TEXT, anchor="w", justify="left",
                             font=T.mono(9) if mono_values else T.ui(9))
            value.grid(row=row, column=1, sticky="w")
            self._values[key] = value
        self.columnconfigure(1, weight=1)

    def set(self, key: str, text, tone=None) -> None:
        self._values[key].configure(text=str(text), fg=T.TONES[tone])

    def reset(self) -> None:
        for value in self._values.values():
            value.configure(text="—", fg=T.TEXT)


class MetricTile(tk.Frame):
    def __init__(self, parent, label: str, note: str = ""):
        super().__init__(parent, bg=T.SURFACE_2, highlightthickness=1,
                         highlightbackground=T.BORDER)
        tk.Label(self, text=label.upper(), bg=T.SURFACE_2, fg=T.MUTED, anchor="w",
                 font=T.ui(8, "bold")).pack(fill="x", padx=10, pady=(7, 0))
        self._value = tk.Label(self, text=NOT_MEASURED, bg=T.SURFACE_2, fg=T.DIM,
                               anchor="w", font=T.ui(10))
        self._value.pack(fill="x", padx=10)
        tk.Label(self, text=note, bg=T.SURFACE_2, fg=T.DIM, anchor="w",
                 font=T.ui(8)).pack(fill="x", padx=10, pady=(0, 7))

    def set(self, text, tone=None) -> None:
        if text in (None, "—", NOT_MEASURED):
            self._value.configure(text=NOT_MEASURED, fg=T.DIM, font=T.ui(10))
        else:
            self._value.configure(text=str(text), fg=T.TONES[tone], font=T.ui(13, "bold"))


class ReadonlyField(tk.Entry):
    """Selectable, non-editable single-line text (paths, hashes)."""

    def __init__(self, parent, bg=T.SURFACE_2, font=None):
        super().__init__(parent, state="readonly", readonlybackground=bg, fg=T.TEXT,
                         relief="flat", borderwidth=0, highlightthickness=1,
                         highlightbackground=T.BORDER, highlightcolor=T.ACCENT,
                         font=font or T.mono(9), insertbackground=T.TEXT)

    def set(self, text: str) -> None:
        self.configure(state="normal")
        self.delete(0, "end")
        self.insert(0, text)
        self.configure(state="readonly")


class ImagePanel(tk.Frame):
    def __init__(self, parent, caption: str, size, bg=T.SURFACE):
        super().__init__(parent, bg=bg)
        box = tk.Frame(self, bg="#06080b", width=size[0], height=size[1],
                       highlightthickness=1, highlightbackground=T.BORDER)
        box.pack()
        box.pack_propagate(False)
        self._label = tk.Label(box, bg="#06080b", fg=T.DIM, font=T.ui(9))
        self._label.pack(expand=True)
        self.caption = tk.Label(self, text=caption, bg=bg, fg=T.MUTED, font=T.ui(8, "bold"))
        self.caption.pack(pady=(5, 0))
        self._photo = None

    def show(self, photo) -> None:
        self._photo = photo          # keep a reference or Tk drops the image
        self._label.configure(image=photo, text="")

    def clear(self, text: str = "") -> None:
        self._photo = None
        self._label.configure(image="", text=text)


# ---------------------------------------------------------------------------
class StateChip(tk.Frame):
    LOOK = {
        Phase.READY: ("○", T.MUTED),
        Phase.PREPARING: ("●", T.ACCENT),
        Phase.PROCESSING: ("●", T.ACCENT),
        Phase.VERIFYING: ("●", T.ACCENT),
        Phase.COMPLETE: ("✓", T.ACCENT),
        Phase.SUCCESS: ("✓", T.SUCCESS),
        Phase.FAILED: ("✕", T.ERROR),
    }
    ACTIVE = (Phase.PREPARING, Phase.PROCESSING, Phase.VERIFYING)

    def __init__(self, parent):
        super().__init__(parent, bg=T.BG)
        self._glyph = tk.Label(self, bg=T.BG, font=T.ui(11, "bold"))
        self._glyph.pack(side="left")
        self._word = tk.Label(self, bg=T.BG, fg=T.TEXT, font=T.mono(10, "bold"))
        self._word.pack(side="left", padx=(6, 10))
        self._detail = tk.Label(self, bg=T.BG, fg=T.MUTED, font=T.ui(9))
        self._detail.pack(side="left")
        self._color = T.MUTED
        self._pulse_on = False
        self._job = None
        self._active = False
        self.set(Phase.READY)

    def set(self, phase: Phase, detail: str = "") -> None:
        glyph, self._color = self.LOOK[phase]
        self._glyph.configure(text=glyph, fg=self._color)
        self._word.configure(text=phase.value)
        self._detail.configure(text=detail)
        self._active = phase in self.ACTIVE
        if self._active and self._job is None:
            self._pulse()

    def _pulse(self) -> None:
        if not self._active:
            self._job = None
            self._glyph.configure(fg=self._color)
            return
        self._pulse_on = not self._pulse_on
        self._glyph.configure(fg=T.ACCENT_SOFT if self._pulse_on else T.ACCENT)
        self._job = self.after(550, self._pulse)


class Tabs(tk.Frame):
    """Compact underline tabs (used for view navigation and Text/File toggle)."""

    def __init__(self, parent, items, command, numbered: bool = False,
                 small: bool = False, bg=T.BG):
        super().__init__(parent, bg=bg)
        self._command = command
        self._bg = bg
        self._enabled = True
        self._items = {}
        size = 9 if small else 11
        for n, (key, label) in enumerate(items, start=1):
            cell = tk.Frame(self, bg=bg, cursor="hand2")
            cell.pack(side="left", padx=(0, 14 if small else 26))
            row = tk.Frame(cell, bg=bg)
            row.pack()
            num = None
            if numbered:
                num = tk.Label(row, text=f"{n:02d}", bg=bg, fg=T.DIM, font=T.mono(9))
                num.pack(side="left", padx=(0, 6))
            text = tk.Label(row, text=label, bg=bg, fg=T.MUTED, font=T.ui(size, "bold"))
            text.pack(side="left")
            bar = tk.Frame(cell, bg=bg, height=2)
            bar.pack(fill="x", pady=(4, 0))
            for widget in (cell, row, text, num):
                if widget is not None:
                    widget.bind("<Button-1>", lambda e, k=key: self._click(k))
            self._items[key] = (text, num, bar)

    def _click(self, key: str) -> None:
        if self._enabled:
            self.select(key)

    def select(self, key: str, notify: bool = True) -> None:
        for k, (text, num, bar) in self._items.items():
            active = k == key
            text.configure(fg=T.TEXT if active else T.MUTED)
            bar.configure(bg=T.ACCENT if active else self._bg)
            if num is not None:
                num.configure(fg=T.ACCENT if active else T.DIM)
        if notify:
            self._command(key)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled


# ---------------------------------------------------------------------------
STAGE_LOOK = {
    "WAITING": ("○", T.MUTED, "WAITING"),
    "ACTIVE": ("●", T.ACCENT, "ACTIVE"),
    "COMPLETE": ("✓", T.SUCCESS, "COMPLETE"),
    "ERROR": ("✕", T.ERROR, "ERROR"),
    "SKIPPED": ("–", T.MUTED, "SKIPPED"),
}


class PipelineStrip(tk.Frame):
    """Row of pipeline stages. States reflect what is actually known, nothing more."""

    def __init__(self, parent, stages):
        super().__init__(parent, bg=T.SURFACE)
        self._cells = []
        self._pulse_on = False
        self._job = None
        for i, (title, subtitle) in enumerate(stages):
            col = i * 2
            self.columnconfigure(col, weight=1, uniform="stage")
            cell = tk.Frame(self, bg=T.SURFACE_2, highlightthickness=1,
                            highlightbackground=T.BORDER)
            cell.grid(row=0, column=col, sticky="nsew")
            head = tk.Frame(cell, bg=T.SURFACE_2)
            head.pack(fill="x", padx=10, pady=(8, 0))
            tk.Label(head, text=str(i + 1), bg=T.SURFACE_2, fg=T.ACCENT,
                     font=T.mono(9, "bold")).pack(side="left", padx=(0, 6))
            tk.Label(head, text=title, bg=T.SURFACE_2, fg=T.TEXT, anchor="w",
                     font=T.ui(10, "bold")).pack(side="left")
            sub = tk.Label(cell, text=subtitle, bg=T.SURFACE_2, fg=T.MUTED, anchor="w",
                           justify="left", font=T.ui(8))
            sub.pack(fill="x", padx=10)
            autowrap(sub)
            status = tk.Label(cell, bg=T.SURFACE_2, anchor="w", font=T.mono(9, "bold"))
            status.pack(fill="x", padx=10, pady=(6, 0))
            detail = tk.Label(cell, text="", bg=T.SURFACE_2, fg=T.MUTED, anchor="w",
                              justify="left", font=T.mono(8))
            detail.pack(fill="x", padx=10, pady=(0, 8))
            autowrap(detail)
            if i < len(stages) - 1:
                tk.Label(self, text="›", bg=T.SURFACE, fg=T.DIM,
                         font=T.ui(14)).grid(row=0, column=col + 1, padx=4)
            self._cells.append({"cell": cell, "status": status, "detail": detail,
                                "state": "WAITING"})
        self.set_all("WAITING")

    def set_stage(self, index: int, state: str, detail: str = "") -> None:
        glyph, color, word = STAGE_LOOK[state]
        c = self._cells[index]
        c["state"] = state
        c["status"].configure(text=f"{glyph} {word}", fg=color)
        c["detail"].configure(text=detail)
        border = T.ACCENT if state == "ACTIVE" else T.ERROR if state == "ERROR" else T.BORDER
        c["cell"].configure(highlightbackground=border)
        self._sync_pulse()

    def set_all(self, state: str, details=None) -> None:
        for i in range(len(self._cells)):
            self.set_stage(i, state, details[i] if details else "")

    def _sync_pulse(self) -> None:
        if any(c["state"] == "ACTIVE" for c in self._cells) and self._job is None:
            self._pulse()

    def _pulse(self) -> None:
        active = [c for c in self._cells if c["state"] == "ACTIVE"]
        if not active:
            self._job = None
            return
        self._pulse_on = not self._pulse_on
        color = T.ACCENT_SOFT if self._pulse_on else T.ACCENT
        for c in active:
            c["status"].configure(fg=color)
        self._job = self.after(550, self._pulse)


class CapacityMeter(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, height=8, bg=T.SURFACE, highlightthickness=0)
        self._fraction = 0.0
        self._color = T.ACCENT
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, required: int, available: int, tone: str = "accent") -> None:
        self._fraction = 1.0 if available <= 0 else min(max(required / available, 0.0), 1.0)
        self._color = T.TONES[tone]
        self._draw()

    def clear(self) -> None:
        self._fraction = 0.0
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        w = self.winfo_width()
        self.create_rectangle(0, 0, w, 8, fill=T.BORDER, outline="")
        if self._fraction > 0:
            self.create_rectangle(0, 0, int(w * self._fraction), 8, fill=self._color, outline="")


class CapacityPanel(Card):
    """Required vs available frames, remaining frames and FITS / EXCEEDS status."""

    def __init__(self, parent, channel_name: str):
        super().__init__(parent, "Capacity")
        self._channel = channel_name
        b = self.body
        self.status = tk.Label(b, text="", bg=T.SURFACE, fg=T.MUTED, anchor="w",
                               font=T.ui(11, "bold"))
        self.status.pack(fill="x")
        self.note = tk.Label(b, text="", bg=T.SURFACE, fg=T.MUTED, anchor="w",
                             justify="left", font=T.ui(9))
        self.note.pack(fill="x")
        autowrap(self.note)
        tiles = tk.Frame(b, bg=T.SURFACE)
        tiles.pack(fill="x", pady=(8, 6))
        tiles.columnconfigure((0, 1), weight=1, uniform="cap")
        self.required = MetricTile(tiles, "Required frames")
        self.required.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self.available = MetricTile(tiles, "Available frames")
        self.available.grid(row=0, column=1, sticky="ew", padx=(5, 0))
        self.meter = CapacityMeter(b)
        self.meter.pack(fill="x")
        self.remaining = tk.Label(b, text="", bg=T.SURFACE, fg=T.MUTED, anchor="w",
                                  font=T.ui(9))
        self.remaining.pack(fill="x", pady=(4, 8))
        separator(b).pack(fill="x", pady=(0, 8))
        self.secondary = KeyValueList(b, ["Payload", "Packets", "Packet size (max)"])
        self.secondary.pack(fill="x")
        separator(b).pack(fill="x", pady=8)
        self.config = tk.Label(b, text="—", bg=T.SURFACE, fg=T.MUTED, anchor="w",
                               justify="left", font=T.mono(9))
        self.config.pack(fill="x")
        self.show_idle("Enter a secret and select a cover video.")

    def _clear(self) -> None:
        self.required.set(None)
        self.available.set(None)
        self.meter.clear()
        self.remaining.configure(text="")
        self.secondary.reset()
        self.config.configure(text="—")

    def show_idle(self, message: str) -> None:
        self._clear()
        self.status.configure(text="—", fg=T.MUTED)
        self.note.configure(text=message)

    def show_loading(self) -> None:
        self._clear()
        self.status.configure(text="● ANALYZING…", fg=T.ACCENT)
        self.note.configure(text="Running the production capacity analysis.")

    def show_error(self, err: UiError) -> None:
        self._clear()
        self.status.configure(text="! UNAVAILABLE", fg=T.WARNING)
        self.note.configure(text=err.explanation)

    def show_report(self, report) -> None:
        self._clear()
        fits = bool(report.fits_video)
        tone = "ok" if fits else "bad"
        self.status.configure(text="✓ FITS CAPACITY" if fits else "✕ EXCEEDS CAPACITY",
                              fg=T.TONES[tone])
        self.note.configure(text="" if fits else "Payload exceeds available video capacity.")
        self.required.set(f"{report.required_frames:,}", tone)
        self.available.set(f"{report.available_frames:,}")
        self.meter.set(report.required_frames, report.available_frames, tone)
        if fits:
            self.remaining.configure(text=f"{report.remaining_frames:,} frames remaining",
                                     fg=T.MUTED)
        else:
            self.remaining.configure(text=f"{abs(report.remaining_frames):,} frames short",
                                     fg=T.ERROR)
        self.secondary.set("Payload", f"{report.payload_bits:,} bits")
        self.secondary.set("Packets", f"{report.packet_count:,}")
        self.secondary.set("Packet size (max)", f"{report.packet_bits:,} bits")
        self.config.configure(
            text=(f"Block {report.block_size} · Gap {report.gap}\n"
                  f"Channel {self._channel} · Delta {report.delta} · MP4V"))


class ErrorPanel(tk.Frame):
    """Title / explanation / facts / technical detail / suggested action."""

    def __init__(self, parent):
        super().__init__(parent, bg=T.ERROR_BG, highlightthickness=1,
                         highlightbackground=T.ERROR)
        inner = tk.Frame(self, bg=T.ERROR_BG)
        inner.pack(fill="x", padx=14, pady=10)
        self._title = tk.Label(inner, bg=T.ERROR_BG, fg=T.ERROR, anchor="w",
                               font=T.ui(11, "bold"))
        self._title.pack(fill="x")
        self._text = tk.Label(inner, bg=T.ERROR_BG, fg=T.TEXT, anchor="w", justify="left",
                              font=T.ui(10))
        self._text.pack(fill="x", pady=(2, 0))
        autowrap(self._text)
        self._facts = tk.Frame(inner, bg=T.ERROR_BG)
        self._facts.pack(fill="x", pady=(4, 0))
        self._action = tk.Label(inner, bg=T.ERROR_BG, fg=T.TEXT, anchor="w", justify="left",
                                font=T.ui(10))
        self._action.pack(fill="x", pady=(4, 0))
        autowrap(self._action)
        self._detail = tk.Label(inner, bg=T.ERROR_BG, fg=T.MUTED, anchor="w", justify="left",
                                font=T.mono(8))
        self._detail.pack(fill="x", pady=(4, 0))
        autowrap(self._detail)

    def show(self, err: UiError) -> None:
        self._title.configure(text=f"✕ {err.title}")
        self._text.configure(text=err.explanation)
        for child in self._facts.winfo_children():
            child.destroy()
        for row, (label, value) in enumerate(err.facts):
            tk.Label(self._facts, text=label, bg=T.ERROR_BG, fg=T.MUTED,
                     font=T.ui(9)).grid(row=row, column=0, sticky="w", padx=(0, 14))
            tk.Label(self._facts, text=value, bg=T.ERROR_BG, fg=T.TEXT,
                     font=T.mono(9)).grid(row=row, column=1, sticky="w")
        self._action.configure(text=f"→ {err.action}" if err.action else "")
        self._detail.configure(text=err.detail)
        self.grid()

    def hide(self) -> None:
        self.grid_remove()


class ScrollFrame(tk.Frame):
    """Vertically scrollable container; put content in `.inner`."""

    def __init__(self, parent, bg=T.BG):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=bg)
        window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>",
                        lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(window, width=e.width))
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")

    def _on_wheel(self, event) -> None:
        widget = event.widget
        if not isinstance(widget, tk.Misc) or isinstance(widget, tk.Text):
            return
        while widget is not None and widget is not self:
            widget = widget.master
        if widget is None or not self.winfo_viewable():
            return
        self.canvas.yview_scroll(int(-event.delta / 120), "units")
