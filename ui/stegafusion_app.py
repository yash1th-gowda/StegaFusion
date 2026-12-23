"""StegaFusion desktop UI (presentation layer).

The UI only calls the existing production APIs:

    analyze_capacity()       -> CapacityReport
    embed_spatial_video()    -> result dict
    extract_spatial_video()  -> result dict
    get_video_info()         -> (fps, width, height, frames)
    calculate_mse/psnr/ssim  -> via ui.preview (single representative frame)

It never passes block size / gap / delta: the production defaults are used and the
values shown are the ones reported by the CapacityReport.
"""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
import tkinter as tk
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

from config.config import AESConfig, PathConfig, VideoConfig
from modules.evaluation.capacity import analyze_capacity
from modules.pipeline.spatial_video_pipeline import (
    embed_spatial_video,
    extract_spatial_video,
    get_video_info,
)
from modules.steganography.spatial.paired_block import CHANNEL

from ui import theme as T
from ui.preview import (
    DIFF_AMPLIFICATION,
    bgr_to_photo,
    build_comparison,
    video_preview,
)
from ui.state import (
    NOT_MEASURED,
    EmbeddingState,
    ExtractionState,
    MetricsState,
    Phase,
    SessionState,
    UiError,
    VerificationState,
    capacity_exceeded_error,
    classify_error,
    fmt_bits,
    fmt_bytes,
    fmt_count,
    fmt_mse,
    fmt_psnr,
    fmt_seconds,
    fmt_ssim,
    hex_dump,
    verify_recovery,
)
from ui.widgets import (
    CapacityPanel,
    Card,
    ErrorPanel,
    ImagePanel,
    KeyValueList,
    MetricTile,
    PipelineStrip,
    ReadonlyField,
    ScrollFrame,
    StateChip,
    Tabs,
    autowrap,
)

logger = logging.getLogger("stegafusion.ui")

# ---- Paths (project-relative, from the existing configuration) --------------
PROJECT_ROOT = PathConfig.PROJECT_ROOT
KEY_DIR = PathConfig.KEY_DIR
COVER_DIR = PathConfig.COVER_VIDEO_DIR
OUTPUT_DIR = PathConfig.OUTPUT_DIR / "ui_demo"
TEMP_SECRET_DIR = PathConfig.TEMP_DIR / "ui_secret"

DEFAULT_COVER_NAME = "sample_long.mp4"
DEFAULT_KEY_NAME = "test_aes_key.bin"
KEY_SUFFIXES = (".bin", ".key")
VIDEO_PATTERN = " ".join(f"*{ext}" for ext in VideoConfig.SUPPORTED_FORMATS)

# ---- UI constants -----------------------------------------------------------
CAPACITY_DEBOUNCE_MS = 450
EVENT_POLL_MS = 50
COVER_THUMB = (340, 191)
VIZ_THUMB = (270, 152)
STEGO_THUMB = (240, 135)
HEX_PREVIEW_BYTES = 256
RECOVERED_TEXT_LIMIT = 20000
STALE_TEMP_SECONDS = 3600
CHANNEL_NAMES = {0: "Blue", 1: "Green", 2: "Red"}
SECRET_PLACEHOLDER = "Enter the secret message you want to protect..."

EMBED_STAGES = [
    ("AES-256-CBC", "Encrypt secret"),
    ("Payload + Packets", "Length header, frame chunks"),
    ("Frame Distribution", "One packet per frame"),
    ("Paired-Block LSB", "Spatial embedding"),
    ("Video Output", "MP4V stego video"),
]
EXTRACT_STAGES = [
    ("Stego Video", "Frame extraction"),
    ("Spatial Extraction", "Paired-block read"),
    ("Packet Reassembly", "Frame packets → payload"),
    ("AES-256-CBC", "Decrypt payload"),
    ("Integrity Check", "SHA-256 + byte compare"),
]


# ---- Jobs -------------------------------------------------------------------
@dataclass
class EmbedJob:
    cover: Path
    key: Path
    text_bytes: Optional[bytes]
    secret_path: Optional[Path]
    output: Path


@dataclass
class ExtractJob:
    cover: Path
    stego: Path
    key: Path
    output: Path
    mode: str                          # "session" | "file" | "none"
    session_bytes: Optional[bytes]
    original_path: Optional[Path]


@contextmanager
def _secret_file(text_bytes: Optional[bytes], file_path: Optional[Path]):
    """Yield a path the production pipeline can read.

    Typed text is written to temp/ui_secret/ and the plaintext file is always
    removed afterwards, even on failure.
    """
    if file_path is not None:
        yield file_path
        return
    TEMP_SECRET_DIR.mkdir(parents=True, exist_ok=True)
    temp = TEMP_SECRET_DIR / f"{uuid.uuid4().hex}.bin"
    try:
        temp.write_bytes(text_bytes or b"")
        yield temp
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not delete temporary secret file %s", temp)


def _display_path(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT.resolve()))
    except (ValueError, OSError):
        return str(path)


def _set_widget_enabled(widget, enabled: bool) -> None:
    if isinstance(widget, ttk.Combobox):
        widget.configure(state="readonly" if enabled else "disabled")
    elif isinstance(widget, ttk.Widget):
        widget.state(["!disabled"] if enabled else ["disabled"])
    elif isinstance(widget, Tabs):
        widget.set_enabled(enabled)
    else:
        widget.configure(state="normal" if enabled else "disabled")


def _open_with_default_app(path: Path) -> None:
    """Open a file with the operating system's default application."""
    if hasattr(os, "startfile"):                       # Windows
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _reveal_in_file_manager(path: Path) -> None:
    """Open the containing folder (selecting the file where supported)."""
    if hasattr(os, "startfile"):                       # Windows
        try:
            subprocess.Popen(["explorer", "/select,", str(path)])
        except OSError:
            os.startfile(str(path.parent))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])


# =============================================================================
class StegaFusionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("StegaFusion — Secure Video Steganography")
        root.geometry("1280x820")
        root.minsize(1100, 680)
        T.apply_theme(root)

        self.session = SessionState()
        self._events: "queue.Queue" = queue.Queue()
        self._busy = False
        self._phase = Phase.READY
        self._cap_token = 0
        self._cover_token = 0
        self._extract_info_token = 0
        self._cap_after = None
        self._lockables: list = []
        self._key_combos: list = []
        self._error_panels: dict = {}
        self._current_view: Optional[str] = None

        self.cover_path: Optional[Path] = None
        self.secret_file: Optional[Path] = None
        self.secret_mode = "text"
        self.key_var = tk.StringVar()
        self.verify_mode_var = tk.StringVar(value="none")
        self.extract_cover: Optional[Path] = None
        self.stego_path: Optional[Path] = None
        self.original_file: Optional[Path] = None

        self._sweep_stale_temp()
        self._build_header()
        self._build_footer()
        self.body = tk.Frame(root, bg=T.BG)
        self.body.pack(fill="both", expand=True)
        self.views = {
            "embed": self._build_embed_view(self.body),
            "extract": self._build_extract_view(self.body),
            "analyze": self._build_analyze_view(self.body),
        }
        self.nav.select("embed")
        self._init_defaults()
        self._refresh_analyze()

        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(EVENT_POLL_MS, self._drain_events)

    # ------------------------------------------------------------------ chrome
    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=T.BG)
        header.pack(fill="x", padx=24, pady=(14, 10))
        header.columnconfigure(1, weight=1)
        brand = tk.Frame(header, bg=T.BG)
        brand.grid(row=0, column=0, sticky="w")
        tk.Label(brand, text="STEGAFUSION", bg=T.BG, fg=T.TEXT,
                 font=T.ui(17, "bold")).pack(anchor="w")
        tk.Label(brand, text="SECURE VIDEO STEGANOGRAPHY", bg=T.BG, fg=T.MUTED,
                 font=T.ui(8, "bold")).pack(anchor="w")
        self.nav = Tabs(header, [("embed", "EMBED"), ("extract", "EXTRACT"),
                                 ("analyze", "ANALYZE")],
                        command=self._show_view, numbered=True)
        self.nav.grid(row=0, column=1)
        self.chip = StateChip(header)
        self.chip.grid(row=0, column=2, sticky="e")

        # Thin line that doubles as an indeterminate activity indicator while busy.
        line = tk.Frame(self.root, bg=T.BORDER, height=3)
        line.pack(fill="x")
        line.pack_propagate(False)
        self._progress_line = line
        self.progress = ttk.Progressbar(line, style="Accent.Horizontal.TProgressbar",
                                        mode="indeterminate")

    def _build_footer(self) -> None:
        footer = tk.Frame(self.root, bg=T.BG)
        footer.pack(side="bottom", fill="x", padx=24, pady=(0, 8))
        tk.Label(footer, bg=T.BG, fg=T.DIM, font=T.ui(8),
                 text=("AES-256-CBC  ·  multi-frame packetization  ·  spatial paired-block LSB  ·  "
                       "MP4V  ·  cover-referenced extraction  ·  SHA-256 verification")
                 ).pack(side="left")
        tk.Label(footer, bg=T.BG, fg=T.DIM, font=T.ui(8, "bold"),
                 text="SECURE DATA. HIDDEN IN VIDEO. VERIFIED ON RECOVERY.").pack(side="right")

    def _heading(self, parent, number: str, title: str, subtitle: str) -> tk.Frame:
        frame = tk.Frame(parent, bg=T.BG)
        tk.Label(frame, text=number, bg=T.BG, fg=T.ACCENT, font=T.mono(16)).pack(side="left", padx=(0, 12))
        tk.Label(frame, text=title, bg=T.BG, fg=T.TEXT, font=T.ui(20, "bold")).pack(side="left")
        tk.Label(frame, text=subtitle, bg=T.BG, fg=T.MUTED, font=T.ui(10)).pack(side="left", padx=(14, 0), pady=(8, 0))
        return frame

    def _show_view(self, key: str) -> None:
        if self._current_view:
            self.views[self._current_view].pack_forget()
        self.views[key].pack(fill="both", expand=True)
        self._current_view = key

    def _lock(self, widget):
        self._lockables.append(widget)
        return widget

    def _action_bar(self, view: tk.Frame, text: str, command) -> ttk.Button:
        bar = tk.Frame(view, bg=T.BG)
        bar.pack(side="bottom", fill="x", padx=24, pady=(6, 10))
        button = ttk.Button(bar, text=text, style="Primary.TButton", command=command)
        button.pack(fill="x")
        return self._lock(button)

    def _key_selector(self, parent, with_label: bool = True) -> tk.Frame:
        row = tk.Frame(parent, bg=T.SURFACE)
        if with_label:
            tk.Label(row, text="AES KEY", bg=T.SURFACE, fg=T.MUTED,
                     font=T.ui(8, "bold")).pack(side="left", padx=(0, 8))
        combo = ttk.Combobox(row, textvariable=self.key_var, state="readonly", width=22)
        combo.pack(side="left", fill="x", expand=True)
        combo.bind("<<ComboboxSelected>>", lambda e: self._schedule_capacity())
        self._key_combos.append(self._lock(combo))
        browse = ttk.Button(row, text="Browse", style="Ghost.TButton", command=self._browse_key)
        browse.pack(side="left", padx=(8, 0))
        self._lock(browse)
        return row

    def _path_row(self, parent, row: int, label: str, command) -> ReadonlyField:
        tk.Label(parent, text=label, bg=T.SURFACE, fg=T.MUTED,
                 font=T.ui(9)).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=3)
        field = ReadonlyField(parent)
        field.grid(row=row, column=1, sticky="ew", ipady=4)
        button = ttk.Button(parent, text="Browse", style="Ghost.TButton", command=command)
        button.grid(row=row, column=2, padx=(8, 0))
        self._lock(button)
        return field

    # -------------------------------------------------------------- embed view
    def _build_embed_view(self, parent) -> tk.Frame:
        view = tk.Frame(parent, bg=T.BG)
        self.embed_button = self._action_bar(view, "ENCRYPT  &  EMBED", self.run_embedding)
        scroll = ScrollFrame(view)
        scroll.pack(fill="both", expand=True)
        body = tk.Frame(scroll.inner, bg=T.BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 8))
        for col, weight in enumerate((4, 4, 3)):
            body.columnconfigure(col, weight=weight, uniform="top")
        self._heading(body, "01", "EMBED", "Encrypt a secret and hide it inside a cover video"
                      ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))

        # --- secret input
        secret = Card(body, "Secret input")
        secret.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        self.secret_tabs = Tabs(secret.header_right, [("text", "Text Message"), ("file", "File")],
                                command=self._on_secret_mode, small=True, bg=T.SURFACE)
        self.secret_tabs.pack()
        self._lock(self.secret_tabs)
        self.secret_tabs.select("text", notify=False)
        stack = tk.Frame(secret.body, bg=T.SURFACE)
        stack.pack(fill="both", expand=True)

        self.text_pane = tk.Frame(stack, bg=T.SURFACE)
        self.secret_text = tk.Text(
            self.text_pane, height=8, wrap="word", undo=True, bg=T.SURFACE_2, fg=T.TEXT,
            insertbackground=T.ACCENT, selectbackground=T.ACCENT_DIM, relief="flat",
            highlightthickness=1, highlightbackground=T.BORDER, highlightcolor=T.ACCENT,
            font=T.ui(11), padx=10, pady=8)
        self.secret_text.pack(fill="both", expand=True)
        self._lock(self.secret_text)
        self.placeholder = tk.Label(self.secret_text, text=SECRET_PLACEHOLDER, bg=T.SURFACE_2,
                                    fg=T.DIM, font=T.ui(11))
        self.placeholder.place(x=12, y=9)
        self.placeholder.bind("<Button-1>", lambda e: self.secret_text.focus_set())
        self.secret_text.bind("<<Modified>>", self._on_text_modified)

        self.file_pane = tk.Frame(stack, bg=T.SURFACE)
        file_row = tk.Frame(self.file_pane, bg=T.SURFACE)
        file_row.pack(fill="x", pady=(0, 6))
        self.secret_file_field = ReadonlyField(file_row)
        self.secret_file_field.pack(side="left", fill="x", expand=True, ipady=4)
        file_btn = ttk.Button(file_row, text="Browse", style="Ghost.TButton",
                              command=self._browse_secret_file)
        file_btn.pack(side="left", padx=(8, 0))
        self._lock(file_btn)
        tk.Label(self.file_pane, bg=T.SURFACE, fg=T.DIM, font=T.ui(9), anchor="w", justify="left",
                 text="Any file type. The file's exact bytes are encrypted and embedded."
                 ).pack(fill="x")
        self.text_pane.pack(fill="both", expand=True)

        self.secret_info = tk.Label(secret.body, bg=T.SURFACE, fg=T.MUTED, anchor="w",
                                    font=T.mono(9))
        self.secret_info.pack(fill="x", pady=(6, 0))
        self._key_selector(secret.body).pack(fill="x", pady=(10, 0))

        # --- cover video
        cover = Card(body, "Cover video")
        cover.grid(row=1, column=1, sticky="nsew", padx=5)
        change = ttk.Button(cover.header_right, text="Change Video", style="Ghost.TButton",
                            command=self._browse_cover)
        change.pack()
        self._lock(change)
        self.cover_image = ImagePanel(cover.body, "MIDDLE FRAME PREVIEW", COVER_THUMB)
        self.cover_image.pack()
        self.cover_name = tk.Label(cover.body, bg=T.SURFACE, fg=T.TEXT, anchor="w",
                                   font=T.ui(10, "bold"))
        self.cover_name.pack(fill="x", pady=(8, 0))
        self.cover_meta = tk.Label(cover.body, bg=T.SURFACE, fg=T.MUTED, anchor="w",
                                   font=T.mono(9))
        self.cover_meta.pack(fill="x")

        # --- capacity
        self.capacity_panel = CapacityPanel(body, CHANNEL_NAMES.get(CHANNEL, str(CHANNEL)))
        self.capacity_panel.grid(row=1, column=2, sticky="nsew", padx=(10, 0))

        # --- error + pipeline
        self.embed_error = ErrorPanel(body)
        self.embed_error.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        self.embed_error.grid_remove()
        self._error_panels["embed"] = self.embed_error

        pipe = Card(body, "Embedding pipeline")
        pipe.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        self.embed_caption = tk.Label(pipe.header_right, bg=T.SURFACE, fg=T.MUTED, font=T.ui(9),
                                      text="Idle")
        self.embed_caption.pack()
        self.embed_strip = PipelineStrip(pipe.body, EMBED_STAGES)
        self.embed_strip.pack(fill="x")

        # --- visualization + result
        bottom = tk.Frame(body, bg=T.BG)
        bottom.grid(row=4, column=0, columnspan=3, sticky="nsew", pady=(10, 0))
        bottom.columnconfigure(0, weight=3, uniform="bottom")
        bottom.columnconfigure(1, weight=2, uniform="bottom")

        viz = Card(bottom, "Embedding visualization")
        viz.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        panels = tk.Frame(viz.body, bg=T.SURFACE)
        panels.pack()
        self.viz_cover = ImagePanel(panels, "COVER · FRAME 0", VIZ_THUMB)
        self.viz_stego = ImagePanel(panels, "STEGO · FRAME 0", VIZ_THUMB)
        self.viz_diff = ImagePanel(panels, f"DIFFERENCE · AMPLIFIED ×{DIFF_AMPLIFICATION}", VIZ_THUMB)
        for i, panel in enumerate((self.viz_cover, self.viz_stego, self.viz_diff)):
            panel.grid(row=0, column=i, padx=4)
        self.viz_config = tk.Label(viz.body, bg=T.SURFACE, fg=T.MUTED, font=T.mono(9), anchor="w")
        self.viz_config.pack(fill="x", pady=(8, 0))
        for text in ("Representative frame 0 — not whole-video metrics.",
                     "The difference image is amplified and includes both the embedded signal "
                     "and MP4V compression differences."):
            autowrap(tk.Label(viz.body, text=text, bg=T.SURFACE, fg=T.DIM, font=T.ui(8),
                              anchor="w", justify="left")).pack(fill="x")
        self._clear_visualization()

        result = Card(bottom, "Embedding result")
        result.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        self.result_badge = tk.Label(result.header_right, bg=T.SURFACE, fg=T.MUTED,
                                     font=T.mono(9, "bold"), text="AWAITING EMBEDDING")
        self.result_badge.pack()
        self.result_kv = KeyValueList(result.body, ["Secret", "Payload packet", "Packets",
                                                    "Frames used", "Video frames", "Embedding time"])
        self.result_kv.pack(fill="x")
        tk.Label(result.body, text="OUTPUT", bg=T.SURFACE, fg=T.MUTED,
                 font=T.ui(8, "bold"), anchor="w").pack(fill="x", pady=(8, 2))
        self.output_field = ReadonlyField(result.body)
        self.output_field.pack(fill="x", ipady=3)
        tiles = tk.Frame(result.body, bg=T.SURFACE)
        tiles.pack(fill="x", pady=(10, 0))
        tiles.columnconfigure((0, 1, 2), weight=1, uniform="q")
        self.q_psnr = MetricTile(tiles, "PSNR", "frame 0 · BGR")
        self.q_mse = MetricTile(tiles, "MSE", "frame 0 · BGR")
        self.q_ssim = MetricTile(tiles, "SSIM", "frame 0 · grayscale")
        for i, tile in enumerate((self.q_psnr, self.q_mse, self.q_ssim)):
            tile.grid(row=0, column=i, sticky="ew", padx=3)
        self._build_embed_extras(bottom)
        return view

    def _build_embed_extras(self, bottom) -> None:
        """Encrypted payload and stego video output panels (second row)."""
        enc = Card(bottom, "AES-256-CBC encrypted payload")
        enc.grid(row=1, column=0, sticky="nsew", padx=(0, 10), pady=(10, 0))
        self.enc_save = ttk.Button(enc.header_right, text="Save…", style="Ghost.TButton",
                                   command=self._save_payload)
        self.enc_save.pack(side="right", padx=(6, 0))
        self.enc_copy = ttk.Button(enc.header_right, text="Copy hex", style="Ghost.TButton",
                                   command=self._copy_payload)
        self.enc_copy.pack(side="right")
        self.enc_kv = KeyValueList(enc.body, ["Plaintext", "Ciphertext", "IV", "Embedded payload"])
        self.enc_kv.pack(fill="x")
        self.enc_text = tk.Text(enc.body, height=9, wrap="none", bg=T.SURFACE_2, fg=T.TEXT,
                                relief="flat", highlightthickness=1,
                                highlightbackground=T.BORDER, font=T.mono(9), padx=10, pady=8,
                                state="disabled", selectbackground=T.ACCENT_DIM)
        self.enc_text.pack(fill="x", pady=(8, 0))
        tk.Label(enc.body, bg=T.SURFACE, fg=T.DIM, font=T.ui(8), anchor="w", justify="left",
                 text=("Exactly as returned by the production embed call: the IV followed by the "
                       "ciphertext. Copy/Save use the full payload. The AES key is never shown.")
                 ).pack(fill="x", pady=(4, 0))

        out = Card(bottom, "Stego video output")
        out.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=(10, 0))
        self.open_location_btn = ttk.Button(out.header_right, text="Open Location",
                                            style="Ghost.TButton", command=self._open_location)
        self.open_location_btn.pack(side="right", padx=(6, 0))
        self.open_video_btn = ttk.Button(out.header_right, text="Open Video",
                                         style="Ghost.TButton", command=self._open_video)
        self.open_video_btn.pack(side="right")
        row = tk.Frame(out.body, bg=T.SURFACE)
        row.pack(fill="x")
        self.stego_image = ImagePanel(row, "MIDDLE FRAME · STEGO", STEGO_THUMB)
        self.stego_image.pack(side="left")
        self.stego_kv = KeyValueList(row, ["Resolution", "Frames", "FPS", "File size"])
        self.stego_kv.pack(side="left", padx=(14, 0), anchor="n")
        tk.Label(out.body, text="OUTPUT PATH", bg=T.SURFACE, fg=T.MUTED, font=T.ui(8, "bold"),
                 anchor="w").pack(fill="x", pady=(10, 2))
        self.stego_path_field = ReadonlyField(out.body)
        self.stego_path_field.pack(fill="x", ipady=3)
        self._reset_embed_extras()

    # ------------------------------------------------------------ extract view
    def _build_extract_view(self, parent) -> tk.Frame:
        view = tk.Frame(parent, bg=T.BG)
        self.extract_button = self._action_bar(view, "EXTRACT  &  VERIFY", self.run_extraction)
        scroll = ScrollFrame(view)
        scroll.pack(fill="both", expand=True)
        body = tk.Frame(scroll.inner, bg=T.BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 8))
        body.columnconfigure((0, 1), weight=1, uniform="ex")
        self._heading(body, "02", "EXTRACT", "Recover and verify the hidden secret (cover-referenced)"
                      ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        inputs = Card(body, "Inputs")
        inputs.grid(row=1, column=0, columnspan=2, sticky="ew")
        grid = tk.Frame(inputs.body, bg=T.SURFACE)
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)
        self.ex_cover_field = self._path_row(grid, 0, "Original cover video", self._browse_extract_cover)
        self.ex_stego_field = self._path_row(grid, 1, "Stego video", self._browse_stego)
        tk.Label(grid, text="AES key", bg=T.SURFACE, fg=T.MUTED, font=T.ui(9)
                 ).grid(row=2, column=0, sticky="w", pady=3)
        self._key_selector(grid, with_label=False).grid(
            row=2, column=1, columnspan=2, sticky="ew", pady=3)

        tk.Label(grid, text="Verify against", bg=T.SURFACE, fg=T.MUTED, font=T.ui(9)
                 ).grid(row=3, column=0, sticky="w", pady=(8, 3))
        radios = tk.Frame(grid, bg=T.SURFACE)
        radios.grid(row=3, column=1, columnspan=2, sticky="w", pady=(8, 3))
        for text, value in (("This session's embedded secret", "session"),
                            ("Original file", "file"), ("Skip verification", "none")):
            radio = ttk.Radiobutton(radios, text=text, value=value, variable=self.verify_mode_var,
                                    style="Dark.TRadiobutton")
            radio.pack(side="left", padx=(0, 16))
            self._lock(radio)
        self.original_field = self._path_row(grid, 4, "Original secret file", self._browse_original)
        self.session_note = tk.Label(grid, bg=T.SURFACE, fg=T.MUTED, font=T.ui(9), anchor="w")
        self.session_note.grid(row=5, column=1, columnspan=2, sticky="w")
        self.memory_note = tk.Label(inputs.body, bg=T.SURFACE, fg=T.WARNING, font=T.ui(9),
                                    anchor="w", justify="left")
        self.memory_note.pack(fill="x", pady=(8, 0))
        autowrap(self.memory_note)

        self.extract_error = ErrorPanel(body)
        self.extract_error.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.extract_error.grid_remove()
        self._error_panels["extract"] = self.extract_error

        pipe = Card(body, "Extraction pipeline")
        pipe.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.extract_caption = tk.Label(pipe.header_right, bg=T.SURFACE, fg=T.MUTED,
                                        font=T.ui(9), text="Idle")
        self.extract_caption.pack()
        self.extract_strip = PipelineStrip(pipe.body, EXTRACT_STAGES)
        self.extract_strip.pack(fill="x")

        rec = Card(body, "Recovered secret")
        rec.grid(row=4, column=0, sticky="nsew", padx=(0, 10), pady=(10, 0))
        self.rec_badge = tk.Label(rec.header_right, bg=T.SURFACE, fg=T.MUTED,
                                  font=T.mono(9, "bold"), text="")
        self.rec_badge.pack()
        self.rec_text = tk.Text(rec.body, height=10, wrap="word", bg=T.SURFACE_2, fg=T.TEXT,
                                relief="flat", highlightthickness=1, highlightbackground=T.BORDER,
                                font=T.ui(11), padx=10, pady=8, state="disabled",
                                insertbackground=T.ACCENT, selectbackground=T.ACCENT_DIM)
        self.rec_text.pack(fill="both", expand=True)
        self.rec_file = KeyValueList(rec.body, ["Filename", "Size", "Path", "Verification"])
        self._set_recovered_placeholder()

        ver = Card(body, "Integrity verification")
        ver.grid(row=4, column=1, sticky="nsew", padx=(10, 0), pady=(10, 0))
        self.verdict = tk.Label(ver.body, text="AWAITING EXTRACTION", bg=T.SURFACE, fg=T.MUTED,
                                anchor="w", font=T.ui(15, "bold"))
        self.verdict.pack(fill="x")
        self.verdict_sub = tk.Label(ver.body, text="", bg=T.SURFACE, fg=T.MUTED, anchor="w",
                                    justify="left", font=T.ui(9))
        self.verdict_sub.pack(fill="x", pady=(0, 8))
        autowrap(self.verdict_sub)
        self.ver_kv = KeyValueList(ver.body, ["Byte-for-byte match", "SHA-256 match",
                                              "Original size", "Recovered size",
                                              "Extraction time", "Verification time"])
        self.ver_kv.pack(fill="x")
        for attr, label in (("orig_hash", "ORIGINAL SHA-256"), ("rec_hash", "RECOVERED SHA-256"),
                            ("rec_path", "RECOVERED FILE")):
            tk.Label(ver.body, text=label, bg=T.SURFACE, fg=T.MUTED, font=T.ui(8, "bold"),
                     anchor="w").pack(fill="x", pady=(8, 2))
            field = ReadonlyField(ver.body, font=T.mono(8))
            field.pack(fill="x", ipady=3)
            setattr(self, f"{attr}_field", field)
        return view

    # ------------------------------------------------------------ analyze view
    def _build_analyze_view(self, parent) -> tk.Frame:
        view = tk.Frame(parent, bg=T.BG)
        scroll = ScrollFrame(view)
        scroll.pack(fill="both", expand=True)
        body = tk.Frame(scroll.inner, bg=T.BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        body.columnconfigure((0, 1), weight=1, uniform="an")
        self._heading(body, "03", "ANALYZE", "Measured results for the current session"
                      ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        self.tiles = {}

        def group(row, col, title, specs, columns=3, padx=(0, 10)):
            card = Card(body, title)
            card.grid(row=row, column=col, sticky="nsew", padx=padx, pady=(0, 10))
            grid = tk.Frame(card.body, bg=T.SURFACE)
            grid.pack(fill="x")
            grid.columnconfigure(tuple(range(columns)), weight=1, uniform=title)
            for i, (key, label, note) in enumerate(specs):
                tile = MetricTile(grid, label, note)
                tile.grid(row=i // columns, column=i % columns, sticky="ew", padx=3, pady=3)
                self.tiles[key] = tile
            return card

        group(1, 0, "Payload", [
            ("secret", "Secret size", ""), ("payload", "Payload packet", ""),
            ("packets", "Packets", ""), ("frames_used", "Frames used", ""),
            ("frames_req", "Frames required", ""), ("frames_avail", "Frames available", "")])
        quality = group(1, 1, "Quality", [
            ("psnr", "PSNR", "frame 0 · BGR"), ("mse", "MSE", "frame 0 · BGR"),
            ("ssim", "SSIM", "frame 0 · grayscale")], padx=(10, 0))
        tk.Label(quality.body, text="Representative frame 0 — not whole-video metrics.",
                 bg=T.SURFACE, fg=T.DIM, font=T.ui(8), anchor="w").pack(fill="x", pady=(6, 0))
        group(2, 0, "Integrity", [
            ("byte", "Byte match", ""), ("sha", "SHA-256 match", ""), ("ber", "BER", "")])
        group(2, 1, "Performance", [
            ("t_embed", "Embedding time", ""), ("t_extract", "Extraction time", ""),
            ("t_verify", "Verification time", "")], padx=(10, 0))
        self.analyze_config = tk.Label(body, bg=T.BG, fg=T.DIM, font=T.mono(9), anchor="w", text="")
        self.analyze_config.grid(row=3, column=0, columnspan=2, sticky="w")
        return view

    # ----------------------------------------------------------------- startup
    def _init_defaults(self) -> None:
        self._refresh_key_choices()
        keys = self._list_keys()
        if DEFAULT_KEY_NAME in keys:
            self.key_var.set(DEFAULT_KEY_NAME)
        elif keys:
            self.key_var.set(keys[0])
        default_cover = COVER_DIR / DEFAULT_COVER_NAME
        if not default_cover.is_file() and COVER_DIR.is_dir():
            videos = sorted(p for p in COVER_DIR.iterdir()
                            if p.suffix.lower() in VideoConfig.SUPPORTED_FORMATS)
            default_cover = videos[0] if videos else None
        if default_cover and Path(default_cover).is_file():
            self._set_cover(default_cover)
            self._set_extract_cover(default_cover)
        else:
            self.cover_name.configure(text="No video selected")
        self._update_secret_info()
        self._update_session_note()

    def _sweep_stale_temp(self) -> None:
        """Remove leftover plaintext temp files from an interrupted run."""
        if not TEMP_SECRET_DIR.is_dir():
            return
        cutoff = time.time() - STALE_TEMP_SECONDS
        for item in TEMP_SECRET_DIR.glob("*.bin"):
            try:
                if item.stat().st_mtime < cutoff:
                    item.unlink()
            except OSError:
                pass

    # --------------------------------------------------------- threading plumbing
    def _post(self, fn, *args) -> None:
        """Thread-safe: queue a callable to run on the Tk main thread."""
        self._events.put(partial(fn, *args))

    def _drain_events(self) -> None:
        while True:
            try:
                fn = self._events.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception:
                logger.exception("UI event handler failed")
        self.root.after(EVENT_POLL_MS, self._drain_events)

    def _background(self, work, done, *args) -> None:
        """Run work(*args) off the UI thread, then call done(result, error) on it."""
        def runner():
            result, err = None, None
            try:
                result = work(*args)
            except Exception as exc:                    # captured now, not in a late lambda
                logger.warning("Background task failed", exc_info=True)
                err = classify_error(exc)
            self._post(done, result, err)
        threading.Thread(target=runner, daemon=True).start()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        for widget in self._lockables:
            _set_widget_enabled(widget, not busy)
        if busy:
            self.progress.place(relx=0, rely=0, relwidth=1, relheight=1)
            self.progress.start(14)
        else:
            self.progress.stop()
            self.progress.place_forget()

    def _set_phase(self, phase: Phase, detail: str = "") -> None:
        self._phase = phase
        self.chip.set(phase, detail)

    def _on_close(self) -> None:
        if self._busy and not messagebox.askokcancel(
                "Operation in progress",
                "A video operation is still running. Close anyway?"):
            return
        self.root.destroy()

    # ------------------------------------------------------------ file selection
    @staticmethod
    def _list_keys() -> list:
        if not KEY_DIR.is_dir():
            return []
        return sorted(p.name for p in KEY_DIR.iterdir()
                      if p.is_file() and p.suffix.lower() in KEY_SUFFIXES)

    def _refresh_key_choices(self) -> None:
        keys = self._list_keys()
        for combo in self._key_combos:
            combo.configure(values=keys)

    def _show_view_error(self, err: UiError) -> None:
        self._error_panels[self._current_view or "embed"].show(err)

    def _browse_key(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Select AES key (must be in input/keys/)",
            initialdir=str(KEY_DIR) if KEY_DIR.is_dir() else None,
            filetypes=[("Key files", "*.bin *.key"), ("All files", "*.*")])
        if not chosen:
            return
        path = Path(chosen)
        inside = (os.path.normcase(str(path.resolve().parent))
                  == os.path.normcase(str(KEY_DIR.resolve())))
        if not inside:
            self._show_view_error(UiError(
                "AES KEY MUST BE IN input/keys/",
                "The encryption layer loads keys by file name from the project's key folder, "
                "so a key stored elsewhere cannot be used safely.",
                detail=f"Selected: {path}",
                action=f"Copy the key into {_display_path(KEY_DIR)} and select it there.",
                kind="input"))
            return
        self._refresh_key_choices()
        self.key_var.set(path.name)
        self._schedule_capacity()

    def _pick(self, title, patterns, initialdir=None) -> Optional[Path]:
        chosen = filedialog.askopenfilename(
            title=title, filetypes=patterns,
            initialdir=str(initialdir) if initialdir and Path(initialdir).is_dir() else None)
        return Path(chosen) if chosen else None

    def _browse_cover(self) -> None:
        path = self._pick("Select cover video", [("Video files", VIDEO_PATTERN), ("All files", "*.*")], COVER_DIR)
        if path:
            self._set_cover(path)

    def _browse_secret_file(self) -> None:
        path = self._pick("Select secret file", [("All files", "*.*")], PathConfig.SECRET_DATA_DIR)
        if path:
            self.secret_file = path
            self.secret_file_field.set(_display_path(path))
            self._update_secret_info()
            self._schedule_capacity()

    def _browse_extract_cover(self) -> None:
        path = self._pick("Select ORIGINAL cover video", [("Video files", VIDEO_PATTERN), ("All files", "*.*")], COVER_DIR)
        if path:
            self._set_extract_cover(path)

    def _browse_stego(self) -> None:
        path = self._pick("Select stego video", [("Video files", VIDEO_PATTERN), ("All files", "*.*")], OUTPUT_DIR)
        if path:
            self.stego_path = path
            self.ex_stego_field.set(_display_path(path))

    def _browse_original(self) -> None:
        path = self._pick("Select original secret file", [("All files", "*.*")], PathConfig.SECRET_DATA_DIR)
        if path:
            self.original_file = path
            self.original_field.set(_display_path(path))
            self.verify_mode_var.set("file")

    # ------------------------------------------------------------- cover loading
    def _set_cover(self, path) -> None:
        self.cover_path = Path(path)
        self.cover_name.configure(text=self.cover_path.name)
        self.cover_meta.configure(text="Reading video…")
        self.cover_image.clear("Loading preview…")
        self._cover_token += 1
        self._background(self._cover_work,
                         partial(self._on_cover_loaded, self._cover_token), self.cover_path)
        self._schedule_capacity()

    @staticmethod
    def _cover_work(path: Path):
        return video_preview(path, COVER_THUMB)

    def _on_cover_loaded(self, token, out, err) -> None:
        if token != self._cover_token:
            return
        if err:
            self.cover_meta.configure(text="Unable to open this video")
            self.cover_image.clear("No preview")
            return
        (fps, width, height, frames), thumb = out
        duration = f"  ·  {frames / fps:.1f} s" if fps > 0 else ""
        self.cover_meta.configure(text=f"{width} × {height}  ·  {frames:,} frames  ·  {fps:.1f} FPS{duration}")
        self.cover_image.show(bgr_to_photo(thumb))

    def _set_extract_cover(self, path) -> None:
        self.extract_cover = Path(path)
        self.ex_cover_field.set(_display_path(path))
        self.memory_note.configure(text="")
        self._extract_info_token += 1
        self._background(get_video_info, partial(self._on_extract_cover_info, self._extract_info_token),
                         self.extract_cover)

    def _on_extract_cover_info(self, token, info, err) -> None:
        if token != self._extract_info_token or err or not info:
            return
        _fps, width, height, frames = info
        gigabytes = frames * width * height * 3 * 2 / 1024 ** 3
        self.memory_note.configure(text=(
            "Extraction decodes every frame of both videos into memory — roughly "
            f"{gigabytes:.1f} GB for this cover and its stego video "
            "(estimate: frames × width × height × 3 bytes × 2)."))

    # ----------------------------------------------------------- secret handling
    def _on_secret_mode(self, mode: str) -> None:
        self.secret_mode = mode
        self.text_pane.pack_forget()
        self.file_pane.pack_forget()
        (self.text_pane if mode == "text" else self.file_pane).pack(fill="both", expand=True)
        self._update_secret_info()
        self._schedule_capacity()

    def _text_bytes(self) -> bytes:
        return self.secret_text.get("1.0", "end-1c").encode("utf-8")

    def _on_text_modified(self, _event=None) -> None:
        if not self.secret_text.edit_modified():
            return
        self.secret_text.edit_modified(False)
        if self.secret_text.get("1.0", "end-1c"):
            self.placeholder.place_forget()
        else:
            self.placeholder.place(x=12, y=9)
        self._update_secret_info()
        self._schedule_capacity()

    def _update_secret_info(self) -> None:
        if self.secret_mode == "text":
            text = self.secret_text.get("1.0", "end-1c")
            self.secret_info.configure(
                text=f"{len(text):,} characters  ·  {len(text.encode('utf-8')):,} bytes  ·  UTF-8")
        elif self.secret_file and self.secret_file.is_file():
            self.secret_info.configure(text=f"{self.secret_file.name}  ·  {self.secret_file.stat().st_size:,} bytes")
        else:
            self.secret_info.configure(text="No file selected")

    # ------------------------------------------------------------ live capacity
    def _resolve_key(self) -> Optional[Path]:
        name = self.key_var.get().strip()
        path = KEY_DIR / name if name else None
        return path if path and path.is_file() else None

    def _input_problem(self) -> Optional[str]:
        """Short reason why inputs are incomplete (None when ready)."""
        if self.secret_mode == "text" and not self.secret_text.get("1.0", "end-1c"):
            return "Enter a secret message to analyze capacity."
        if self.secret_mode == "file" and not (self.secret_file and self.secret_file.is_file()):
            return "Select a secret file to analyze capacity."
        if not (self.cover_path and self.cover_path.is_file()):
            return "Select a cover video."
        if self._resolve_key() is None:
            return f"Select an AES key from {_display_path(KEY_DIR)}."
        return None

    def _schedule_capacity(self, *_args) -> None:
        if self._cap_after is not None:
            self.root.after_cancel(self._cap_after)
        self._cap_after = self.root.after(CAPACITY_DEBOUNCE_MS, self._start_capacity)

    def _start_capacity(self) -> None:
        self._cap_after = None
        if self._busy:
            return
        self._cap_token += 1
        problem = self._input_problem()
        if problem:
            self.capacity_panel.show_idle(problem)
            return
        self.capacity_panel.show_loading()
        text_bytes = self._text_bytes() if self.secret_mode == "text" else None
        secret_path = self.secret_file if self.secret_mode == "file" else None
        self._background(self._capacity_work, partial(self._on_capacity_result, self._cap_token),
                         self.cover_path, self._resolve_key(), text_bytes, secret_path)

    @staticmethod
    def _capacity_work(cover, key, text_bytes, secret_path):
        with _secret_file(text_bytes, secret_path) as path:
            return analyze_capacity(video=cover, secret_file=path, key_file=key)

    def _on_capacity_result(self, token, report, err) -> None:
        if token != self._cap_token:
            return
        if err:
            self.capacity_panel.show_error(err)
        else:
            self.capacity_panel.show_report(report)

    # ------------------------------------------------------------------- embed
    def _build_embed_job(self):
        if self.secret_mode == "text":
            if not self.secret_text.get("1.0", "end-1c"):
                return UiError("NO SECRET ENTERED", "The secret message is empty.",
                               action="Type a message or switch to File mode.", kind="input")
        elif not (self.secret_file and self.secret_file.is_file()):
            return UiError("NO SECRET FILE", "No secret file is selected.",
                           action="Choose a file or switch to Text mode.", kind="input")
        if not (self.cover_path and self.cover_path.is_file()):
            return UiError("NO COVER VIDEO", "No cover video is selected.",
                           action="Choose a cover video.", kind="input")
        key = self._resolve_key()
        if key is None:
            return UiError("AES KEY NOT FOUND", f"No usable key is selected in {_display_path(KEY_DIR)}.",
                           action="Place a 32-byte AES key in that folder and select it.", kind="input")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return EmbedJob(
            cover=self.cover_path, key=key,
            text_bytes=self._text_bytes() if self.secret_mode == "text" else None,
            secret_path=self.secret_file if self.secret_mode == "file" else None,
            output=OUTPUT_DIR / f"stego_{stamp}.mp4")

    def run_embedding(self) -> None:
        if self._busy:
            return
        self.embed_error.hide()
        job = self._build_embed_job()
        if isinstance(job, UiError):
            self.embed_error.show(job)
            return
        self._cap_token += 1                           # invalidate any live analysis
        self._clear_embed_results()
        self.session.embedding = EmbeddingState(status=Phase.PREPARING)
        self.embed_strip.set_all("WAITING")
        self.embed_caption.configure(text="Preparing — analyzing capacity", fg=T.ACCENT)
        self._set_busy(True)
        self._set_phase(Phase.PREPARING, "Analyzing capacity")
        threading.Thread(target=self._embed_worker, args=(job,), daemon=True).start()

    def _embed_worker(self, job: EmbedJob) -> None:
        try:
            with _secret_file(job.text_bytes, job.secret_path) as secret_path:
                report = analyze_capacity(video=job.cover, secret_file=secret_path, key_file=job.key)
                self._post(self.capacity_panel.show_report, report)
                if not report.fits_video:
                    self._post(self._on_embed_error,
                               capacity_exceeded_error(report.required_frames, report.available_frames))
                    return
                self._post(self._on_embed_processing)
                original = job.text_bytes if job.secret_path is None else secret_path.read_bytes()
                started = time.perf_counter()
                result = embed_spatial_video(cover_video=job.cover, secret_file=secret_path,
                                             key_file=job.key, output_video=job.output)
                embed_s = time.perf_counter() - started
            self._post(self._set_phase, Phase.VERIFYING, "Measuring representative frame 0")
            comparison, compare_error = None, None
            try:
                comparison = build_comparison(job.cover, Path(result["output_video"]), VIZ_THUMB)
            except Exception as exc:
                logger.exception("Frame comparison failed")
                compare_error = str(exc)
            stego_preview = None
            try:
                stego_preview = video_preview(Path(result["output_video"]), STEGO_THUMB)
            except Exception:
                logger.exception("Stego video preview failed")
            self._post(self._on_embed_done, report, result, original, embed_s, comparison,
                       compare_error, stego_preview)
        except Exception as exc:
            logger.exception("Embedding failed")
            self._post(self._on_embed_error, classify_error(exc))

    def _on_embed_processing(self) -> None:
        self._set_phase(Phase.PROCESSING, "Encrypting and embedding")
        self.embed_strip.set_all("ACTIVE")
        self.embed_caption.configure(
            text="Production call in progress — per-stage progress is not exposed", fg=T.ACCENT)

    def _on_embed_error(self, err: UiError) -> None:
        failed_in = self._phase
        self.session.embedding = EmbeddingState(status=Phase.FAILED, error=err)
        if err.kind == "capacity" or failed_in == Phase.PREPARING:
            self.embed_strip.set_all("WAITING")
            self.embed_caption.configure(text="Not started — embedding was not attempted", fg=T.ERROR)
        else:
            self.embed_strip.set_all("ERROR")
            self.embed_caption.configure(
                text="Failed during the production call — failing stage not reported", fg=T.ERROR)
        self.result_badge.configure(text="✕ EMBEDDING FAILED", fg=T.ERROR)
        self.embed_error.show(err)
        self._set_phase(Phase.FAILED, err.title.title())
        self._set_busy(False)
        self._refresh_analyze()

    def _on_embed_done(self, report, result, original, embed_s, comparison, compare_error,
                       stego_preview=None) -> None:
        output = Path(result["output_video"])
        sizes = result.get("packet_sizes") or []
        self.session.embedding = EmbeddingState(
            status=Phase.COMPLETE, capacity=report, secret_size=len(original),
            payload_bits=result["payload_bits"], packet_count=result["packet_count"],
            packet_sizes=list(sizes), embedded_bits=result["embedded_bits"],
            embedded_frames=result["embedded_frames"], video_frames=result["frames"],
            output_path=output, encrypted_payload=result.get("encrypted_payload"))
        self.session.metrics = MetricsState(embed_s=embed_s)
        if comparison is not None:
            self.session.metrics.psnr = comparison.psnr
            self.session.metrics.mse = comparison.mse
            self.session.metrics.ssim = comparison.ssim
        self.session.extraction = ExtractionState()
        self.session.verification = VerificationState()
        self.session.original_bytes = original
        self.session.stego_path = output

        e = self.session.embedding
        self.embed_strip.set_stage(0, "COMPLETE", f"{e.secret_size:,} B secret")
        self.embed_strip.set_stage(1, "COMPLETE",
                                   f"{e.payload_bits:,} bits · {e.packet_count} packets"
                                   + (f"\nmax {max(sizes):,} bits/packet" if sizes else ""))
        self.embed_strip.set_stage(2, "COMPLETE", f"{e.embedded_frames:,} of {e.video_frames:,} frames")
        self.embed_strip.set_stage(3, "COMPLETE", f"{e.embedded_bits:,} bits embedded")
        self.embed_strip.set_stage(4, "COMPLETE", output.name)
        self.embed_caption.configure(text="Embedding complete", fg=T.SUCCESS)

        self.result_badge.configure(text="✓ EMBEDDING COMPLETE", fg=T.SUCCESS)
        self.result_kv.set("Secret", fmt_bytes(e.secret_size))
        self.result_kv.set("Payload packet", fmt_bits(e.payload_bits))
        self.result_kv.set("Packets", fmt_count(e.packet_count))
        self.result_kv.set("Frames used", fmt_count(e.embedded_frames))
        self.result_kv.set("Video frames", fmt_count(e.video_frames))
        self.result_kv.set("Embedding time", fmt_seconds(embed_s))
        self.output_field.set(_display_path(output))
        m = self.session.metrics
        self.q_psnr.set(fmt_psnr(m.psnr))
        self.q_mse.set(fmt_mse(m.mse))
        self.q_ssim.set(fmt_ssim(m.ssim))

        self.viz_config.configure(
            text=(f"Block {report.block_size} · Gap {report.gap} · "
                  f"Channel {CHANNEL_NAMES.get(CHANNEL, CHANNEL)} · Delta {report.delta}"))
        if comparison is not None:
            self.viz_cover.show(bgr_to_photo(comparison.cover_thumb))
            self.viz_stego.show(bgr_to_photo(comparison.stego_thumb))
            self.viz_diff.show(bgr_to_photo(comparison.diff_thumb))
        else:
            for panel in (self.viz_cover, self.viz_stego, self.viz_diff):
                panel.clear("Preview unavailable")
            self.embed_error.show(UiError(
                "FRAME COMPARISON UNAVAILABLE",
                "The stego video was written, but the representative-frame comparison failed.",
                detail=compare_error or "", action="The embedding itself is unaffected.", kind="runtime"))

        self._render_encrypted_payload(e.secret_size, e.encrypted_payload)
        self._render_stego_output(output, stego_preview, result)

        # Pre-fill the Extract view with this session's artefacts.
        self.stego_path = output
        self.ex_stego_field.set(_display_path(output))
        self._set_extract_cover(report.video)
        self.verify_mode_var.set("session")
        self._reset_extract_results()
        self._update_session_note()

        self._set_phase(Phase.COMPLETE, "Embedded — run Extract to recover and verify")
        self._set_busy(False)
        self._refresh_analyze()

    def _clear_embed_results(self) -> None:
        self.result_badge.configure(text="AWAITING EMBEDDING", fg=T.MUTED)
        self.result_kv.reset()
        self.output_field.set("")
        for tile in (self.q_psnr, self.q_mse, self.q_ssim):
            tile.set(NOT_MEASURED)
        self._clear_visualization()
        self._reset_embed_extras()

    def _clear_visualization(self) -> None:
        for panel in (self.viz_cover, self.viz_stego, self.viz_diff):
            panel.clear("Run embedding")
        self.viz_config.configure(text="")

    # ------------------------------------------- encrypted payload / stego output
    def _reset_embed_extras(self) -> None:
        self.enc_kv.reset()
        self._set_text_widget("The encrypted payload appears here after embedding.", T.DIM,
                              widget=self.enc_text)
        for button in (self.enc_copy, self.enc_save, self.open_video_btn, self.open_location_btn):
            button.state(["disabled"])
        self.stego_image.clear("Run embedding")
        self.stego_kv.reset()
        self.stego_path_field.set("")

    def _render_encrypted_payload(self, plaintext_size, data) -> None:
        self.enc_kv.reset()
        self.enc_kv.set("Plaintext", fmt_bytes(plaintext_size))
        if not isinstance(data, (bytes, bytearray)) or not data:
            self.enc_kv.set("Ciphertext", NOT_MEASURED, "warn")
            self._set_text_widget("Not available: the production embed result did not include "
                                  "the encrypted payload.", T.WARNING, widget=self.enc_text)
            return
        iv_size = AESConfig.IV_SIZE
        iv, ciphertext = bytes(data[:iv_size]), bytes(data[iv_size:])
        self.enc_kv.set("Ciphertext", fmt_bytes(len(ciphertext)))
        self.enc_kv.set("IV", f"{len(iv)} bytes (prepended)")
        self.enc_kv.set("Embedded payload", f"{len(data):,} bytes = IV + ciphertext")
        self._set_text_widget(
            f"IV\n{iv.hex(' ')}\n\nCIPHERTEXT\n{hex_dump(ciphertext, HEX_PREVIEW_BYTES)}",
            widget=self.enc_text)
        self.enc_copy.state(["!disabled"])
        self.enc_save.state(["!disabled"])

    def _copy_payload(self) -> None:
        data = self.session.embedding.encrypted_payload
        if not data:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(bytes(data).hex())
        self.enc_copy.configure(text="Copied ✓")
        self.root.after(1500, lambda: self.enc_copy.configure(text="Copy hex"))

    def _save_payload(self) -> None:
        data = self.session.embedding.encrypted_payload
        if not data:
            return
        chosen = filedialog.asksaveasfilename(
            title="Save encrypted payload (IV + ciphertext)", defaultextension=".bin",
            initialfile=f"encrypted_payload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.bin",
            initialdir=str(OUTPUT_DIR) if OUTPUT_DIR.is_dir() else None,
            filetypes=[("Binary file", "*.bin"), ("All files", "*.*")])
        if not chosen:
            return
        try:
            Path(chosen).write_bytes(bytes(data))
        except OSError as exc:
            logger.exception("Saving encrypted payload failed")
            self.embed_error.show(UiError(
                "COULD NOT SAVE PAYLOAD", "The encrypted payload file could not be written.",
                detail=f"{type(exc).__name__}: {exc}", action="Choose a different location."))

    def _render_stego_output(self, output: Path, preview, result) -> None:
        self.stego_path_field.set(str(output.resolve()))
        if preview is not None:
            (fps, width, height, frames), thumb = preview
            self.stego_image.show(bgr_to_photo(thumb))
        else:                                             # production-reported values
            fps, width, height, frames = (result["fps"], result["width"],
                                          result["height"], result["frames"])
            self.stego_image.clear("Preview unavailable")
        try:
            size = fmt_bytes(output.stat().st_size)
        except OSError:
            size = NOT_MEASURED
        self.stego_kv.set("Resolution", f"{width} × {height}")
        self.stego_kv.set("Frames", f"{frames:,}")
        self.stego_kv.set("FPS", f"{fps:.2f}")
        self.stego_kv.set("File size", size)
        self.open_video_btn.state(["!disabled"])
        self.open_location_btn.state(["!disabled"])

    def _open_output(self, action, failure_title: str) -> None:
        path = self.session.embedding.output_path
        if not (path and Path(path).is_file()):
            self.embed_error.show(UiError(
                "STEGO VIDEO NOT FOUND", "The generated stego video no longer exists at its path.",
                detail=str(path), action="Run the embedding again.", kind="input"))
            return
        try:
            action(Path(path))
        except Exception as exc:
            logger.exception(failure_title)
            self.embed_error.show(UiError(
                failure_title, "The operating system could not complete the request.",
                detail=f"{type(exc).__name__}: {exc}",
                action="Open the file manually using the path shown."))

    def _open_video(self) -> None:
        self._open_output(_open_with_default_app, "COULD NOT OPEN VIDEO")

    def _open_location(self) -> None:
        self._open_output(_reveal_in_file_manager, "COULD NOT OPEN LOCATION")

    # ----------------------------------------------------------------- extract
    def _update_session_note(self) -> None:
        original = self.session.original_bytes
        self.session_note.configure(
            text=(f"This session's embedded secret: {len(original):,} bytes available"
                  if original is not None else "No embedded secret in this session yet."))

    def _build_extract_job(self):
        if not (self.extract_cover and self.extract_cover.is_file()):
            return UiError("NO ORIGINAL COVER", "Extraction is cover-referenced: the original cover video is required.",
                           action="Select the original cover video used for embedding.", kind="input")
        if not (self.stego_path and self.stego_path.is_file()):
            return UiError("NO STEGO VIDEO", "No stego video is selected.",
                           action="Select a stego video or run Embed first.", kind="input")
        key = self._resolve_key()
        if key is None:
            return UiError("AES KEY NOT FOUND", f"No usable key is selected in {_display_path(KEY_DIR)}.",
                           action="Select the key used for embedding.", kind="input")
        mode = self.verify_mode_var.get()
        if mode == "file" and not (self.original_file and self.original_file.is_file()):
            return UiError("NO ORIGINAL FILE", "Verification against a file was chosen but no file is selected.",
                           action="Select the original secret file or choose another verification option.",
                           kind="input")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return ExtractJob(cover=self.extract_cover, stego=self.stego_path, key=key,
                          output=OUTPUT_DIR / "recovered" / f"recovered_{stamp}.bin",
                          mode=mode, session_bytes=self.session.original_bytes,
                          original_path=self.original_file if mode == "file" else None)

    def run_extraction(self) -> None:
        if self._busy:
            return
        self.extract_error.hide()
        job = self._build_extract_job()
        if isinstance(job, UiError):
            self.extract_error.show(job)
            return
        self._cap_token += 1
        self._reset_extract_results()
        self.session.extraction = ExtractionState(status=Phase.PROCESSING)
        self.session.verification = VerificationState()
        self.session.metrics.extract_s = None
        self.session.metrics.verify_s = None
        self._set_busy(True)
        self._set_phase(Phase.PREPARING, "Starting extraction")
        self._on_extract_processing()
        threading.Thread(target=self._extract_worker, args=(job,), daemon=True).start()

    def _extract_worker(self, job: ExtractJob) -> None:
        try:
            started = time.perf_counter()
            result = extract_spatial_video(cover_video=job.cover, stego_video=job.stego,
                                           key_file=job.key, output_file=job.output)
            extract_s = time.perf_counter() - started
            self._post(self._on_extract_verifying)
            started = time.perf_counter()
            output_path = Path(result["output_file"])
            recovered = output_path.read_bytes()          # display only, not verification
            if job.mode == "file":
                verification = verify_recovery(job.original_path, output_path)
            elif job.mode == "session" and job.session_bytes is not None:
                # Plaintext original exists on disk only for the duration of the check.
                with _secret_file(job.session_bytes, None) as original_path:
                    verification = verify_recovery(original_path, output_path)
            else:
                verification = verify_recovery(None, output_path)
            verify_s = time.perf_counter() - started
            self._post(self._on_extract_done, output_path, recovered,
                       verification, extract_s, verify_s)
        except Exception as exc:
            logger.exception("Extraction failed")
            self._post(self._on_extract_error, classify_error(exc))

    def _on_extract_processing(self) -> None:
        self._set_phase(Phase.PROCESSING, "Extracting and decrypting")
        self.extract_strip.set_all("WAITING")
        for i in range(4):
            self.extract_strip.set_stage(i, "ACTIVE")
        self.extract_caption.configure(
            text="Production call in progress — per-stage progress is not exposed", fg=T.ACCENT)

    def _on_extract_verifying(self) -> None:
        self._set_phase(Phase.VERIFYING, "Comparing recovered secret with the original")
        for i in range(4):
            self.extract_strip.set_stage(i, "COMPLETE")
        self.extract_strip.set_stage(4, "ACTIVE")
        self.extract_caption.configure(text="Verifying integrity", fg=T.ACCENT)

    def _on_extract_error(self, err: UiError) -> None:
        self.session.extraction = ExtractionState(status=Phase.FAILED, error=err)
        self.extract_strip.set_all("ERROR")
        self.extract_caption.configure(
            text="Failed during the production call — failing stage not reported", fg=T.ERROR)
        self.verdict.configure(text="✕ EXTRACTION FAILED", fg=T.ERROR)
        self.extract_error.show(err)
        self._set_phase(Phase.FAILED, err.title.title())
        self._set_busy(False)
        self._refresh_analyze()

    def _on_extract_done(self, output: Path, recovered: bytes, v: VerificationState,
                         extract_s: float, verify_s: float) -> None:
        self.session.verification = v
        self.session.metrics.extract_s = extract_s
        self.session.metrics.verify_s = verify_s
        if v.passed:
            phase, detail = Phase.SUCCESS, "Recovery verified — exact match"
        elif not v.original_available:
            phase, detail = Phase.COMPLETE, "Extracted — original not provided, not verified"
        else:
            phase, detail = Phase.FAILED, "Recovery verification failed"
        self.session.extraction = ExtractionState(status=phase, recovered_size=len(recovered),
                                                  output_path=output)

        for i in range(4):
            self.extract_strip.set_stage(i, "COMPLETE")
        self.extract_strip.set_stage(3, "COMPLETE", f"{len(recovered):,} B recovered")
        if v.passed:
            self.extract_strip.set_stage(4, "COMPLETE", "SHA-256 + bytes match")
        elif not v.original_available:
            self.extract_strip.set_stage(4, "SKIPPED", "Original not provided")
        else:
            self.extract_strip.set_stage(4, "ERROR", "Mismatch")
        self.extract_caption.configure(text="Finished", fg=T.MUTED)

        self._render_recovered(recovered, output, v)
        self._render_verification(v, extract_s, verify_s, output)
        self._set_phase(phase, detail)
        self._set_busy(False)
        self._refresh_analyze()

    # ------------------------------------------------------- extract rendering
    @staticmethod
    def _as_text(data: bytes) -> Optional[str]:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return None
        if any(ord(c) < 32 and c not in "\n\r\t" for c in text):
            return None
        return text

    def _set_text_widget(self, text: str, color: str = T.TEXT, widget=None) -> None:
        widget = widget or self.rec_text
        widget.configure(state="normal", fg=color)
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _set_recovered_placeholder(self) -> None:
        self.rec_file.pack_forget()
        self.rec_text.pack(fill="both", expand=True)
        self._set_text_widget("The recovered secret will appear here after extraction.", T.DIM)
        self.rec_badge.configure(text="")

    def _render_recovered(self, data: bytes, output: Path, v: VerificationState) -> None:
        text = self._as_text(data)
        if text is not None:
            self.rec_file.pack_forget()
            self.rec_text.pack(fill="both", expand=True)
            shown = text[:RECOVERED_TEXT_LIMIT]
            if len(text) > RECOVERED_TEXT_LIMIT:
                shown += f"\n\n… truncated for display ({len(text):,} characters in total)"
            self._set_text_widget(shown)
            self.rec_badge.configure(text="TEXT", fg=T.ACCENT)
        else:
            self.rec_text.pack_forget()
            self.rec_file.pack(fill="x")
            self.rec_file.set("Filename", output.name)
            self.rec_file.set("Size", fmt_bytes(len(data)))
            self.rec_file.set("Path", _display_path(output))
            status = ("✓ PASS" if v.passed else "✕ FAIL" if v.original_available else "— Not verified")
            self.rec_file.set("Verification", status,
                              "ok" if v.passed else "bad" if v.original_available else "warn")
            self.rec_badge.configure(text="BINARY FILE", fg=T.ACCENT)

    def _render_verification(self, v: VerificationState, extract_s, verify_s, output: Path) -> None:
        def mark(value):
            if value is None:
                return "— Not verified", "warn"
            return ("✓ PASS", "ok") if value else ("✕ FAIL", "bad")

        if v.passed:
            self.verdict.configure(text="✓ RECOVERY VERIFIED", fg=T.SUCCESS)
            self.verdict_sub.configure(
                text="100% exact recovery — recovered bytes are identical to the original and "
                     "the SHA-256 digests match.")
        elif not v.original_available:
            self.verdict.configure(text="EXTRACTED — NOT VERIFIED", fg=T.WARNING)
            self.verdict_sub.configure(
                text="No original secret was provided, so integrity could not be checked. "
                     "The recovered SHA-256 is shown for manual comparison.")
        else:
            self.verdict.configure(text="✕ RECOVERY VERIFICATION FAILED", fg=T.ERROR)
            offset = (f" First difference at byte offset {v.first_mismatch:,}."
                      if v.first_mismatch is not None else "")
            self.verdict_sub.configure(
                text=f"Recovered data differs from the original "
                     f"({v.original_size:,} vs {v.recovered_size:,} bytes).{offset}")
        text, tone = mark(v.byte_match)
        self.ver_kv.set("Byte-for-byte match", text, tone)
        text, tone = mark(v.sha256_match)
        self.ver_kv.set("SHA-256 match", text, tone)
        self.ver_kv.set("Original size", fmt_bytes(v.original_size) if v.original_available else "—")
        self.ver_kv.set("Recovered size", fmt_bytes(v.recovered_size))
        self.ver_kv.set("Extraction time", fmt_seconds(extract_s))
        self.ver_kv.set("Verification time", fmt_seconds(verify_s))
        self.orig_hash_field.set(v.original_sha256 or "Not available")
        self.rec_hash_field.set(v.recovered_sha256 or "")
        self.rec_path_field.set(_display_path(output))

    def _reset_extract_results(self) -> None:
        self._set_recovered_placeholder()
        self.verdict.configure(text="AWAITING EXTRACTION", fg=T.MUTED)
        self.verdict_sub.configure(text="")
        self.ver_kv.reset()
        for field in (self.orig_hash_field, self.rec_hash_field, self.rec_path_field):
            field.set("")
        self.extract_strip.set_all("WAITING")
        self.extract_caption.configure(text="Idle", fg=T.MUTED)
        self.extract_error.hide()

    # ----------------------------------------------------------------- analyze
    def _refresh_analyze(self) -> None:
        e, m, v = self.session.embedding, self.session.metrics, self.session.verification
        cap = e.capacity
        t = self.tiles
        t["secret"].set(fmt_bytes(e.secret_size) if e.secret_size is not None else None)
        t["payload"].set(fmt_bits(e.payload_bits) if e.payload_bits is not None else None)
        t["packets"].set(fmt_count(e.packet_count) if e.packet_count is not None else None)
        t["frames_used"].set(fmt_count(e.embedded_frames) if e.embedded_frames is not None else None)
        t["frames_req"].set(f"{cap.required_frames:,}" if cap else None)
        t["frames_avail"].set(f"{cap.available_frames:,}" if cap else None)
        t["psnr"].set(fmt_psnr(m.psnr) if m.psnr is not None else None)
        t["mse"].set(fmt_mse(m.mse) if m.mse is not None else None)
        t["ssim"].set(fmt_ssim(m.ssim) if m.ssim is not None else None)
        if v.original_available:
            t["byte"].set("✓ PASS" if v.byte_match else "✕ FAIL", "ok" if v.byte_match else "bad")
            t["sha"].set("✓ PASS" if v.sha256_match else "✕ FAIL", "ok" if v.sha256_match else "bad")
        else:
            t["byte"].set(None)
            t["sha"].set(None)
        t["ber"].set(None)
        t["t_embed"].set(fmt_seconds(m.embed_s) if m.embed_s is not None else None)
        t["t_extract"].set(fmt_seconds(m.extract_s) if m.extract_s is not None else None)
        t["t_verify"].set(fmt_seconds(m.verify_s) if m.verify_s is not None else None)
        self.analyze_config.configure(
            text=(f"Configuration used: Block {cap.block_size} · Gap {cap.gap} · "
                  f"Channel {CHANNEL_NAMES.get(CHANNEL, CHANNEL)} · Delta {cap.delta} · MP4V"
                  if cap else ""))


# =============================================================================
def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = tk.Tk()
    StegaFusionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
