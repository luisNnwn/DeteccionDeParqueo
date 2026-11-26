"""Interfaz de usuario para configurar y supervisar el estacionamiento."""

import json
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk

    PIL_OK = True
except ImportError:
    PIL_OK = False

from parking_engine import (
    AsyncAnalyzer,
    BASE,
    CAMERA_ANALYSIS_INTERVAL_S,
    CONFIG_PATH,
    LAST_STATE_PATH,
    LIVE_DISPLAY_FPS,
    RESULTS,
    YOLO,
    _load_yolo,
    _save_camera_snapshot,
    analyze_frame,
    detect_parking_spaces,
    draw_camera_status,
)


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Aforo Inteligente")
        root.geometry("1400x820")
        root.configure(bg="#0b1220")

        self.config = self.load_config()
        self.last_result = self._load_last_state()
        self.reference = None
        self.reference_photo = None
        self.display_photo = None
        self.display_scale = 1.0
        self.display_offset = (0, 0)
        self.display_size = (0, 0)
        self.points: list = []
        self._cam_cap = None
        self._cam_running = False
        self._cam_thread = None

        self._style_setup()
        self.make_ui()
        if self.last_result is not None:
            self._restore_last_state()
        else:
            self.refresh_map()
        self._check_yolo_status()

    # ── CONFIG ─────────────────────────────────
    def load_config(self) -> dict:
        if CONFIG_PATH.exists():
            try:
                return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"spaces": [], "capacity": 0}

    def _space_config_signature(self) -> str:
        identity = {
            "reference_path": self.config.get("reference_path"),
            "reference_width": self.config.get("reference_width"),
            "reference_height": self.config.get("reference_height"),
            "spaces": self.config.get("spaces", []),
        }
        return json.dumps(identity, sort_keys=True, ensure_ascii=False)

    def _load_last_state(self):
        if not LAST_STATE_PATH.exists():
            return None
        try:
            saved = json.loads(LAST_STATE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            messagebox.showwarning(
                "Estado anterior no disponible",
                f"No se pudo leer el ultimo estado guardado:\n{error}",
                parent=self.root,
            )
            return None

        if not isinstance(saved, dict):
            messagebox.showwarning(
                "Estado anterior no disponible",
                "El archivo del ultimo estado no tiene un formato valido.",
                parent=self.root,
            )
            return None
        if saved.get("config_signature") != self._space_config_signature():
            return None

        occupied = saved.get("occupied")
        space_ids = {sp["id"] for sp in self.config.get("spaces", [])}
        valid_values = isinstance(occupied, dict) and set(occupied) == space_ids
        if valid_values:
            valid_values = all(
                value is None
                or (
                    isinstance(value, dict)
                    and isinstance(value.get("type"), str)
                    and isinstance(value.get("color"), str)
                )
                for value in occupied.values()
            )
        timestamp = saved.get("timestamp")
        if not valid_values or not isinstance(timestamp, str):
            messagebox.showwarning(
                "Estado anterior no disponible",
                "El ultimo estado guardado esta incompleto o dañado.",
                parent=self.root,
            )
            return None

        return {
            "occupied": occupied,
            "timestamp": timestamp,
            "config_signature": saved["config_signature"],
        }

    def _save_last_state(self, result: dict):
        occupied = result["occupied"]
        space_ids = {sp["id"] for sp in self.config.get("spaces", [])}
        if set(occupied) != space_ids:
            raise ValueError("El resultado no coincide con los espacios configurados.")
        result["config_signature"] = self._space_config_signature()
        state = {
            "timestamp": result["timestamp"],
            "occupied": occupied,
            "config_signature": result["config_signature"],
        }
        LAST_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        LAST_STATE_PATH.write_text(
            json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _restore_last_state(self):
        result = self.last_result
        total = len(self.config.get("spaces", []))
        occupied = sum(value is not None for value in result["occupied"].values())
        available = total - occupied
        self._populate_tree(self.photo_tree, result)
        self._populate_tree(self.cam_tree, result)
        self.available_label.config(text=str(available))
        self.occupied_label.config(text=str(occupied))
        self.occupancy_label.config(
            text=f"{round(occupied / total * 100) if total else 0}%"
        )
        self.cam_avail_label.config(text=str(available))
        self.cam_occup_label.config(text=str(occupied))
        self.photo_summary.config(
            text=f"Ultimo analisis guardado: {occupied} / {total}  |  {result['timestamp']}"
        )
        self.cam_status_label.config(
            text=f"Ultimo analisis guardado: {result['timestamp']}",
            fg="#f59e0b",
        )
        self.refresh_map()

    def save_config(self):
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(
            json.dumps(self.config, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # ── ESTILOS ────────────────────────────────
    def _style_setup(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background="#111827",
            fieldbackground="#111827",
            foreground="#e2e8f0",
            rowheight=30,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Treeview.Heading",
            background="#1e293b",
            foreground="white",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
        )
        style.map(
            "Treeview",
            background=[("selected", "#1d4ed8")],
            foreground=[("selected", "white")],
        )
        style.configure(
            "Map.Vertical.TScrollbar",
            background="#1e293b",
            troughcolor="#020617",
            bordercolor="#020617",
            arrowcolor="#cbd5e1",
            lightcolor="#334155",
            darkcolor="#0f172a",
            relief="flat",
            arrowsize=14,
            width=14,
        )
        style.map(
            "Map.Vertical.TScrollbar",
            background=[("pressed", "#2563eb"), ("active", "#334155")],
            arrowcolor=[("pressed", "white"), ("active", "white")],
        )

    # ── WIDGET HELPERS ─────────────────────────
    def button(self, parent, text, cmd, primary=False, danger=False):
        bg = "#2563eb" if primary else ("#7f1d1d" if danger else "#1e293b")
        abg = "#1d4ed8" if primary else ("#991b1b" if danger else "#334155")
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg="white",
            activeforeground="white",
            activebackground=abg,
            relief="flat",
            bd=0,
            padx=12,
            pady=9,
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
        )

    def metric(self, parent, title, color):
        frame = tk.Frame(parent, bg="#172033")
        frame.pack(fill="x", padx=12, pady=(12, 0))
        tk.Label(
            frame, text=title, bg="#172033", fg="#94a3b8", font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", padx=12, pady=(10, 0))
        label = tk.Label(
            frame, text="--", bg="#172033", fg=color, font=("Segoe UI", 25, "bold")
        )
        label.pack(anchor="w", padx=12, pady=(0, 10))
        return label

    # ── UI PRINCIPAL ───────────────────────────
    def make_ui(self):
        head = tk.Frame(self.root, bg="#0f172a")
        head.pack(fill="x")
        tk.Label(
            head,
            text="AFORO INTELIGENTE",
            bg="#0f172a",
            fg="white",
            font=("Segoe UI", 17, "bold"),
        ).pack(side="left", padx=20, pady=14)
        tk.Label(
            head,
            text="Detector: YOLO + OpenCV",
            bg="#0f172a",
            fg="#64748b",
            font=("Segoe UI", 9),
        ).pack(side="left", padx=4)
        self.status = tk.Label(
            head,
            text="Cargando YOLO...",
            bg="#0f172a",
            fg="#f59e0b",
            font=("Segoe UI", 10, "bold"),
        )
        self.status.pack(side="right", padx=20)

        nav = tk.Frame(self.root, bg="#0b1220")
        nav.pack(fill="x", padx=14, pady=(12, 0))
        self.content = tk.Frame(self.root, bg="#0b1220")
        self.content.pack(fill="both", expand=True, padx=14, pady=(10, 14))

        pages_def = [
            ("guard", "VIGILANTE"),
            ("photos", "FOTOS"),
            ("camera", "CAMARA EN VIVO"),
            ("spaces", "ESPACIOS"),
            ("history", "HISTORIAL"),
        ]
        self.pages: dict = {}
        self.nav_buttons: dict = {}
        for col, (page, label) in enumerate(pages_def):
            self.pages[page] = tk.Frame(self.content, bg="#0b1220")
            btn = tk.Button(
                nav,
                text=label,
                command=lambda p=page: self.show_page(p),
                bg="#1e293b",
                fg="#cbd5e1",
                activebackground="#334155",
                activeforeground="white",
                relief="flat",
                bd=0,
                padx=10,
                pady=10,
                cursor="hand2",
                font=("Segoe UI", 9, "bold"),
            )
            btn.grid(row=0, column=col, sticky="ew", padx=3)
            self.nav_buttons[page] = btn
        for col in range(len(pages_def)):
            nav.grid_columnconfigure(col, weight=1, uniform="nav")

        self.make_guard()
        self.make_photos()
        self.make_camera()
        self.make_spaces()
        self.make_history()
        self.show_page("guard")

    def show_page(self, page: str):
        if page not in ("camera", "guard"):
            self._stop_camera()
        for fr in self.pages.values():
            fr.pack_forget()
        self.pages[page].pack(fill="both", expand=True)
        self.current_page = page
        for name, btn in self.nav_buttons.items():
            sel = name == page
            btn.configure(
                bg="#2563eb" if sel else "#1e293b",
                fg="white" if sel else "#cbd5e1",
                activebackground="#1d4ed8" if sel else "#334155",
            )
        if page == "history":
            self.refresh_history()

    def _toggle_guard_view(self, _event=None):
        if not self.guard_camera_ready or self.guard_animating:
            return
        self._animate_guard_view(not self.guard_camera_visible)

    def _animate_guard_view(self, show_camera: bool):
        if self.guard_animating or show_camera == self.guard_camera_visible:
            return
        self.guard_animating = True

        def animate(step=0):
            progress = min(step / 10, 1)
            map_x = -progress if show_camera else -1 + progress
            camera_x = 1 - progress if show_camera else progress
            self.guard_map_view.place_configure(relx=map_x)
            self.guard_camera_view.place_configure(relx=camera_x)
            if step < 10:
                self.guard_animation_id = self.root.after(16, lambda: animate(step + 1))
                return

            self.guard_camera_visible = show_camera
            self.guard_animating = False
            self.guard_animation_id = None
            self.guard_view_title.config(
                text="CAMARA EN VIVO" if show_camera else "MAPA DE ESPACIOS"
            )

        animate()

    # ── PESTAÑA VIGILANTE ──────────────────────
    def make_guard(self):
        left = tk.Frame(self.pages["guard"], bg="#111827")
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        right = tk.Frame(self.pages["guard"], bg="#111827", width=340)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self.guard_view_title = tk.Label(
            left,
            text="MAPA DE ESPACIOS",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 13, "bold"),
        )
        self.guard_view_title.pack(anchor="w", padx=15, pady=12)
        self.guard_state_label = tk.Label(
            left,
            text="SIN ANALISIS GUARDADO",
            bg="#111827",
            fg="#94a3b8",
            font=("Segoe UI", 9),
        )
        self.guard_state_label.pack(anchor="w", padx=15, pady=(0, 8))
        view_host = tk.Frame(left, bg="#020617")
        view_host.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.guard_map_view = tk.Frame(view_host, bg="#020617")
        self.guard_map_view.place(relx=0, rely=0, relwidth=1, relheight=1)
        map_area = tk.Frame(self.guard_map_view, bg="#020617")
        map_area.pack(fill="both", expand=True)
        map_area.grid_rowconfigure(0, weight=1)
        map_area.grid_columnconfigure(0, weight=1)
        self.map = tk.Canvas(map_area, bg="#020617", highlightthickness=0)
        self.map.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(
            map_area,
            orient="vertical",
            command=self.map.yview,
            style="Map.Vertical.TScrollbar",
        )
        sb.grid(row=0, column=1, sticky="ns")
        self.map.configure(yscrollcommand=sb.set)
        self.map.bind("<Configure>", lambda e: self.refresh_map(e.width, e.height))
        self.map.bind("<MouseWheel>", self._scroll_map)
        self.guard_camera_view = tk.Frame(view_host, bg="#020617")
        self.guard_camera_view.place(relx=1, rely=0, relwidth=1, relheight=1)
        self.guard_camera_main = tk.Label(
            self.guard_camera_view,
            bg="#020617",
            fg="#64748b",
            text="Active la webcam para ver la imagen en vivo.",
            cursor="hand2",
            font=("Segoe UI", 12),
        )
        self.guard_camera_main.pack(fill="both", expand=True)
        self.guard_camera_main.bind("<Button-1>", self._toggle_guard_view)
        self.guard_camera_visible = False
        self.guard_camera_ready = False
        self.guard_animating = False
        self.guard_animation_id = None
        self.guard_preview_size = (300, 180)
        self.available_label = self.metric(right, "DISPONIBLES", "#22c55e")
        self.occupied_label = self.metric(right, "OCUPADOS", "#ef4444")
        self.occupancy_label = self.metric(right, "OCUPACION", "#f59e0b")
        tk.Label(
            right,
            text="VISTA DE CAMARA",
            bg="#111827",
            fg="#94a3b8",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=14, pady=(15, 5))
        self.guard_camera_preview = tk.Label(
            right,
            bg="#020617",
            fg="#64748b",
            text="Camara no detectada",
            font=("Segoe UI", 9),
            cursor="hand2",
        )
        self.guard_camera_preview.pack(fill="both", expand=True, padx=14, pady=(0, 8))
        self.guard_camera_preview.bind("<Button-1>", self._toggle_guard_view)
        self.guard_camera_preview.bind("<Configure>", self._resize_guard_preview)

    def _resize_guard_preview(self, event):
        self.guard_preview_size = (max(1, event.width), max(1, event.height))

    # ── PESTAÑA FOTOS ──────────────────────────
    def make_photos(self):
        bar = tk.Frame(self.pages["photos"], bg="#111827")
        bar.pack(fill="x", pady=(0, 10))
        tk.Label(
            bar,
            text="ANALISIS DE FOTOGRAFIAS",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left", padx=14, pady=12)
        self.button(bar, "Analizar carpeta", self.analyze_folder).pack(
            side="right", padx=8, pady=8
        )
        self.button(bar, "Seleccionar fotos", self.select_photos, primary=True).pack(
            side="right", padx=8, pady=8
        )
        body = tk.Frame(self.pages["photos"], bg="#0b1220")
        body.pack(fill="both", expand=True)
        self.preview = tk.Label(
            body,
            bg="#020617",
            fg="#64748b",
            text="Cargue una fotografia para analizar.",
            font=("Segoe UI", 12),
        )
        self.preview.pack(side="left", fill="both", expand=True, padx=(0, 8))
        panel = tk.Frame(body, bg="#111827", width=460)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        tk.Label(
            panel,
            text="RESULTADO POR ESPACIO",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=12, pady=12)
        self.photo_tree = ttk.Treeview(
            panel, columns=("id", "state", "kind", "color"), show="headings"
        )
        for c, lbl, w in [
            ("id", "ESPACIO", 80),
            ("state", "ESTADO", 110),
            ("kind", "TIPO", 120),
            ("color", "COLOR", 110),
        ]:
            self.photo_tree.heading(c, text=lbl)
            self.photo_tree.column(c, width=w, anchor="center")
        self.photo_tree.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.photo_summary = tk.Label(
            panel,
            text="--",
            bg="#111827",
            fg="#fbbf24",
            font=("Segoe UI", 9),
            wraplength=430,
            justify="left",
        )
        self.photo_summary.pack(anchor="w", padx=12, pady=(0, 12))

    # ── PESTAÑA CAMARA ─────────────────────────
    def make_camera(self):
        bar = tk.Frame(self.pages["camera"], bg="#111827")
        bar.pack(fill="x", pady=(0, 10))
        tk.Label(
            bar,
            text="CAMARA EN VIVO",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left", padx=14, pady=12)
        self.button(bar, "Detener", self._stop_camera, danger=True).pack(
            side="right", padx=8, pady=8
        )
        self.button(bar, "IP / RTSP", self.open_ip_camera).pack(
            side="right", padx=8, pady=8
        )
        self.button(bar, "Webcam", self.open_webcam, primary=True).pack(
            side="right", padx=8, pady=8
        )
        body = tk.Frame(self.pages["camera"], bg="#0b1220")
        body.pack(fill="both", expand=True)
        self.cam_canvas = tk.Label(
            body,
            bg="#020617",
            fg="#64748b",
            text="Active la webcam o ingrese una URL de camara IP.",
            font=("Segoe UI", 12),
        )
        self.cam_canvas.pack(side="left", fill="both", expand=True, padx=(0, 8))
        panel = tk.Frame(body, bg="#111827", width=360)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        tk.Label(
            panel,
            text="ESTADO EN VIVO",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=12, pady=12)
        self.cam_status_label = tk.Label(
            panel,
            text="Sin camara activa.",
            bg="#111827",
            fg="#64748b",
            wraplength=320,
            justify="left",
            font=("Segoe UI", 10),
        )
        self.cam_status_label.pack(anchor="w", padx=12)
        self.cam_avail_label = self.metric(panel, "DISPONIBLES", "#22c55e")
        self.cam_occup_label = self.metric(panel, "OCUPADOS", "#ef4444")
        tk.Label(
            panel,
            text="DETALLE POR ESPACIO",
            bg="#111827",
            fg="#94a3b8",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=12, pady=(15, 5))
        self.cam_tree = ttk.Treeview(
            panel, columns=("id", "state", "kind", "color"), show="headings"
        )
        for c, lbl, w in [
            ("id", "ESPACIO", 70),
            ("state", "ESTADO", 90),
            ("kind", "TIPO", 100),
            ("color", "COLOR", 90),
        ]:
            self.cam_tree.heading(c, text=lbl)
            self.cam_tree.column(c, width=w, anchor="center")
        self.cam_tree.pack(fill="both", expand=True, padx=10, pady=(0, 8))

    # ── PESTAÑA ESPACIOS ───────────────────────
    def make_spaces(self):
        bar = tk.Frame(self.pages["spaces"], bg="#111827")
        bar.pack(fill="x", pady=(0, 10))
        tk.Label(
            bar,
            text="CONFIGURAR ESPACIOS",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left", padx=14, pady=12)
        self.button(
            bar, "Cargar foto referencia", self.load_reference, primary=True
        ).pack(side="right", padx=8, pady=8)
        self.button(bar, "Tomar foto camara", self.capture_reference_from_camera).pack(
            side="right", padx=8, pady=8
        )
        self.button(bar, "Guardar espacios", self.save_spaces).pack(
            side="right", padx=8, pady=8
        )
        self.button(
            bar, "Detectar espacios automaticamente", self.auto_detect_spaces
        ).pack(side="right", padx=8, pady=8)
        self.button(bar, "Deshacer ultimo", self.undo_space).pack(
            side="right", padx=8, pady=8
        )
        self.button(bar, "Limpiar", self.clear_spaces).pack(
            side="right", padx=8, pady=8
        )
        tk.Label(
            self.pages["spaces"],
            text=(
                '1) Cargue una foto de referencia o tomela desde la camara. Presione '
                '"Detectar espacios automaticamente" y revise el resultado. '
                "2) Si hace falta, marque las 4 esquinas de cada espacio y presione "
                '"Guardar espacios".'
            ),
            bg="#0b1220",
            fg="#cbd5e1",
            font=("Segoe UI", 10),
            wraplength=1300,
            justify="left",
        ).pack(anchor="w", pady=(0, 8))
        self.space_canvas = tk.Canvas(
            self.pages["spaces"], bg="#020617", highlightthickness=0
        )
        self.space_canvas.pack(fill="both", expand=True)
        self.space_canvas.bind("<Button-1>", self.space_click)

    # ── PESTAÑA HISTORIAL ──────────────────────
    def make_history(self):
        bar = tk.Frame(self.pages["history"], bg="#111827")
        bar.pack(fill="x")
        tk.Label(
            bar,
            text="HISTORIAL DE ANALISIS",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left", padx=14, pady=12)
        self.history_count = tk.Label(
            bar, text="0 analisis", bg="#111827", fg="white", font=("Segoe UI", 9)
        )
        self.history_count.pack(side="left", padx=(0, 10))
        self.button(bar, "Actualizar", self.refresh_history).pack(
            side="right", padx=10, pady=8
        )
        clr = self.button(bar, "Vaciar historial", self.clear_history, danger=True)
        clr.pack(side="right", padx=4, pady=8)
        self.delete_history_button = self.button(
            bar, "Eliminar seleccionado", self.delete_history_entry
        )
        self.delete_history_button.configure(
            bg="#9a3412", activebackground="#c2410c", state="disabled"
        )
        self.delete_history_button.pack(side="right", padx=4, pady=8)
        self.history = ttk.Treeview(
            self.pages["history"],
            columns=("time", "file", "occupied", "free"),
            show="headings",
        )
        for c, lbl, w in [
            ("time", "FECHA/HORA", 160),
            ("file", "ARCHIVO", 360),
            ("occupied", "OCUPADOS", 120),
            ("free", "DISPONIBLES", 120),
        ]:
            self.history.heading(c, text=lbl)
            self.history.column(c, width=w)
        self.history.pack(fill="both", expand=True, padx=10, pady=10)
        self.history.bind("<<TreeviewSelect>>", self.update_history_actions)
        self.refresh_history()

    # ── DETECTOR STATUS ────────────────────────
    def _set_detector_status(self, r: dict):
        if r.get("mode") == "yolo":
            t, c = f"YOLO + OPENCV ({YOLO['name']})", "#22c55e"
        else:
            t, c = "SOLO OPENCV (YOLO no disponible)", "#ef4444"
        self.root.after(0, lambda: self.status.config(text=t, fg=c))

    def _check_yolo_status(self):
        def _check_yolo():
            model = _load_yolo()
            if model is not None:
                self.root.after(
                    0,
                    lambda: self.status.config(
                        text=f"YOLO LISTO ({YOLO['name']})", fg="#22c55e"
                    ),
                )
            else:
                why = YOLO["why"] or "YOLO desactivado"
                self.root.after(
                    0,
                    lambda: self.status.config(
                        text="YOLO NO DISPONIBLE - SOLO OPENCV", fg="#ef4444"
                    ),
                )
                self.root.after(
                    0,
                    lambda: messagebox.showwarning(
                        "YOLO no disponible",
                        f"{why}\n\nSin YOLO la app usa solo OpenCV, que es mucho menos preciso.\n"
                        "Instale con:  pip install ultralytics",
                    ),
                )

        threading.Thread(target=_check_yolo, daemon=True).start()

    # ── ANALISIS DE FOTOS ──────────────────────
    def select_photos(self):
        files = filedialog.askopenfilenames(
            filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if files:
            threading.Thread(
                target=self._analyze_photo_files, args=(list(files),), daemon=True
            ).start()

    def analyze_folder(self):
        folder = filedialog.askdirectory()
        if not folder:
            return
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = [str(p) for p in Path(folder).iterdir() if p.suffix.lower() in exts]
        if not files:
            messagebox.showwarning(
                "Sin imagenes", "No se encontraron imagenes en esa carpeta."
            )
            return
        threading.Thread(
            target=self._analyze_photo_files, args=(files,), daemon=True
        ).start()

    def _analyze_photo_files(self, files: list):
        if not self.config.get("spaces"):
            self.root.after(
                0,
                lambda: messagebox.showwarning(
                    "Configure espacios",
                    "Marque y guarde los espacios en la pestana ESPACIOS.",
                ),
            )
            return
        self.root.after(
            0,
            lambda: self.status.config(
                text="ANALIZANDO CON YOLO + OPENCV...", fg="#f59e0b"
            ),
        )
        for path in files:
            try:
                frame = cv2.imread(path)
                if frame is None:
                    raise ValueError(f"No se pudo leer: {path}")
                result = analyze_frame(
                    frame,
                    self.config["spaces"],
                    self.config,
                )
                result["path"] = path
                self._last_mode = result.get("mode", "yolo")
                self.save_result(result)
                self.root.after(0, lambda r=result: self._show_photo_result(r))
            except Exception as e:
                err = str(e)
                self.root.after(
                    0, lambda m=err: messagebox.showerror("Error de analisis", m)
                )
        self.root.after(
            0,
            lambda: self.status.config(
                text=(
                    "ANALISIS COMPLETADO (YOLO + OpenCV)"
                    if getattr(self, "_last_mode", "yolo") == "yolo"
                    else "ANALISIS COMPLETADO (SOLO OpenCV, YOLO no disponible)"
                ),
                fg="#22c55e"
                if getattr(self, "_last_mode", "yolo") == "yolo"
                else "#ef4444",
            ),
        )

    def _show_photo_result(self, r: dict):
        r["config_signature"] = self._space_config_signature()
        self.last_result = r
        im = Image.fromarray(cv2.cvtColor(r["image"], cv2.COLOR_BGR2RGB))
        im.thumbnail((900, 680))
        self.display_photo = ImageTk.PhotoImage(im)
        self.preview.config(image=self.display_photo, text="")
        self._populate_tree(self.photo_tree, r)
        total = len(r["occupied"])
        n = r["occupied_count"]
        self.available_label.config(text=str(r["available_count"]))
        self.occupied_label.config(text=str(n))
        self.occupancy_label.config(text=f"{round(n / total * 100) if total else 0}%")
        self.photo_summary.config(text=f"Ocupados: {n} / {total}  |  {r['timestamp']}")
        self.refresh_map()
        self.show_page("photos")

    def _populate_tree(self, tree: ttk.Treeview, r: dict):
        for item in tree.get_children():
            tree.delete(item)
        for sp in self.config["spaces"]:
            det = r["occupied"].get(sp["id"])
            tree.insert(
                "",
                "end",
                values=(
                    sp["id"],
                    "OCUPADO" if det else "DISPONIBLE",
                    (det.get("type") or "").title() if det else "--",
                    (det.get("color") or "").title() if det else "--",
                ),
            )

    # ── CAMARA EN VIVO ─────────────────────────
    def open_webcam(self):
        if not self.config.get("spaces"):
            messagebox.showwarning(
                "Configure espacios", "Marque los espacios antes de usar la camara."
            )
            return
        self._stop_camera()
        dlg = tk.Toplevel(self.root)
        dlg.title("Seleccionar webcam")
        dlg.geometry("460x190")
        dlg.configure(bg="#111827")
        dlg.grab_set()
        tk.Label(
            dlg,
            text="Selecciona el indice de la camara USB:",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=20, pady=(18, 8))
        camera_var = tk.StringVar()
        camera_select = ttk.Combobox(
            dlg, textvariable=camera_var, state="readonly", width=16
        )
        camera_select.pack(anchor="w", padx=20)
        status = tk.Label(
            dlg,
            text="Buscando camaras disponibles...",
            bg="#111827",
            fg="#94a3b8",
            font=("Segoe UI", 9),
        )
        status.pack(anchor="w", padx=20, pady=(8, 0))
        buttons = tk.Frame(dlg, bg="#111827")
        buttons.pack(side="bottom", fill="x", padx=12, pady=12)

        def connect():
            if not camera_var.get():
                return
            source = int(camera_var.get())
            dlg.destroy()
            self._cam_running = True
            self._cam_thread = threading.Thread(
                target=self._camera_loop, args=(source,), daemon=True
            )
            self._cam_thread.start()

        connect_button = self.button(buttons, "Conectar", connect, primary=True)
        connect_button.pack(side="right", padx=6)
        connect_button.config(state="disabled")
        scan_button = self.button(buttons, "Buscar de nuevo", lambda: scan())
        scan_button.pack(side="right", padx=6)
        self.button(buttons, "Cancelar", dlg.destroy).pack(side="right", padx=6)

        def show_cameras(indices):
            if not dlg.winfo_exists():
                return
            camera_select.config(values=[str(index) for index in indices])
            if indices:
                preferred = next((index for index in indices if index != 0), indices[0])
                camera_var.set(str(preferred))
                status.config(
                    text=(
                        f"Detectadas: {', '.join(map(str, indices))}. "
                        "Si no es la USB, prueba otro indice."
                    ),
                    fg="#22c55e",
                )
                connect_button.config(state="normal")
            else:
                camera_var.set("")
                status.config(
                    text=(
                        "No se detectaron camaras (indices 0-9). "
                        "Revisa la conexion y los permisos de Windows."
                    ),
                    fg="#f59e0b",
                )
                connect_button.config(state="disabled")
            scan_button.config(state="normal")

        def scan():
            scan_button.config(state="disabled")
            connect_button.config(state="disabled")
            status.config(text="Buscando camaras disponibles...", fg="#94a3b8")

            def scan_worker():
                indices = self._available_webcams()
                self.root.after(0, lambda: show_cameras(indices))

            threading.Thread(target=scan_worker, daemon=True).start()

        scan()

    def _available_webcams(self):
        indices = []
        for index in range(10):
            capture = cv2.VideoCapture(index)
            try:
                if capture.isOpened() and capture.read()[0]:
                    indices.append(index)
            finally:
                capture.release()
        return indices

    def open_ip_camera(self):
        if not self.config.get("spaces"):
            messagebox.showwarning(
                "Configure espacios", "Marque los espacios antes de usar la camara."
            )
            return
        dlg = tk.Toplevel(self.root)
        dlg.title("URL de camara IP / RTSP")
        dlg.geometry("460x140")
        dlg.configure(bg="#111827")
        dlg.grab_set()
        tk.Label(
            dlg,
            text="URL de la camara (rtsp://... o http://...):",
            bg="#111827",
            fg="white",
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=20, pady=(18, 4))
        var = tk.StringVar(value="rtsp://")
        tk.Entry(
            dlg,
            textvariable=var,
            width=52,
            bg="#1e293b",
            fg="white",
            font=("Segoe UI", 10),
            insertbackground="white",
            relief="flat",
        ).pack(padx=20, fill="x")

        def _go():
            url = var.get().strip()
            dlg.destroy()
            if url:
                self._stop_camera()
                self._cam_running = True
                self._cam_thread = threading.Thread(
                    target=self._camera_loop, args=(url,), daemon=True
                )
                self._cam_thread.start()

        self.button(dlg, "Conectar", _go, primary=True).pack(pady=12)

    def _stop_camera(self):
        self._cam_running = False
        if self._cam_cap is not None:
            try:
                self._cam_cap.release()
            except Exception:
                pass
            self._cam_cap = None
        if hasattr(self, "guard_camera_preview"):
            if self.guard_animation_id is not None:
                self.root.after_cancel(self.guard_animation_id)
                self.guard_animation_id = None
            self.guard_camera_visible = False
            self.guard_animating = False
            self.guard_camera_ready = False
            self.guard_map_view.place_configure(relx=0)
            self.guard_camera_view.place_configure(relx=1)
            self.guard_view_title.config(text="MAPA DE ESPACIOS")
            self.guard_camera_main.config(
                image="", text="Active la webcam para ver la imagen en vivo."
            )
            self.guard_camera_preview.config(image="", text="Camara no detectada")
            self.guard_camera_main._photo_ref = None
            self.guard_camera_preview._photo_ref = None

    def _camera_loop(self, source):
        cap = cv2.VideoCapture(source)
        self._cam_cap = cap
        if not cap.isOpened():
            self._cam_running = False
            cap.release()
            self._cam_cap = None
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Error", f"No se pudo abrir la camara: {source}"
                ),
            )
            return
        self.root.after(
            0,
            lambda: self.cam_status_label.config(
                text=f"CAMARA ACTIVA  |  Fuente: {source}", fg="#22c55e"
            ),
        )
        frame_interval = 1.0 / LIVE_DISPLAY_FPS
        last_display = 0.0
        spaces = self.config["spaces"]
        ok0, f0 = cap.read()
        if ok0 and self.config.get("reference_width"):
            ra = self.config["reference_width"] / self.config["reference_height"]
            ca = f0.shape[1] / f0.shape[0]
            if abs(ra - ca) / ra > 0.03:
                self.root.after(
                    0,
                    lambda: messagebox.showwarning(
                        "Proporcion distinta",
                        "La camara tiene otra proporcion que la foto de referencia: los espacios no van a "
                        "coincidir. Use 'Foto desde la camara' en la pestaña ESPACIOS y marque de nuevo.",
                    ),
                )

        def on_result(r):
            r["path"] = f"cam_{int(time.time())}"
            r["source"] = source
            self._set_detector_status(r)
            self.root.after(0, lambda res=r: self._update_cam_ui(res))

        def on_error(m):
            self.root.after(
                0,
                lambda: self.cam_status_label.config(text=f"Error: {m}", fg="#ef4444"),
            )

        analyzer = AsyncAnalyzer(
            spaces,
            self.config,
            on_result,
            on_error,
            interval_s=CAMERA_ANALYSIS_INTERVAL_S,
            confirm_frames=1,
        )
        last_snapshot_at = 0.0
        try:
            while self._cam_running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue
                now = time.time()
                if now - last_snapshot_at >= CAMERA_ANALYSIS_INTERVAL_S:
                    if analyzer.offer(frame, force=True):
                        last_snapshot_at = now
                        try:
                            _save_camera_snapshot(frame)
                        except (OSError, cv2.error) as error:
                            on_error(str(error))
                if now - last_display >= frame_interval:
                    occ = analyzer.occupied
                    disp = draw_camera_status(frame, spaces, self.config, occ)
                    self._queue_display(disp, self.cam_canvas)
                    self._queue_display(disp, self.guard_camera_main)
                    self._queue_display(
                        disp,
                        self.guard_camera_preview,
                        max_size=self.guard_preview_size,
                    )
                    last_display = now
        finally:
            analyzer.stop()
            cap.release()
            self._cam_cap = None
            self.root.after(
                0,
                lambda: self.cam_status_label.config(
                    text="Camara detenida.", fg="#64748b"
                ),
            )

    def _update_cam_ui(self, r: dict):
        r["config_signature"] = self._space_config_signature()
        try:
            self._save_last_state(r)
        except (OSError, ValueError) as error:
            messagebox.showerror(
                "No se pudo guardar el ultimo estado",
                str(error),
                parent=self.root,
            )
        self.last_result = r
        n = r["occupied_count"]
        total = len(r["occupied"])
        self.cam_avail_label.config(text=str(r["available_count"]))
        self.cam_occup_label.config(text=str(n))
        self.cam_status_label.config(
            text=(
                f"CAMARA ACTIVA | Fuente: {r.get('source', '--')} | "
                f"Ultima captura: {r['timestamp']}"
            ),
            fg="#22c55e",
        )
        self._populate_tree(self.cam_tree, r)
        self.available_label.config(text=str(r["available_count"]))
        self.occupied_label.config(text=str(n))
        self.occupancy_label.config(text=f"{round(n / total * 100) if total else 0}%")
        self.refresh_map()

    def _queue_display(
        self,
        frame: np.ndarray,
        canvas: tk.Label,
        max_size: tuple = (900, 650),
    ):
        """Convierte frame BGR y lo renderiza en el widget de forma thread-safe."""
        try:
            h, w = frame.shape[:2]
            max_width, max_height = max_size
            scale = min(max_width / w, max_height / h, 1.0)
            dw, dh = int(w * scale), int(h * scale)
            if dw > 0 and dh > 0:
                disp = cv2.resize(frame, (dw, dh))
                img = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
                photo = ImageTk.PhotoImage(img)
                self.root.after(0, lambda c=canvas, p=photo: self._set_canvas(c, p))
        except Exception:
            pass

    def _set_canvas(self, canvas: tk.Label, photo: ImageTk.PhotoImage):
        camera_canvases = (
            self.cam_canvas,
            self.guard_camera_main,
            self.guard_camera_preview,
        )
        if canvas in camera_canvases and not self._cam_running:
            return
        canvas.config(image=photo, text="")
        canvas._photo_ref = photo  # evitar recoleccion de basura
        if canvas is self.guard_camera_preview and not self.guard_camera_ready:
            self.guard_camera_ready = True

    # ── GESTION DE ESPACIOS ────────────────────
    def load_reference(self):
        p = filedialog.askopenfilename(
            filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not p:
            return
        self.reference = cv2.imread(p)
        if self.reference is None:
            messagebox.showerror("Error", "No se pudo abrir la foto.")
            return
        h, w = self.reference.shape[:2]
        self.config["reference_width"] = w
        self.config["reference_height"] = h
        self.config["reference_path"] = p
        self._auto_variant = 1
        self.config["spaces"] = []
        self.points = []
        self.space_canvas.delete("all")
        self.draw_reference()

    def draw_reference(self):
        if self.reference is None:
            return
        im = Image.fromarray(cv2.cvtColor(self.reference, cv2.COLOR_BGR2RGB))
        cw = max(600, self.space_canvas.winfo_width())
        ch = max(400, self.space_canvas.winfo_height())
        ow, oh = im.size
        im.thumbnail((cw - 20, ch - 20))
        dw, dh = im.size
        self.display_scale = dw / ow
        self.display_offset = ((cw - dw) // 2, (ch - dh) // 2)
        self.display_size = (dw, dh)
        self.reference_photo = ImageTk.PhotoImage(im)
        self.space_canvas.delete("all")
        self.space_canvas.create_image(
            *self.display_offset, image=self.reference_photo, anchor="nw"
        )

    def space_click(self, event):
        if self.reference is None:
            messagebox.showinfo(
                "Primero cargue una foto", "Vaya a Cargar foto referencia."
            )
            return
        ox, oy = self.display_offset
        dw, dh = self.display_size
        if not (ox <= event.x <= ox + dw and oy <= event.y <= oy + dh):
            return
        scale = self.display_scale
        h, w = self.reference.shape[:2]
        pt = (
            max(0, min(w - 1, int((event.x - ox) / scale))),
            max(0, min(h - 1, int((event.y - oy) / scale))),
        )
        self.points.append(pt)
        self.space_canvas.create_oval(
            event.x - 3,
            event.y - 3,
            event.x + 3,
            event.y + 3,
            fill="#f59e0b",
            outline="",
        )
        if len(self.points) == 4:
            sid = f"A{len(self.config['spaces']) + 1}"
            pts = self.points.copy()
            shown = [(int(ox + x * scale), int(oy + y * scale)) for x, y in pts]
            self.config["spaces"].append({"id": sid, "points": pts})
            self.space_canvas.create_polygon(shown, outline="#22c55e", width=2)
            self.space_canvas.create_text(
                shown[0][0] + 12,
                shown[0][1],
                text=sid,
                fill="#22c55e",
                font=("Segoe UI", 10, "bold"),
            )
            self.points = []

    def redraw_spaces(self):
        """Redibuja la foto de referencia con todos los espacios guardados en config."""
        self.draw_reference()
        if self.reference is None:
            return
        ox, oy = self.display_offset
        sc = self.display_scale
        for sp in self.config.get("spaces", []):
            shown = [(int(ox + x * sc), int(oy + y * sc)) for x, y in sp["points"]]
            self.space_canvas.create_polygon(
                shown, outline="#38bdf8", fill="", width=2
            )
            self.space_canvas.create_text(
                shown[0][0] + 12,
                shown[0][1] + 10,
                text=sp["id"],
                fill="#38bdf8",
                font=("Segoe UI", 10, "bold"),
            )

    def auto_detect_spaces(self):
        if self.reference is None:
            messagebox.showinfo(
                "Primero cargue una foto",
                "Use 'Cargar foto referencia' y luego vuelva a intentar.",
            )
            return
        # Cada vez que se presiona, alterna entre dos interpretaciones de las lineas
        self._auto_variant = 1 - getattr(self, "_auto_variant", 1)
        try:
            spaces = detect_parking_spaces(self.reference, self._auto_variant)
        except Exception as e:
            messagebox.showerror("Error", f"Fallo la deteccion automatica:\n{e}")
            return
        if len(spaces) < 2:
            messagebox.showinfo(
                "No se detectaron espacios",
                "No se encontraron lineas de parqueo claras en esta foto.\n\n"
                "Funciona mejor con vista desde arriba y lineas visibles. "
                "Marque los espacios a mano (4 clics por espacio).",
            )
            return
        self.config["spaces"] = spaces
        self.config["capacity"] = len(spaces)
        self.points = []
        self.redraw_spaces()
        messagebox.showinfo(
            "Espacios detectados",
            f"Se detectaron {len(spaces)} espacios. REVISELOS en pantalla.\n\n"
            "- Si salieron partidos por la mitad o de mas, presione de nuevo "
            "'Detectar espacios automaticamente' para probar la otra interpretacion.\n"
            "- Si sobra alguno use 'Deshacer ultimo'; si falta, marquelo a mano con 4 clics.\n"
            "Cuando este bien, presione 'Guardar espacios'.",
        )

    def undo_space(self):
        if self.config.get("spaces"):
            self.config["spaces"].pop()
            self.config["capacity"] = len(self.config["spaces"])
        self.points = []
        self.redraw_spaces()

    def capture_reference_from_camera(self):
        src = simpledialog.askstring(
            "Camara",
            "Indice de webcam (0) o URL de camara IP (rtsp://... / http://...):",
            initialvalue="0",
            parent=self.root,
        )
        if not src:
            return
        if self.config.get("spaces") and not messagebox.askyesno(
            "Reemplazar referencia",
            "Esto reemplaza la foto de referencia y borra los espacios marcados. ¿Continuar?",
        ):
            return
        cap = cv2.VideoCapture(int(src) if src.strip().isdigit() else src.strip())
        frame = None
        for _ in range(8):  # descartar los primeros cuadros (exposicion)
            ok, fr = cap.read()
            if ok:
                frame = fr
        cap.release()
        if frame is None:
            messagebox.showerror("Error", "No se pudo leer la camara.")
            return
        path = BASE / "data" / "reference_cam.jpg"
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), frame)
        self.reference = frame
        h, w = frame.shape[:2]
        self.config.update(
            {
                "reference_width": w,
                "reference_height": h,
                "reference_path": str(path),
                "spaces": [],
            }
        )
        self._auto_variant = 1
        self.points = []
        self.draw_reference()

    def save_spaces(self):
        if not self.config.get("spaces"):
            messagebox.showwarning(
                "Sin espacios", "Marque las 4 esquinas de los espacios."
            )
            return
        self.config["capacity"] = len(self.config["spaces"])
        self.save_config()
        self.refresh_map()
        messagebox.showinfo(
            "Guardado", f"Se guardaron {len(self.config['spaces'])} espacios."
        )

    def clear_spaces(self):
        self.config["spaces"] = []
        self.config["capacity"] = 0
        self.points = []
        self.space_canvas.delete("all")
        if self.reference is not None:
            self.draw_reference()

    # ── MAPA ───────────────────────────────────
    def _scroll_map(self, event):
        if not event.delta:
            return "break"
        units = -int(event.delta / 120)
        if not units:
            units = -1 if event.delta > 0 else 1
        self.map.yview_scroll(units, "units")
        return "break"

    def refresh_map(self, width=None, height=None):
        self.map.delete("all")
        spaces = self.config.get("spaces", [])
        cw = max(1, width or self.map.winfo_width())
        ch = max(1, height or self.map.winfo_height())
        if not spaces:
            self.map.configure(scrollregion=(0, 0, cw, ch))
            self.map.create_text(
                cw / 2,
                ch / 2,
                text="Configure espacios en la pestana ESPACIOS",
                fill="#64748b",
                font=("Segoe UI", 12),
            )
            return
        cols = min(len(spaces), max(1, (cw - 40) // 150))
        rows = int(np.ceil(len(spaces) / cols))
        cellw = max(1, (cw - 40) / cols)
        cellh = max(140, (ch - 40) / rows)
        content_height = max(ch, rows * cellh + 40)
        self.map.configure(scrollregion=(0, 0, cw, content_height))
        current_signature = self._space_config_signature()
        has_result = (
            self.last_result is not None
            and self.last_result.get("config_signature") == current_signature
        )
        if hasattr(self, "guard_state_label"):
            self.guard_state_label.config(
                text=(
                    f"ULTIMO ANALISIS: {self.last_result['timestamp']}"
                    if has_result
                    else "SIN ANALISIS PARA ESTA CONFIGURACION"
                )
            )
        occ = self.last_result["occupied"] if has_result else {}
        for i, sp in enumerate(spaces):
            row, col = divmod(i, cols)
            x1 = 20 + col * cellw
            y1 = 20 + row * cellh
            x2 = x1 + cellw - 10
            y2 = y1 + cellh - 10
            det = occ.get(sp["id"])
            color = ("#ef4444" if det else "#22c55e") if has_result else "#64748b"
            fill = ("#35191e" if det else "#12351f") if has_result else "#1e293b"
            self.map.create_rectangle(
                x1,
                y1,
                x2,
                y2,
                fill=fill,
                outline=color,
                width=3,
            )
            self.map.create_text(
                (x1 + x2) / 2,
                (y1 + y2) / 2 - 18,
                text=sp["id"],
                fill="white",
                font=("Segoe UI", 14, "bold"),
            )
            self.map.create_text(
                (x1 + x2) / 2,
                (y1 + y2) / 2 + 8,
                text=(
                    ("OCUPADO" if det else "LIBRE") if has_result else "SIN ANALISIS"
                ),
                fill=color,
                font=("Segoe UI", 10, "bold"),
            )
            if det:
                self.map.create_text(
                    (x1 + x2) / 2,
                    (y1 + y2) / 2 + 28,
                    text=f"{det.get('type','')} - {det.get('color','')}",
                    fill="#94a3b8",
                    font=("Segoe UI", 8),
                )

    # ── HISTORIAL ──────────────────────────────
    def read_history(self) -> list:
        hist = RESULTS / "history.json"
        if not hist.exists():
            return []
        data = json.loads(hist.read_text(encoding="utf-8"))
        required = {"timestamp", "file", "occupied", "available"}
        if not isinstance(data, list) or any(
            not isinstance(r, dict) or not required.issubset(r) for r in data
        ):
            raise ValueError("Formato de historial invalido.")
        return data

    def write_history(self, data: list):
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "history.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def history_output_path(self, record: dict) -> Path:
        return RESULTS / f"{Path(record['file']).stem}_analizada.jpg"

    def update_history_actions(self, event):
        self.delete_history_button.configure(
            state="normal" if event.widget.selection() else "disabled"
        )

    def delete_history_entry(self):
        selection = self.history.selection()
        if not selection:
            return
        try:
            data = self.read_history()
            index = int(selection[0])
            if index < 0 or index >= len(data):
                self.refresh_history()
                return
            record = data[index]
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            return
        if not messagebox.askyesno(
            "Eliminar", f"Eliminar el analisis de: {record['file']}?"
        ):
            return
        remaining = data[:index] + data[index + 1 :]
        self.write_history(remaining)
        out = self.history_output_path(record)
        if not any(
            Path(r["file"]).stem == Path(record["file"]).stem for r in remaining
        ):
            out.unlink(missing_ok=True)
        self.refresh_history()

    def clear_history(self):
        try:
            data = self.read_history()
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            return
        if not data:
            messagebox.showinfo("Historial", "El historial ya esta vacio.")
            return
        if not messagebox.askyesno(
            "Vaciar historial", f"Eliminar los {len(data)} registros?"
        ):
            return
        paths = {self.history_output_path(r) for r in data}
        self.write_history([])
        for p in paths:
            p.unlink(missing_ok=True)
        self.refresh_history()

    def refresh_history(self):
        if not hasattr(self, "history"):
            return
        for item in self.history.get_children():
            self.history.delete(item)
        try:
            data = self.read_history()
        except Exception:
            self.history_count.config(text="Error al leer historial")
            return
        self.history_count.config(text=f"{len(data)} analisis")
        for idx in range(len(data) - 1, max(-1, len(data) - 201), -1):
            r = data[idx]
            self.history.insert(
                "",
                "end",
                iid=str(idx),
                values=(r["timestamp"], r["file"], r["occupied"], r["available"]),
            )
        self.delete_history_button.configure(state="disabled")

    # ── GUARDAR RESULTADO ──────────────────────
    def save_result(self, r: dict):
        RESULTS.mkdir(exist_ok=True)
        stem = Path(r["path"]).stem
        cv2.imwrite(str(RESULTS / f"{stem}_analizada.jpg"), r["image"])
        hist = RESULTS / "history.json"
        data: list = []
        if hist.exists():
            try:
                data = json.loads(hist.read_text(encoding="utf-8"))
            except Exception:
                pass
        data.append(
            {
                "timestamp": r["timestamp"],
                "file": Path(r["path"]).name,
                "occupied": r["occupied_count"],
                "available": r["available_count"],
            }
        )
        hist.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        try:
            self._save_last_state(r)
        except (OSError, ValueError) as error:
            message = str(error)
            self.root.after(
                0,
                lambda m=message: messagebox.showerror(
                    "No se pudo guardar el ultimo estado",
                    m,
                    parent=self.root,
                ),
            )


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────
def main():
    RESULTS.mkdir(exist_ok=True)
    if not PIL_OK:
        import sys

        print("ERROR: Instala Pillow:  pip install Pillow", file=sys.stderr)
        sys.exit(1)
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
