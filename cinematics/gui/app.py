# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/gui/app.py                              #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Monday, 14 December 2026 06:25:50 PM       #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 07:57:45 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""Main Tkinter application window coordinating state, panels, and viewport."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import get_args

from ..constants import DISTANCE_UNIT_VALUE, Colors, JointName, MotorName
from ..mechanism import Mechanism
from .panels import (
    GroundPanel,
    JointsPanel,
    MotorsPanel,
    PlaybackBar,
    PointsPanel,
    SegmentsPanel,
    StructuresPanel,
)
from .state import EditorState
from .viewport import KinematicsPanel, KinematicsWindow, MechanismViewport


class MechanismGUI:
    """Interactive desktop GUI for building, loading, and animating 2D mechanisms.

    Coordinates four layers:
    - `EditorState`: pure-Python draft model and reference integrity checks.
    - Sidebar panels (`PointsPanel`, `SegmentsPanel`, ..., `MotorsPanel`): forms
      emitting user intents via callbacks without touching `Mechanism` directly.
    - `MechanismViewport` & `KinematicsPanel`: embedded Matplotlib views inside
      a two-tab `ttk.Notebook`.
    - Event-driven animation loop scheduled via `root.after(...)` to keep Tk
      responsive for Pause, Reset, and timeline scrubbing.
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Cinematics Studio")
        self.root.geometry("1280x780")

        self.state = EditorState()
        self.mechanism: Mechanism | None = None
        self.is_simulated: bool = False
        self.total_frames: int = 0
        self.current_frame: int = 0

        self._is_playing: bool = False
        self._after_id: str | None = None
        self._suppress_slider: bool = False
        self.view_mode: str = "fit"
        self.scale_v: float = 0.5
        self.scale_a: float = 0.5
        self.show_point_labels: bool = True
        self.show_structure_labels: bool = True
        self.stop_on_block: bool = True

        self._build_menu()
        self._build_layout()
        self._refresh_all()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Control-o>", lambda _e: self._on_load_json())
        self.root.bind("<Control-s>", lambda _e: self._on_save_json())

    # ------------------------------------------------------------------
    # Menu & layout construction
    # ------------------------------------------------------------------

    def _build_menu(self) -> None:
        """Build the top menu bar (File, Mechanism, Simulation) and example loader."""
        menubar = tk.Menu(self.root)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open JSON...", accelerator="Ctrl+O", command=self._on_load_json)
        file_menu.add_command(label="Save JSON...", accelerator="Ctrl+S", command=self._on_save_json)
        file_menu.add_separator()
        file_menu.add_command(label="Export CSV...", command=self._on_export_csv)
        file_menu.add_separator()

        examples_menu = tk.Menu(file_menu, tearoff=0)
        examples_dir = Path(__file__).resolve().parents[2] / "data" / "mechanism"
        example_files = sorted(examples_dir.glob("*.json")) if examples_dir.is_dir() else []
        if example_files:
            for path in example_files:
                examples_menu.add_command(
                    label=path.stem,
                    command=lambda p=path: self._load_json_path(p),
                )
        else:
            examples_menu.add_command(label="(No examples found)", state=tk.DISABLED)
        file_menu.add_cascade(label="Load Example", menu=examples_menu)

        file_menu.add_command(label="Clear", command=self._on_clear)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)
        menubar.add_cascade(label="File", menu=file_menu)

        sim_menu = tk.Menu(menubar, tearoff=0)
        sim_menu.add_command(label="Simulate", command=self._on_simulate)
        sim_menu.add_command(label="Play", command=self._on_play)
        sim_menu.add_command(label="Pause", command=self._stop_loop)
        sim_menu.add_command(label="Reset", command=self._on_reset)
        sim_menu.add_separator()
        sim_menu.add_command(label="Kinematic Graphs...", command=self._on_show_kinematics)
        menubar.add_cascade(label="Simulation", menu=sim_menu)

        mech_menu = tk.Menu(menubar, tearoff=0)
        mech_menu.add_command(label="Mechanism Options...", command=self._on_edit_parameters)
        sim_menu.add_command(label="Display Options...", command=self._on_display_options)
        menubar.add_cascade(label="Options", menu=mech_menu)

        self.root.config(menu=menubar)

    def _build_layout(self) -> None:
        """Construct the bottom status bar, left editor notebook, and right view notebook."""
        # Pack status_bar first with side=BOTTOM so it stays pinned when the window resizes
        status_bar = ttk.Frame(self.root, padding=(10, 4))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        self.var_status = tk.StringVar(value="Ready")
        ttk.Label(status_bar, textvariable=self.var_status).pack(side=tk.LEFT)
        self.var_mobility = tk.StringVar(value="State: INCOMPLETE")
        self.lbl_mobility = ttk.Label(
            status_bar,
            textvariable=self.var_mobility,
            font=("TkDefaultFont", 9, "bold"),
        )
        self.lbl_mobility.pack(side=tk.LEFT, padx=(16, 0))
        self.progress = ttk.Progressbar(
            status_bar, orient=tk.HORIZONTAL, mode="determinate", length=240
        )
        self.progress.pack(side=tk.RIGHT)

        left_frame = ttk.Frame(self.root, width=360, padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.Y)
        left_frame.pack_propagate(False)

        self.notebook = ttk.Notebook(left_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.points_panel = PointsPanel(
            self.notebook,
            on_add_point=self._on_add_point,
            on_delete_point=self._on_delete_point,
        )
        self.notebook.add(self.points_panel, text="Points")

        self.segments_panel = SegmentsPanel(
            self.notebook,
            on_add_segment=self._on_add_segment,
            on_delete_segment=self._on_delete_segment,
        )
        self.notebook.add(self.segments_panel, text="Segments")

        self.structures_panel = StructuresPanel(
            self.notebook,
            on_add_structure=self._on_add_structure,
            on_delete_structure=self._on_delete_structure,
        )
        self.notebook.add(self.structures_panel, text="Structures")

        self.ground_panel = GroundPanel(
            self.notebook,
            on_set_ground=self._on_set_ground,
        )
        self.notebook.add(self.ground_panel, text="Ground")

        self.joints_panel = JointsPanel(
            self.notebook,
            on_add_joint=self._on_add_joint,
            on_delete_joint=self._on_delete_joint,
        )
        self.notebook.add(self.joints_panel, text="Joints")

        self.motors_panel = MotorsPanel(
            self.notebook,
            on_add_motor=self._on_add_motor,
            on_delete_motor=self._on_delete_motor,
        )
        self.notebook.add(self.motors_panel, text="Motors")

        right_frame = ttk.Frame(self.root, padding=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.playback_bar = PlaybackBar(
            right_frame,
            on_simulate=self._on_simulate,
            on_play=self._on_play,
            on_pause=self._stop_loop,
            on_reset=self._on_reset,
            on_clear=self._on_clear,
            on_slider_move=self._on_slider_move,
            on_display_change=self._on_display_change,
            on_display_options=self._on_display_options,
        )
        self.playback_bar.pack(fill=tk.X, pady=(0, 8))

        self.view_notebook = ttk.Notebook(right_frame)
        self.view_notebook.pack(fill=tk.BOTH, expand=True)

        self.viewport = MechanismViewport(self.view_notebook)
        self.kinematics_panel = KinematicsPanel(self.view_notebook)
        self.view_notebook.add(self.viewport, text="Mechanism")
        self.view_notebook.add(self.kinematics_panel, text="Kinematics")

    # ------------------------------------------------------------------
    # State synchronization & editor callbacks
    # ------------------------------------------------------------------

    def _invalidate_simulation(self) -> None:
        """Stop playback and discard cached simulation results after any model edit."""
        self._stop_loop()
        self.mechanism = None
        self.is_simulated = False
        self.total_frames = 0
        self.current_frame = 0
        self.playback_bar.set_frame_range(0)
        self.kinematics_panel.clear()
        self.progress["value"] = 0
        self.var_status.set("Ready")
        if self.view_mode == "fit":
            self.viewport.set_view_limits(None)

    def _refresh_all(self) -> None:
        """Synchronize all editor tabs, mobility status badge, and editor viewport."""
        self.points_panel.refresh(self.state)
        self.segments_panel.refresh(self.state)
        self.structures_panel.refresh(self.state)
        self.ground_panel.refresh(self.state)
        self.joints_panel.refresh(self.state)
        self.motors_panel.refresh(self.state)

        mobility = self.state.mobility_label()
        color_map = {
            "ISOSTATIC": "forestgreen",
            "HYPOSTATIC": "darkorange",
            "HYPERSTATIC": "crimson",
            "INVALID": "crimson",
            "INCOMPLETE": "gray",
        }
        self.var_mobility.set(f"State: {mobility}")
        self.lbl_mobility.configure(foreground=color_map.get(mobility, "black"))

        self.viewport.draw_editor(
            self.state,
            show_point_labels=self.show_point_labels,
            show_structure_labels=self.show_structure_labels,
        )

    def _on_add_point(self, name: str, raw_x: str, raw_y: str) -> None:
        try:
            x = float(raw_x)
            y = float(raw_y)
            self.state.add_point(x, y, name=name or None)
        except (TypeError, ValueError) as exc:
            messagebox.showerror("Invalid Point", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_delete_point(self, index: int) -> None:
        point = self.state.points[index]
        try:
            self.state.del_point(point)
        except (TypeError, ValueError) as exc:
            messagebox.showwarning("Cannot Delete Point", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_add_segment(self, idx_p1: int, idx_p2: int, color_name: str) -> None:
        try:
            if idx_p1 < 0 or idx_p2 < 0:
                raise ValueError("Select two points first.")
            pt1 = self.state.points[idx_p1]
            pt2 = self.state.points[idx_p2]
            self.state.add_segment(pt1, pt2, color=Colors(color_name))
        except Exception as exc:
            messagebox.showerror("Invalid Segment", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_delete_segment(self, index: int) -> None:
        seg = self.state.segments[index]
        try:
            self.state.del_segment(seg)
        except Exception as exc:
            messagebox.showwarning("Cannot Delete Segment", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_add_structure(
        self, name: str, seg_indices: list[int], color_name: str
    ) -> None:
        try:
            if not seg_indices:
                raise ValueError("Select at least one segment.")
            segs = [self.state.segments[i] for i in seg_indices]
            self.state.add_structure(
                *segs, name=name or None, color=Colors(color_name)
            )
        except Exception as exc:
            messagebox.showerror("Invalid Structure", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_delete_structure(self, index: int) -> None:
        st = self.state.structures[index]
        try:
            self.state.del_structure(st)
        except Exception as exc:
            messagebox.showwarning("Cannot Delete Structure", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_set_ground(
        self, idx_st: int, idx_pt: int, orientation: str, invert: bool
    ) -> None:
        try:
            if idx_st < 0:
                raise ValueError("Select a structure first.")
            st = self.state.structures[idx_st]
            pt = self.state.points[idx_pt] if idx_pt >= 0 else None
            self.state.set_ground(st, pt=pt, orientation=orientation, invert=invert)
        except Exception as exc:
            messagebox.showerror("Ground Error", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_add_joint(
        self,
        jt_type: str,
        idx_st1: int,
        idx_st2: int,
        idx_pt1: int,
        idx_pt2: int,
        idx_seg: int,
    ) -> None:
        try:
            if idx_st1 < 0 or idx_st2 < 0 or idx_pt1 < 0:
                raise ValueError("Select both structures and a point.")
            st1 = self.state.structures[idx_st1]
            st2 = self.state.structures[idx_st2]
            pt1 = self.state.points[idx_pt1]

            if jt_type in {JointName.PRISMATIC.value, JointName.PIN_SLOT.value}:
                if idx_seg < 0:
                    raise ValueError("Select a guide segment.")
                seg = self.state.segments[idx_seg]
                self.state.add_joint(jt_type, st1, st2, seg, pt1)
            else:
                if idx_pt2 > 0:
                    pt2 = self.state.points[idx_pt2 - 1]
                    self.state.add_joint(jt_type, st1, st2, pt1, pt2)
                else:
                    self.state.add_joint(jt_type, st1, st2, pt1)
        except Exception as exc:
            messagebox.showerror("Invalid Joint", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_delete_joint(self, index: int) -> None:
        jt = self.state.joints[index]
        try:
            self.state.del_joint(jt)
        except Exception as exc:
            messagebox.showwarning("Cannot Delete Joint", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_add_motor(
        self,
        mt_type: str,
        idx_seg: int,
        idx_p1: int,
        idx_p2: int,
        raw_velocity: str,
    ) -> None:
        try:
            velocity = float(raw_velocity)
            if mt_type == MotorName.ROTARY.value:
                if idx_seg < 0:
                    raise ValueError("Select a segment first.")
                seg = self.state.segments[idx_seg]
                self.state.add_motor(mt_type, seg, angular_velocity=velocity)
            else:
                if idx_p1 < 0 or idx_p2 < 0:
                    raise ValueError("Select two points first.")
                pt1 = self.state.points[idx_p1]
                pt2 = self.state.points[idx_p2]
                self.state.add_motor(mt_type, pt1, pt2, linear_velocity=velocity)
        except Exception as exc:
            messagebox.showerror("Invalid Motor", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    def _on_delete_motor(self, index: int) -> None:
        mt = self.state.motors[index]
        try:
            self.state.del_motor(mt)
        except Exception as exc:
            messagebox.showwarning("Cannot Delete Motor", str(exc))
            return

        self._invalidate_simulation()
        self._refresh_all()

    # ------------------------------------------------------------------
    # File I/O, dialogs & simulation playback loop
    # ------------------------------------------------------------------

    def _on_clear(self) -> None:
        self._invalidate_simulation()
        self.state.clear_mechanism()
        self._refresh_all()

    def _on_save_json(self) -> None:
        try:
            mech = self.state.build_mechanism()
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))
            return

        file_path = filedialog.asksaveasfilename(
            title="Save Mechanism JSON",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not file_path:
            return
        try:
            mech.to_json(Path(file_path))
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))

    def _on_edit_parameters(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("Mechanism Parameters")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(False, False)

        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)

        var_name = tk.StringVar(value=self.state.name)
        var_radius = tk.StringVar(value=str(self.state.joints_radius))
        var_tol = tk.StringVar(value=f"{self.state.tolerance:.1e}")
        var_unit = tk.StringVar(value=self.state.distance_unit)

        ttk.Label(frame, text="Name:").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(frame, textvariable=var_name, width=22).grid(row=0, column=1, sticky="ew", padx=6)

        ttk.Label(frame, text="Joint Radius:").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(frame, textvariable=var_radius, width=22).grid(row=1, column=1, sticky="ew", padx=6)

        ttk.Label(frame, text="Tolerance:").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Entry(frame, textvariable=var_tol, width=22).grid(row=2, column=1, sticky="ew", padx=6)

        ttk.Label(frame, text="Distance Unit:").grid(row=3, column=0, sticky="w", pady=3)
        ttk.Combobox(
            frame,
            textvariable=var_unit,
            values=list(get_args(DISTANCE_UNIT_VALUE)),
            state="readonly",
            width=19,
        ).grid(row=3, column=1, sticky="ew", padx=6)

        def _apply() -> None:
            try:
                new_name = var_name.get().strip()
                if not new_name:
                    raise ValueError("Mechanism name cannot be empty.")
                radius = float(var_radius.get())
                tol = float(var_tol.get())
                if radius <= 0 or tol <= 0:
                    raise ValueError("Joint radius and tolerance must be positive.")
                self.state.name = new_name
                self.state.set_joints_radius(radius)
                self.state.set_tolerance(tol)
                self.state.set_distance_unit(var_unit.get())  # type: ignore[arg-type]
            except Exception as exc:
                messagebox.showerror("Invalid Parameters", str(exc), parent=dialog)
                return

            self._invalidate_simulation()
            self._refresh_all()
            dialog.destroy()

        btn_row = ttk.Frame(frame)
        btn_row.grid(row=4, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(btn_row, text="Cancel", command=dialog.destroy).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="Apply", command=_apply).pack(side=tk.LEFT)

    def _on_export_csv(self) -> None:
        if not self._ensure_simulated() or self.mechanism is None:
            return

        file_path = filedialog.asksaveasfilename(
            title="Export Simulation Points to CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not file_path:
            return
        try:
            self.mechanism.simulate_to_csv(
                Path(file_path),
                points=True,
                joints=False,
                motors=False,
            )
            messagebox.showinfo("Export Complete", f"Points exported to:\n{file_path}")
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc))

    def _on_show_kinematics(self) -> None:
        if not self._ensure_simulated() or self.mechanism is None:
            return
        KinematicsWindow(self.root, self.mechanism)

    def _on_close(self) -> None:
        self._stop_loop()
        self.root.destroy()

    def _on_load_json(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Open Mechanism JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not file_path:
            return
        self._load_json_path(Path(file_path))

    def _load_json_path(self, path: Path) -> None:
        try:
            mech = Mechanism.from_json(path)
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))
            return

        self._invalidate_simulation()
        self.state.load_mechanism(mech)
        self._refresh_all()

    def _ensure_simulated(self) -> bool:
        """Run the kinematic simulation if not yet cached, updating the progress bar live.

        Returns:
            bool: `True` if at least one simulated frame is available, `False` on error.
        """
        if self.is_simulated and self.mechanism is not None:
            return True

        try:
            dt = float(self.playback_bar.var_dt.get())
            frames = int(self.playback_bar.var_frames.get())
            if dt <= 0 or frames <= 0:
                raise ValueError("dt and frames must be positive.")
            mech = self.state.build_mechanism()
            mech._stop_on_block = self.stop_on_block
            mech._init_history()
            mech.X = None
            mech._update_positions(mech.X0)
            for motor in mech.motors:
                motor.reset()

            # Step manually rather than calling mech.simulate() so the Tk progress bar updates live
            self.progress.configure(maximum=frames, value=0)
            for step in range(frames):
                mech._step_simulate(step, dt)
                self.progress["value"] = step + 1
                self.var_status.set(f"Simulating... {step + 1}/{frames}")
                self.root.update_idletasks()

            mech._is_simulated = True
            mech._simulate_params = (dt, frames, self.stop_on_block)
            history = mech._history
        except Exception as exc:
            self.progress["value"] = 0
            self.var_status.set("Simulation failed")
            messagebox.showerror("Simulation Error", str(exc))
            return False

        self.mechanism = mech
        self.total_frames = len(history["t"])
        self.current_frame = 0
        self.is_simulated = self.total_frames > 0
        self.playback_bar.set_frame_range(self.total_frames)
        self.var_status.set(f"Simulation complete ({self.total_frames} frames)")
        if self.is_simulated:
            if self.view_mode == "fit":
                self.viewport.fit_mechanism(mech)
            self.kinematics_panel.set_mechanism(mech)
        return self.is_simulated

    def _on_simulate(self) -> None:
        self._stop_loop()
        self.is_simulated = False
        if self._ensure_simulated() and self.mechanism is not None:
            self._render_frame(0)

    def _on_play(self) -> None:
        if self._is_playing:
            return
        if not self._ensure_simulated():
            return
        self._is_playing = True
        self._tick()

    def _tick(self) -> None:
        """Advance playback by one frame and schedule the next tick (~30 FPS via `after`)."""
        if not self._is_playing or self.mechanism is None or self.total_frames == 0:
            return
        self.current_frame = (self.current_frame + 1) % self.total_frames
        self._render_frame(self.current_frame)
        self._after_id = self.root.after(33, self._tick)

    def _stop_loop(self) -> None:
        """Cancel any scheduled `root.after` animation callback and pause playback."""
        self._is_playing = False
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

    def _on_reset(self) -> None:
        self._stop_loop()
        self.state.reset_mechanism()
        if self.is_simulated and self.total_frames > 0:
            self.current_frame = 0
            self._render_frame(0)
        else:
            self.viewport.draw_editor(
                self.state,
                show_point_labels=self.show_point_labels,
                show_structure_labels=self.show_structure_labels,
            )

    def _on_slider_move(self, raw_value: str) -> None:
        if self._suppress_slider or not self.is_simulated or self.total_frames == 0:
            return
        frame_idx = max(0, min(int(float(raw_value)), self.total_frames - 1))
        self.current_frame = frame_idx
        self._render_frame(frame_idx)

    def _on_display_options(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("Display Options")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(False, False)

        container = ttk.Frame(dialog, padding=12)
        container.pack(fill=tk.BOTH, expand=True)

        # --- View bounds ---
        view_box = ttk.LabelFrame(container, text="Viewport Bounds", padding=8)
        view_box.pack(fill=tk.X, pady=(0, 8))

        current_limits = self.viewport.view_limits
        var_view_mode = tk.StringVar(value=self.view_mode)
        var_xmin = tk.StringVar(
            value=f"{current_limits[0]:.2f}" if current_limits else "-5.0"
        )
        var_xmax = tk.StringVar(
            value=f"{current_limits[1]:.2f}" if current_limits else "5.0"
        )
        var_ymin = tk.StringVar(
            value=f"{current_limits[2]:.2f}" if current_limits else "-5.0"
        )
        var_ymax = tk.StringVar(
            value=f"{current_limits[3]:.2f}" if current_limits else "5.0"
        )

        bounds_entries: list[ttk.Entry] = []

        def _toggle_bounds() -> None:
            state = "normal" if var_view_mode.get() == "custom" else "disabled"
            for ent in bounds_entries:
                ent.configure(state=state)

        ttk.Radiobutton(
            view_box, text="Auto", variable=var_view_mode, value="auto", command=_toggle_bounds
        ).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(
            view_box,
            text="Fit Simulation",
            variable=var_view_mode,
            value="fit",
            command=_toggle_bounds,
        ).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Radiobutton(
            view_box,
            text="Custom",
            variable=var_view_mode,
            value="custom",
            command=_toggle_bounds,
        ).grid(row=0, column=2, sticky="w")

        for idx, (lbl, var) in enumerate(
            (("X min:", var_xmin), ("X max:", var_xmax), ("Y min:", var_ymin), ("Y max:", var_ymax))
        ):
            r = 1 + idx // 2
            c = (idx % 2) * 2
            ttk.Label(view_box, text=lbl).grid(row=r, column=c, sticky="w", pady=3)
            ent = ttk.Entry(view_box, textvariable=var, width=8)
            ent.grid(row=r, column=c + 1, sticky="ew", padx=(4, 8), pady=3)
            bounds_entries.append(ent)

        _toggle_bounds()

        # --- Vector scales ---
        vec_box = ttk.LabelFrame(container, text="Vector Scales (0 = Auto)", padding=8)
        vec_box.pack(fill=tk.X, pady=(0, 8))

        is_custom_vec = self.scale_v > 0.0 or self.scale_a > 0.0
        var_vec_mode = tk.StringVar(value="custom" if is_custom_vec else "auto")
        var_sv = tk.StringVar(value=str(self.scale_v if self.scale_v > 0 else 0.5))
        var_sa = tk.StringVar(value=str(self.scale_a if self.scale_a > 0 else 0.2))

        vec_entries: list[ttk.Entry] = []

        def _toggle_vec() -> None:
            state = "normal" if var_vec_mode.get() == "custom" else "disabled"
            for ent in vec_entries:
                ent.configure(state=state)

        ttk.Radiobutton(
            vec_box, text="Auto (fit to mechanism)", variable=var_vec_mode, value="auto", command=_toggle_vec
        ).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(
            vec_box, text="Custom", variable=var_vec_mode, value="custom", command=_toggle_vec
        ).grid(row=0, column=2, columnspan=2, sticky="w")

        ttk.Label(vec_box, text="Scale V:").grid(row=1, column=0, sticky="w", pady=3)
        ent_sv = ttk.Entry(vec_box, textvariable=var_sv, width=8)
        ent_sv.grid(row=1, column=1, padx=(4, 10), pady=3)
        ttk.Label(vec_box, text="Scale A:").grid(row=1, column=2, sticky="w", pady=3)
        ent_sa = ttk.Entry(vec_box, textvariable=var_sa, width=8)
        ent_sa.grid(row=1, column=3, padx=4, pady=3)
        vec_entries.extend([ent_sv, ent_sa])

        _toggle_vec()

        # --- General & Simulation options ---
        opts_box = ttk.LabelFrame(container, text="Display & Simulation", padding=8)
        opts_box.pack(fill=tk.X, pady=(0, 8))

        var_show_pt_labels = tk.BooleanVar(value=self.show_point_labels)
        var_show_st_labels = tk.BooleanVar(value=self.show_structure_labels)
        var_stop_block = tk.BooleanVar(value=self.stop_on_block)

        ttk.Checkbutton(
            opts_box, text="Show point labels", variable=var_show_pt_labels
        ).pack(anchor="w", pady=2)
        ttk.Checkbutton(
            opts_box, text="Show structure labels", variable=var_show_st_labels
        ).pack(anchor="w", pady=2)
        ttk.Checkbutton(
            opts_box,
            text="Stop simulation if mechanism locks (block)",
            variable=var_stop_block,
        ).pack(anchor="w", pady=2)

        def _apply() -> None:
            new_stop_on_block = var_stop_block.get()
            stop_changed = new_stop_on_block != self.stop_on_block
            try:
                mode = var_view_mode.get()
                self.view_mode = mode
                if mode == "auto":
                    self.viewport.set_view_limits(None)
                elif mode == "fit":
                    if self.mechanism is None:
                        raise ValueError("Run a simulation first to fit the full motion.")
                    self.viewport.fit_mechanism(self.mechanism)
                else:
                    xmin = float(var_xmin.get())
                    xmax = float(var_xmax.get())
                    ymin = float(var_ymin.get())
                    ymax = float(var_ymax.get())
                    if xmin >= xmax or ymin >= ymax:
                        raise ValueError("Min bounds must be strictly less than max bounds.")
                    self.viewport.set_view_limits((xmin, xmax, ymin, ymax))

                if var_vec_mode.get() == "auto":
                    self.scale_v = 0.0
                    self.scale_a = 0.0
                else:
                    sv = float(var_sv.get())
                    sa = float(var_sa.get())
                    if sv < 0 or sa < 0:
                        raise ValueError("Vector scales must be non-negative.")
                    self.scale_v = sv
                    self.scale_a = sa

                self.show_point_labels = var_show_pt_labels.get()
                self.show_structure_labels = var_show_st_labels.get()
                self.stop_on_block = new_stop_on_block
            except Exception as exc:
                messagebox.showerror("Invalid Display Options", str(exc), parent=dialog)
                return

            if stop_changed:
                self._invalidate_simulation()
                self.viewport.draw_editor(
                    self.state,
                    show_point_labels=self.show_point_labels,
                    show_structure_labels=self.show_structure_labels,
                )
            elif self.is_simulated and self.mechanism is not None:
                self._render_frame(self.current_frame)
            else:
                self.viewport.draw_editor(
                    self.state,
                    show_point_labels=self.show_point_labels,
                    show_structure_labels=self.show_structure_labels,
                )
            dialog.destroy()

        btn_row = ttk.Frame(container)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Apply", command=_apply).pack(side=tk.RIGHT)
        ttk.Button(btn_row, text="Cancel", command=dialog.destroy).pack(side=tk.RIGHT, padx=(0, 6))

    def _on_display_change(self) -> None:
        if self.is_simulated and self.mechanism is not None:
            self._render_frame(self.current_frame)

    def _render_frame(self, frame_idx: int) -> None:
        if self.mechanism is None:
            return
        # Guard against re-entrant <<Scale>> callbacks triggered by slider.set()
        self._suppress_slider = True
        try:
            self.playback_bar.set_current_frame(frame_idx, self.total_frames)
        finally:
            self._suppress_slider = False
        self.viewport.draw_frame(
            self.mechanism,
            frame_idx,
            show_point_labels=self.show_point_labels,
            show_structure_labels=self.show_structure_labels,
            show_vectors=self.playback_bar.var_show_vectors.get(),
            vectors_value=self.playback_bar.var_vectors_value.get(),
            vectors_scales_v=self.scale_v,
            vectors_scales_a=self.scale_a,
        )


def launch_gui() -> None:
    """Create the root Tk window and run the `MechanismGUI` event loop."""
    root = tk.Tk()
    MechanismGUI(root)
    root.mainloop()
