# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/gui/viewport.py                         #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Thursday, 10 December 2026 10:25:04 PM     #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 07:57:53 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""Embedded Matplotlib 2D viewport and kinematic plotting panels for Tkinter."""

import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..constants import COMPONENT, DISTANCE_UNIT_VALUE, KINEMATICS_VALUE
from ..mechanism import Mechanism
from .state import EditorState


class MechanismViewport(ttk.Frame):
    """Tkinter frame hosting a Matplotlib canvas for mechanism editing and animation.

    Embeds a `FigureCanvasTkAgg` widget together with Matplotlib's interactive
    `NavigationToolbar2Tk` (pan/zoom/save). Supports both static editor previews
    and frame-by-frame playback of solved `Mechanism` histories.

    Attributes:
        figure (Figure): Underlying Matplotlib figure.
        ax (Axes): Primary 2D axes used for mechanism rendering.
        canvas (FigureCanvasTkAgg): Tk-Matplotlib bridge canvas.
        toolbar (NavigationToolbar2Tk): Interactive navigation toolbar.
        view_limits (tuple[float, float, float, float] | None): Optional fixed
            `(xmin, xmax, ymin, ymax)` axes bounds; `None` enables auto-scaling.
    """

    def __init__(self, master: tk.Misc):
        """Initialize the viewport frame, Matplotlib figure, canvas, and toolbar.

        Args:
            master (tk.Misc): Parent Tkinter container widget.
        """
        super().__init__(master)

        # Create an isolated Figure (avoiding pyplot global state management)
        self.figure = Figure(figsize=(7, 6), dpi=100)
        self.ax = self.figure.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(
            self.canvas,
            self,
            pack_toolbar=False,
        )

        self.toolbar.update()
        self.toolbar.pack(side=tk.TOP, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.view_limits: tuple[float, float, float, float] | None = None

    def set_view_limits(
        self, limits: tuple[float, float, float, float] | None
    ) -> None:
        """Set fixed `(xmin, xmax, ymin, ymax)` axes limits, or `None` for auto-scaling.

        Args:
            limits (tuple[float, float, float, float] | None): Explicit axis bounds
                in the mechanism's current distance unit, or `None` to autoscale.
        """
        self.view_limits = limits

    def fit_mechanism(self, mechanism: Mechanism) -> tuple[float, float, float, float]:
        """Compute and apply bounding-box limits covering all simulated positions.

        Aggregates all current point positions and recorded trajectory samples from
        `mechanism._history["p"]`, then adds a 25% span margin so the mechanism
        and its trajectories remain framed without camera jitter during playback.

        Args:
            mechanism (Mechanism): Solved or simulated mechanism instance.

        Returns:
            tuple[float, float, float, float]: Computed `(xmin, xmax, ymin, ymax)` bounds.
        """
        xs: list[float] = [pt.x for pt in mechanism.points]
        ys: list[float] = [pt.y for pt in mechanism.points]

        pos_hist = mechanism._history.get("p", {})
        for coords in pos_hist.values():
            for x, y in coords:
                xs.append(float(x))
                ys.append(float(y))

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        span = max(xmax - xmin, ymax - ymin, 1.0)
        pad = 0.25 * span
        limits = (xmin - pad, xmax + pad, ymin - pad, ymax + pad)
        self.view_limits = limits
        return limits

    def _configure_axes(self, title: str, distance_unit: DISTANCE_UNIT_VALUE) -> None:
        """Apply orthonormal 1:1 aspect ratio, grid, unit labels, and optional fixed bounds."""
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.grid(True, linestyle="--", alpha=0.4)
        self.ax.set_xlabel(f"X [{distance_unit}]")
        self.ax.set_ylabel(f"Y [{distance_unit}]")
        self.ax.set_title(title)
        if self.view_limits is not None:
            xmin, xmax, ymin, ymax = self.view_limits
            self.ax.set_xlim(xmin, xmax)
            self.ax.set_ylim(ymin, ymax)

    def draw_editor(
        self,
        state: EditorState,
        show_point_labels: bool = True,
        show_structure_labels: bool = True,
    ) -> None:
        """Render the current `EditorState` geometry prior to simulation.

        Draws segments, structures, ground hatching, joints, and points in layered
        z-order so unfinished mechanisms remain visually inspectable while editing.

        Args:
            state (EditorState): Current editor state snapshot.
            show_point_labels (bool, optional): Display point name annotations. Defaults to True.
            show_structure_labels (bool, optional): Display centroid badges for structures.
                Defaults to True.
        """
        self.ax.clear()
        for sg in state.segments:
            sg.draw(self.ax, color=sg.color)
        for st in state.structures:
            st.draw(self.ax, color=st.color)
            if show_structure_labels and st.name and len(st.points) > 0:
                gx = sum(p.x for p in st.points) / len(st.points)
                gy = sum(p.y for p in st.points) / len(st.points)
                self.ax.annotate(
                    st.name,
                    xy=(gx, gy),
                    xytext=(0, -12),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    fontstyle="italic",
                    color=st.color,
                    bbox={
                        "boxstyle": "round,pad=0.2",
                        "facecolor": "white",
                        "edgecolor": st.color,
                        "alpha": 0.85,
                    },
                    zorder=45,
                )
        if state.ground is not None:
            state.ground.draw(self.ax)
        for jt in state.joints:
            jt.draw(self.ax, state.joints_radius)
        for pt in state.points:
            self.ax.plot(pt.x, pt.y, "o", markersize=5, zorder=6)
            if show_point_labels:
                self.ax.annotate(
                    pt.name,
                    (pt.x, pt.y),
                    textcoords="offset points",
                    xytext=(6, 6),
                )

        self._configure_axes(state.name, state.distance_unit)
        self.canvas.draw_idle()


    def draw_frame(
        self,
        mechanism: Mechanism,
        frame_idx: int,
        show_point_labels: bool = True,
        show_structure_labels: bool = True,
        show_vectors: bool = False,
        vectors_value: str = "all",
        vectors_scales_v: float = 0.0,
        vectors_scales_a: float = 0.0,
    ) -> None:
        """Render a solved `Mechanism` at simulation frame `frame_idx`.

        Delegates geometry, trajectory, label, and vector rendering to
        `Mechanism.draw()`, then enforces the viewport's configured bounds.

        Args:
            mechanism (Mechanism): Simulated mechanism instance.
            frame_idx (int): Zero-based frame index into `mechanism._history`.
            show_point_labels (bool, optional): Display moving point labels. Defaults to True.
            show_structure_labels (bool, optional): Display structure labels. Defaults to True.
            show_vectors (bool, optional): Overlay velocity/acceleration arrows. Defaults to False.
            vectors_value (str, optional): Vector quantity (`"all"`, `"v"`, or `"a"`).
            vectors_scales_v (float, optional): Velocity arrow scale (`0.0` = auto).
            vectors_scales_a (float, optional): Acceleration arrow scale (`0.0` = auto).
        """
        labels_arg: list[object] | bool
        if show_point_labels and show_structure_labels:
            labels_arg = True
        elif not show_point_labels and not show_structure_labels:
            labels_arg = False
        else:
            labels_arg = [
                *(mechanism.moving_points if show_point_labels else ()),
                *(mechanism.structures if show_structure_labels else ()),
            ]

        self.ax.clear()
        mechanism.draw(
            self.ax,
            frame=frame_idx,
            show_labels=labels_arg,  # type: ignore[arg-type]
            show_trajectories=True,
            show_vectors=show_vectors,
            vectors_value=vectors_value,  # type: ignore[arg-type]
            vectors_scales_v=vectors_scales_v,
            vectors_scales_a=vectors_scales_a,
        )
        self._configure_axes(mechanism.name, mechanism.distance_unit)
        self.canvas.draw_idle()


class KinematicsPanel(ttk.Frame):
    """Embeddable panel displaying position, velocity, and acceleration plots for a point."""

    def __init__(self, master: tk.Misc, mechanism: Mechanism | None = None) -> None:
        super().__init__(master)
        self.mechanism: Mechanism | None = None
        self._points_by_name: dict[str, object] = {}

        ctrl = ttk.Frame(self, padding=(6, 4))
        ctrl.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl, text="Point:").pack(side=tk.LEFT)
        self.var_point = tk.StringVar()
        self.cb_point = ttk.Combobox(
            ctrl,
            textvariable=self.var_point,
            values=[],
            state="readonly",
            width=14,
        )
        self.cb_point.pack(side=tk.LEFT, padx=(4, 12))
        self.cb_point.bind("<<ComboboxSelected>>", lambda _e: self._plot())

        self._val_vars: dict[KINEMATICS_VALUE, tk.BooleanVar] = {
            "p": tk.BooleanVar(value=True),
            "v": tk.BooleanVar(value=True),
            "a": tk.BooleanVar(value=True),
        }
        for key, label in (("p", "Position"), ("v", "Velocity"), ("a", "Acceleration")):
            ttk.Checkbutton(
                ctrl, text=label, variable=self._val_vars[key], command=self._plot
            ).pack(side=tk.LEFT, padx=3)

        ttk.Separator(ctrl, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        self._comp_vars: dict[COMPONENT, tk.BooleanVar] = {
            "x": tk.BooleanVar(value=False),
            "y": tk.BooleanVar(value=False),
            "norm": tk.BooleanVar(value=True),
        }
        for comp in ("x", "y", "norm"):
            ttk.Checkbutton(
                ctrl, text=comp, variable=self._comp_vars[comp], command=self._plot
            ).pack(side=tk.LEFT, padx=3)

        self.figure = Figure(figsize=(7, 3.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.TOP, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        if mechanism is not None:
            self.set_mechanism(mechanism)
        else:
            self.clear()

    def set_mechanism(self, mechanism: Mechanism) -> None:
        """Bind a simulated `Mechanism` and refresh available points and plots.

        Prefers `mechanism.moving_points` for the selector so fixed ground points
        (with identically zero velocity and acceleration) do not clutter the list.

        Args:
            mechanism (Mechanism): Simulated mechanism containing history data.
        """
        self.mechanism = mechanism
        points = list(mechanism.moving_points) or list(mechanism.points)
        self._points_by_name = {pt.name: pt for pt in points}
        point_names = list(self._points_by_name.keys())
        self.cb_point["values"] = point_names
        if point_names:
            if self.var_point.get() not in self._points_by_name:
                self.var_point.set(point_names[0])
            self._plot()
        else:
            self.var_point.set("")
            self.clear()

    def clear(self) -> None:
        """Reset the panel when no simulation results are available."""
        self.mechanism = None
        self._points_by_name.clear()
        self.cb_point["values"] = []
        self.var_point.set("")
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(
            0.5,
            0.5,
            "Run Simulate to display kinematic graphs",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="gray",
        )
        ax.set_axis_off()
        self.canvas.draw_idle()

    def _plot(self) -> None:
        """Rebuild subplots and render selected kinematic quantities and components."""
        pt_name = self.var_point.get()
        if self.mechanism is None or pt_name not in self._points_by_name:
            return

        values: list[KINEMATICS_VALUE] = [
            k for k, var in self._val_vars.items() if var.get()
        ]
        components: list[COMPONENT] = [
            c for c, var in self._comp_vars.items() if var.get()
        ]
        if not values or not components:
            return

        self.figure.clear()
        axes = [
            self.figure.add_subplot(len(values), 1, i + 1)
            for i in range(len(values))
        ]
        try:
            self.mechanism.show_kinematics(
                self._points_by_name[pt_name],  # type: ignore[arg-type]
                axes=axes,
                value=values,
                component=components,
            )
            self.figure.tight_layout(rect=(0, 0, 1, 0.94))
        except Exception as exc:
            messagebox.showerror("Plot Error", str(exc), parent=self)
            return

        self.canvas.draw_idle()


class KinematicsWindow(tk.Toplevel):
    """Popup window wrapping `KinematicsPanel` for detached inspection."""

    def __init__(self, master: tk.Misc, mechanism: Mechanism) -> None:
        super().__init__(master)
        self.title(f"Kinematic Graphs - {mechanism.name}")
        self.geometry("860x680")
        self.panel = KinematicsPanel(self, mechanism=mechanism)
        self.panel.pack(fill=tk.BOTH, expand=True)


