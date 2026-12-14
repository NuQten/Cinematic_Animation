# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/gui/panels.py                           #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Monday, 14 December 2026 04:27:12 PM       #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 07:57:46 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""Reusable Tkinter sidebar and playback panels for the Cinematics GUI."""

from __future__ import annotations

from collections.abc import Callable
import tkinter as tk
import tkinter.ttk as ttk

from ..constants import Colors, JointName, MotorName
from .state import EditorState

PALETTE_COLORS: list[str] = [
    Colors.BLACK.value,
    Colors.ROYALBLUE.value,
    Colors.CRIMSON.value,
    Colors.FORESTGREEN.value,
    Colors.DARKORANGE.value,
    Colors.PURPLE.value,
    Colors.TEAL.value,
    Colors.GOLD.value,
    Colors.GRAY.value,
]


class PlaybackBar(ttk.LabelFrame):
    """Top control bar for simulation parameters, playback, vector toggles, and scrubbing.

    Exposes Tkinter reactive variables (`var_dt`, `var_frames`, `var_show_vectors`,
    `var_vectors_value`) that the main controller reads when launching or rendering
    a simulation, while delegating every user action via injected callbacks.
    """

    def __init__(
        self,
        master: tk.Misc,
        on_simulate,
        on_play,
        on_pause,
        on_reset,
        on_clear,
        on_slider_move,
        on_display_change=None,
        on_display_options=None,
    ) -> None: 

        super().__init__(master, text="Simulation & Playback", padding=8)

        self.var_dt = tk.StringVar(value="0.05")
        self.var_frames = tk.StringVar(value="200")
        self.var_frame_label = tk.StringVar(value="0 / 0")
        self.var_show_vectors = tk.BooleanVar(value=False)
        self.var_vectors_value = tk.StringVar(value="all")
        self._on_slider_move = on_slider_move

        top_row = ttk.Frame(self)
        top_row.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(top_row, text="dt [s]:").pack(side=tk.LEFT)
        ttk.Entry(top_row, textvariable=self.var_dt, width=6).pack(side=tk.LEFT, padx=(4, 10))

        ttk.Label(top_row, text="Frames:").pack(side=tk.LEFT)
        ttk.Entry(top_row, textvariable=self.var_frames, width=6).pack(side=tk.LEFT, padx=(4, 10))

        ttk.Button(top_row, text="Simulate", command=on_simulate).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_row, text="Play", command=on_play).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_row, text="Pause", command=on_pause).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_row, text="Reset", command=on_reset).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_row, text="Clear", command=on_clear).pack(side=tk.LEFT, padx=2)

        ttk.Separator(top_row, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Checkbutton(
            top_row,
            text="Vectors",
            variable=self.var_show_vectors,
            command=on_display_change,
        ).pack(side=tk.LEFT, padx=(0, 4))
        cb_vec = ttk.Combobox(
            top_row,
            textvariable=self.var_vectors_value,
            values=["all", "v", "a"],
            state="readonly",
            width=5,
        )
        cb_vec.pack(side=tk.LEFT)
        if on_display_change is not None:
            cb_vec.bind("<<ComboboxSelected>>", lambda _e: on_display_change())
        if on_display_options is not None:
            ttk.Button(top_row, text="Options...", command=on_display_options).pack(
                side=tk.LEFT, padx=(6, 0)
            )

        # Bottom row: timeline scrubber and frame counter
        slider_row = ttk.Frame(self)
        slider_row.pack(fill=tk.X)

        self.slider = ttk.Scale(
            slider_row,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            command=self._on_slider_move,
        )
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        ttk.Label(slider_row, textvariable=self.var_frame_label, width=12).pack(side=tk.RIGHT)

    def set_frame_range(self, total_frames: int) -> None:
        """Update slider bounds after a simulation completes."""
        max_idx = max(total_frames - 1, 0)
        self.slider.configure(from_=0, to=max_idx)
        self.set_current_frame(0, total_frames)

    def set_current_frame(self, frame_idx: int, total_frames: int) -> None:
        """Update slider position and the `frame / max` counter label."""
        self.var_frame_label.set(f"{frame_idx} / {max(total_frames - 1, 0)}")
        self.slider.set(frame_idx)


class PointsPanel(ttk.Frame):
    """Sidebar tab for creating, listing, and deleting `Point2D` instances."""

    def __init__(
        self,
        master: tk.Misc,
        on_add_point: Callable[[str, str, str], None],
        on_delete_point: Callable[[int], None],
    ) -> None:
        super().__init__(master, padding=8)
        self._on_add_point = on_add_point
        self._on_delete_point = on_delete_point

        self.var_name = tk.StringVar()
        self.var_x = tk.StringVar(value="0.0")
        self.var_y = tk.StringVar(value="0.0")

        self._build()

    def _build(self) -> None:
        form = ttk.LabelFrame(self, text="Add Point", padding=8)
        form.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(form, text="Name (optional):").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_name).grid(row=0, column=1, sticky="ew", padx=4)

        ttk.Label(form, text="X:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_x).grid(row=1, column=1, sticky="ew", padx=4)

        ttk.Label(form, text="Y:").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_y).grid(row=2, column=1, sticky="ew", padx=4)

        form.columnconfigure(1, weight=1)

        ttk.Button(
            form,
            text="Add Point",
            command=self._handle_add,
        ).grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 0))

        list_frame = ttk.LabelFrame(self, text="Points", padding=8)
        list_frame.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(list_frame, height=12)
        self.listbox.pack(fill=tk.BOTH, expand=True)

        ttk.Button(
            list_frame,
            text="Delete Selected",
            command=self._handle_delete,
        ).pack(fill=tk.X, pady=(6, 0))

    def _handle_add(self) -> None:
        self._on_add_point(self.var_name.get(), self.var_x.get(), self.var_y.get())

    def _handle_delete(self) -> None:
        selection = self.listbox.curselection()
        if selection:
            self._on_delete_point(int(selection[0]))

    def refresh(self, state: EditorState) -> None:
        """Synchronize the listbox with `state.points`."""
        self.listbox.delete(0, tk.END)
        for pt in state.points:
            self.listbox.insert(tk.END, f"{pt.name}: ({pt.x:.3f}, {pt.y:.3f})")


class SegmentsPanel(ttk.Frame):
    """Sidebar tab for creating, listing, and deleting `Segment2D` instances."""

    def __init__(
        self,
        master: tk.Misc,
        on_add_segment: Callable[[int, int, str], None],
        on_delete_segment: Callable[[int], None],
    ) -> None:
        super().__init__(master, padding=8)
        self._on_add_segment = on_add_segment
        self._on_delete_segment = on_delete_segment

        self.var_p1 = tk.StringVar()
        self.var_p2 = tk.StringVar()
        self.var_color = tk.StringVar(value=Colors.BLACK.value)

        self._build()

    def _build(self) -> None:
        form = ttk.LabelFrame(self, text="Add Segment", padding=8)
        form.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(form, text="Point 1:").grid(row=0, column=0, sticky="w", pady=2)
        self.cb_p1 = ttk.Combobox(form, textvariable=self.var_p1, state="readonly")
        self.cb_p1.grid(row=0, column=1, sticky="ew", padx=4)

        ttk.Label(form, text="Point 2:").grid(row=1, column=0, sticky="w", pady=2)
        self.cb_p2 = ttk.Combobox(form, textvariable=self.var_p2, state="readonly")
        self.cb_p2.grid(row=1, column=1, sticky="ew", padx=4)

        ttk.Label(form, text="Color:").grid(row=2, column=0, sticky="w", pady=2)
        self.cb_color = ttk.Combobox(
            form,
            textvariable=self.var_color,
            values=PALETTE_COLORS,
            state="readonly",
        )
        self.cb_color.grid(row=2, column=1, sticky="ew", padx=4)

        form.columnconfigure(1, weight=1)

        ttk.Button(form, text="Add Segment", command=self._handle_add).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(8, 0)
        )

        list_frame = ttk.LabelFrame(self, text="Segments", padding=8)
        list_frame.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(list_frame, height=12)
        self.listbox.pack(fill=tk.BOTH, expand=True)

        ttk.Button(list_frame, text="Delete Selected", command=self._handle_delete).pack(
            fill=tk.X, pady=(6, 0)
        )

    def _handle_add(self) -> None:
        self._on_add_segment(
            self.cb_p1.current(),
            self.cb_p2.current(),
            self.var_color.get(),
        )

    def _handle_delete(self) -> None:
        selection = self.listbox.curselection()
        if selection:
            self._on_delete_segment(int(selection[0]))

    def refresh(self, state: EditorState) -> None:
        """Synchronize point comboboxes and segment listbox with `state`."""
        pt_names = [pt.name for pt in state.points]
        self.cb_p1["values"] = pt_names
        self.cb_p2["values"] = pt_names
        if pt_names:
            if self.cb_p1.current() < 0:
                self.cb_p1.current(0)
            if self.cb_p2.current() < 0:
                self.cb_p2.current(min(1, len(pt_names) - 1))
        else:
            self.var_p1.set("")
            self.var_p2.set("")

        self.listbox.delete(0, tk.END)
        for seg in state.segments:
            self.listbox.insert(tk.END, f"{seg.name} ({seg.color})")


class StructuresPanel(ttk.Frame):
    """Sidebar tab for grouping `Segment2D` instances into rigid `Structure2D` bodies."""

    def __init__(
        self,
        master: tk.Misc,
        on_add_structure: Callable[[str, list[int], str], None],
        on_delete_structure: Callable[[int], None],
    ) -> None:
        super().__init__(master, padding=8)
        self._on_add_structure = on_add_structure
        self._on_delete_structure = on_delete_structure

        self.var_name = tk.StringVar()
        self.var_color = tk.StringVar(value=Colors.BLACK.value)

        self._build()

    def _build(self) -> None:
        form = ttk.LabelFrame(self, text="Add Structure", padding=8)
        form.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(form, text="Name (optional):").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_name).grid(row=0, column=1, sticky="ew", padx=4)

        ttk.Label(form, text="Color:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Combobox(
            form,
            textvariable=self.var_color,
            values=PALETTE_COLORS,
            state="readonly",
        ).grid(row=1, column=1, sticky="ew", padx=4)

        ttk.Label(form, text="Segments (multi-select):").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(6, 2)
        )
        # Keep selection across widgets so selecting a color/name does not clear the listbox
        self.seg_listbox = tk.Listbox(
            form, selectmode=tk.EXTENDED, height=5, exportselection=False
        )
        self.seg_listbox.grid(row=3, column=0, columnspan=2, sticky="ew")

        form.columnconfigure(1, weight=1)

        ttk.Button(form, text="Add Structure", command=self._handle_add).grid(
            row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0)
        )

        list_frame = ttk.LabelFrame(self, text="Structures", padding=8)
        list_frame.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(list_frame, height=10)
        self.listbox.pack(fill=tk.BOTH, expand=True)

        ttk.Button(list_frame, text="Delete Selected", command=self._handle_delete).pack(
            fill=tk.X, pady=(6, 0)
        )

    def _handle_add(self) -> None:
        indices = [int(i) for i in self.seg_listbox.curselection()]
        self._on_add_structure(self.var_name.get(), indices, self.var_color.get())

    def _handle_delete(self) -> None:
        selection = self.listbox.curselection()
        if selection:
            self._on_delete_structure(int(selection[0]))

    def refresh(self, state: EditorState) -> None:
        """Synchronize available segments and existing structures."""
        self.seg_listbox.delete(0, tk.END)
        for seg in state.segments:
            self.seg_listbox.insert(tk.END, seg.name)

        self.listbox.delete(0, tk.END)
        for st in state.structures:
            seg_names = ", ".join(s.name for s in st.segments)
            self.listbox.insert(tk.END, f"{st.name}: [{seg_names}]")


class GroundPanel(ttk.Frame):
    """Sidebar tab for assigning the fixed `Ground2D` reference frame."""

    def __init__(
        self,
        master: tk.Misc,
        on_set_ground: Callable[[int, int, str, bool], None],
    ) -> None:
        super().__init__(master, padding=8)
        self._on_set_ground = on_set_ground

        self.var_structure = tk.StringVar()
        self.var_anchor = tk.StringVar()
        self.var_orientation = tk.StringVar(value="x")
        self.var_invert = tk.BooleanVar(value=False)
        self.var_status = tk.StringVar(value="Current ground: None")

        self._build()

    def _build(self) -> None:
        form = ttk.LabelFrame(self, text="Assign Ground2D", padding=8)
        form.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(form, text="Structure:").grid(row=0, column=0, sticky="w", pady=2)
        self.cb_structure = ttk.Combobox(
            form, textvariable=self.var_structure, state="readonly"
        )
        self.cb_structure.grid(row=0, column=1, sticky="ew", padx=4)

        ttk.Label(form, text="Anchor Point:").grid(row=1, column=0, sticky="w", pady=2)
        self.cb_anchor = ttk.Combobox(form, textvariable=self.var_anchor, state="readonly")
        self.cb_anchor.grid(row=1, column=1, sticky="ew", padx=4)

        ttk.Label(form, text="Orientation:").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Combobox(
            form,
            textvariable=self.var_orientation,
            values=["x", "y"],
            state="readonly",
        ).grid(row=2, column=1, sticky="ew", padx=4)

        ttk.Checkbutton(form, text="Invert hatching", variable=self.var_invert).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=4
        )

        form.columnconfigure(1, weight=1)

        ttk.Button(form, text="Set Ground", command=self._handle_set).grid(
            row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0)
        )

        ttk.Label(self, textvariable=self.var_status, wraplength=320).pack(
            fill=tk.X, pady=8
        )

    def _handle_set(self) -> None:
        self._on_set_ground(
            self.cb_structure.current(),
            self.cb_anchor.current(),
            self.var_orientation.get(),
            self.var_invert.get(),
        )

    def refresh(self, state: EditorState) -> None:
        """Synchronize structure/anchor comboboxes and ground status label."""
        st_names = [st.name for st in state.structures]
        pt_names = [pt.name for pt in state.points]
        self.cb_structure["values"] = st_names
        self.cb_anchor["values"] = pt_names
        if st_names and self.cb_structure.current() < 0:
            self.cb_structure.current(0)
        elif not st_names:
            self.var_structure.set("")
        if pt_names and self.cb_anchor.current() < 0:
            self.cb_anchor.current(0)
        elif not pt_names:
            self.var_anchor.set("")

        if state.ground is None:
            self.var_status.set("Current ground: None")
        else:
            self.var_status.set(
                f"Current ground: {state.ground.structure.name} "
                f"(anchor={state.ground.anchor_point.name}, axis={state.ground.orientation})"
            )


class JointsPanel(ttk.Frame):
    """Sidebar tab for creating, listing, and deleting kinematic `Joint` instances."""

    def __init__(
        self,
        master: tk.Misc,
        on_add_joint: Callable[[str, int, int, int, int, int], None],
        on_delete_joint: Callable[[int], None],
    ) -> None:
        super().__init__(master, padding=8)
        self._on_add_joint = on_add_joint
        self._on_delete_joint = on_delete_joint

        self.var_type = tk.StringVar(value=JointName.REVOLUTE.value)
        self.var_st1 = tk.StringVar()
        self.var_st2 = tk.StringVar()
        self.var_pt1 = tk.StringVar()
        self.var_pt2 = tk.StringVar()
        self.var_seg = tk.StringVar()

        self._build()

    def _build(self) -> None:
        form = ttk.LabelFrame(self, text="Add Joint", padding=8)
        form.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(form, text="Type:").grid(row=0, column=0, sticky="w", pady=2)
        self.cb_type = ttk.Combobox(
            form,
            textvariable=self.var_type,
            values=[j.value for j in JointName],
            state="readonly",
        )
        self.cb_type.grid(row=0, column=1, sticky="ew", padx=4)
        self.cb_type.bind("<<ComboboxSelected>>", lambda _e: self._update_field_states())

        self.lbl_st1 = ttk.Label(form, text="Structure 1:")
        self.lbl_st1.grid(row=1, column=0, sticky="w", pady=2)
        self.cb_st1 = ttk.Combobox(form, textvariable=self.var_st1, state="readonly")
        self.cb_st1.grid(row=1, column=1, sticky="ew", padx=4)

        self.lbl_st2 = ttk.Label(form, text="Structure 2:")
        self.lbl_st2.grid(row=2, column=0, sticky="w", pady=2)
        self.cb_st2 = ttk.Combobox(form, textvariable=self.var_st2, state="readonly")
        self.cb_st2.grid(row=2, column=1, sticky="ew", padx=4)

        self.lbl_pt1 = ttk.Label(form, text="Point 1:")
        self.lbl_pt1.grid(row=3, column=0, sticky="w", pady=2)
        self.cb_pt1 = ttk.Combobox(form, textvariable=self.var_pt1, state="readonly")
        self.cb_pt1.grid(row=3, column=1, sticky="ew", padx=4)

        self.lbl_pt2 = ttk.Label(form, text="Point 2 (optional):")
        self.lbl_pt2.grid(row=4, column=0, sticky="w", pady=2)
        self.cb_pt2 = ttk.Combobox(form, textvariable=self.var_pt2, state="readonly")
        self.cb_pt2.grid(row=4, column=1, sticky="ew", padx=4)

        self.lbl_seg = ttk.Label(form, text="Guide Segment:")
        self.lbl_seg.grid(row=5, column=0, sticky="w", pady=2)
        self.cb_seg = ttk.Combobox(form, textvariable=self.var_seg, state="readonly")
        self.cb_seg.grid(row=5, column=1, sticky="ew", padx=4)

        form.columnconfigure(1, weight=1)

        ttk.Button(form, text="Add Joint", command=self._handle_add).grid(
            row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0)
        )

        list_frame = ttk.LabelFrame(self, text="Joints", padding=8)
        list_frame.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(list_frame, height=10)
        self.listbox.pack(fill=tk.BOTH, expand=True)

        ttk.Button(list_frame, text="Delete Selected", command=self._handle_delete).pack(
            fill=tk.X, pady=(6, 0)
        )
        self._update_field_states()

    def _update_field_states(self) -> None:
        """Show only the form fields relevant to the selected joint type.

        Uses `grid_remove()` / `grid()` instead of disabling widgets so hidden rows
        collapse cleanly while retaining their original grid placement options.
        """
        is_slide = self.var_type.get() in {
            JointName.PRISMATIC.value,
            JointName.PIN_SLOT.value,
        }
        if is_slide:
            self.lbl_st1.configure(text="Rail Structure:")
            self.lbl_st2.configure(text="Moving Structure:")
            self.lbl_pt1.configure(text="Sliding Point:")
            self.lbl_pt2.grid_remove()
            self.cb_pt2.grid_remove()
            self.lbl_seg.grid()
            self.cb_seg.grid()
        else:
            self.lbl_st1.configure(text="Structure 1:")
            self.lbl_st2.configure(text="Structure 2:")
            self.lbl_pt1.configure(text="Point 1:")
            self.lbl_seg.grid_remove()
            self.cb_seg.grid_remove()
            self.lbl_pt2.grid()
            self.cb_pt2.grid()

    def _handle_add(self) -> None:
        self._on_add_joint(
            self.var_type.get(),
            self.cb_st1.current(),
            self.cb_st2.current(),
            self.cb_pt1.current(),
            self.cb_pt2.current(),
            self.cb_seg.current(),
        )

    def _handle_delete(self) -> None:
        selection = self.listbox.curselection()
        if selection:
            self._on_delete_joint(int(selection[0]))

    def refresh(self, state: EditorState) -> None:
        """Synchronize comboboxes and joint listbox with `state`."""
        st_names = [st.name for st in state.structures]
        pt_names = [pt.name for pt in state.points]
        seg_names = [seg.name for seg in state.segments]

        self.cb_st1["values"] = st_names
        self.cb_st2["values"] = st_names
        self.cb_pt1["values"] = pt_names
        self.cb_pt2["values"] = ["(same as Point 1)", *pt_names]
        self.cb_seg["values"] = seg_names

        if st_names:
            if self.cb_st1.current() < 0:
                self.cb_st1.current(0)
            if self.cb_st2.current() < 0:
                self.cb_st2.current(min(1, len(st_names) - 1))
        else:
            self.var_st1.set("")
            self.var_st2.set("")
        if pt_names:
            if self.cb_pt1.current() < 0:
                self.cb_pt1.current(0)
        else:
            self.var_pt1.set("")
        if self.cb_pt2.current() < 0:
            self.cb_pt2.current(0)
        if seg_names:
            if self.cb_seg.current() < 0:
                self.cb_seg.current(0)
        else:
            self.var_seg.set("")

        self.listbox.delete(0, tk.END)
        for jt in state.joints:
            self.listbox.insert(tk.END, str(jt))


class MotorsPanel(ttk.Frame):
    """Sidebar tab for creating, listing, and deleting `Motor` actuators."""

    def __init__(
        self,
        master: tk.Misc,
        on_add_motor: Callable[[str, int, int, int, str], None],
        on_delete_motor: Callable[[int], None],
    ) -> None:
        super().__init__(master, padding=8)
        self._on_add_motor = on_add_motor
        self._on_delete_motor = on_delete_motor

        self.var_type = tk.StringVar(value=MotorName.ROTARY.value)
        self.var_seg = tk.StringVar()
        self.var_p1 = tk.StringVar()
        self.var_p2 = tk.StringVar()
        self.var_velocity = tk.StringVar(value="1.0")

        self._build()

    def _build(self) -> None:
        form = ttk.LabelFrame(self, text="Add Motor", padding=8)
        form.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(form, text="Type:").grid(row=0, column=0, sticky="w", pady=2)
        self.cb_type = ttk.Combobox(
            form,
            textvariable=self.var_type,
            values=[m.value for m in MotorName],
            state="readonly",
        )
        self.cb_type.grid(row=0, column=1, sticky="ew", padx=4)
        self.cb_type.bind("<<ComboboxSelected>>", lambda _e: self._update_field_states())

        self.lbl_seg = ttk.Label(form, text="Segment:")
        self.lbl_seg.grid(row=1, column=0, sticky="w", pady=2)
        self.cb_seg = ttk.Combobox(form, textvariable=self.var_seg, state="readonly")
        self.cb_seg.grid(row=1, column=1, sticky="ew", padx=4)

        self.lbl_p1 = ttk.Label(form, text="Point 1:")
        self.lbl_p1.grid(row=2, column=0, sticky="w", pady=2)
        self.cb_p1 = ttk.Combobox(form, textvariable=self.var_p1, state="readonly")
        self.cb_p1.grid(row=2, column=1, sticky="ew", padx=4)

        self.lbl_p2 = ttk.Label(form, text="Point 2:")
        self.lbl_p2.grid(row=3, column=0, sticky="w", pady=2)
        self.cb_p2 = ttk.Combobox(form, textvariable=self.var_p2, state="readonly")
        self.cb_p2.grid(row=3, column=1, sticky="ew", padx=4)

        self.lbl_velocity = ttk.Label(form, text="Angular Velocity [rad/s]:")
        self.lbl_velocity.grid(row=4, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_velocity).grid(
            row=4, column=1, sticky="ew", padx=4
        )

        form.columnconfigure(1, weight=1)

        ttk.Button(form, text="Add Motor", command=self._handle_add).grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=(8, 0)
        )

        list_frame = ttk.LabelFrame(self, text="Motors", padding=8)
        list_frame.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(list_frame, height=10)
        self.listbox.pack(fill=tk.BOTH, expand=True)

        ttk.Button(list_frame, text="Delete Selected", command=self._handle_delete).pack(
            fill=tk.X, pady=(6, 0)
        )
        self._update_field_states()

    def _update_field_states(self) -> None:
        """Show only the form fields relevant to the selected motor type.

        Uses `grid_remove()` / `grid()` so unused rows collapse cleanly while
        retaining their original grid placement options.
        """
        is_rotary = self.var_type.get() == MotorName.ROTARY.value
        if is_rotary:
            self.lbl_velocity.configure(text="Angular Velocity [rad/s]:")
            self.lbl_p1.grid_remove()
            self.cb_p1.grid_remove()
            self.lbl_p2.grid_remove()
            self.cb_p2.grid_remove()
            self.lbl_seg.grid()
            self.cb_seg.grid()
        else:
            self.lbl_velocity.configure(text="Linear Velocity:")
            self.lbl_seg.grid_remove()
            self.cb_seg.grid_remove()
            self.lbl_p1.grid()
            self.cb_p1.grid()
            self.lbl_p2.grid()
            self.cb_p2.grid()

    def _handle_add(self) -> None:
        self._on_add_motor(
            self.var_type.get(),
            self.cb_seg.current(),
            self.cb_p1.current(),
            self.cb_p2.current(),
            self.var_velocity.get(),
        )

    def _handle_delete(self) -> None:
        selection = self.listbox.curselection()
        if selection:
            self._on_delete_motor(int(selection[0]))

    def refresh(self, state: EditorState) -> None:
        """Synchronize comboboxes and motor listbox with `state`."""
        seg_names = [seg.name for seg in state.segments]
        pt_names = [pt.name for pt in state.points]

        self.cb_seg["values"] = seg_names
        self.cb_p1["values"] = pt_names
        self.cb_p2["values"] = pt_names

        if seg_names:
            if self.cb_seg.current() < 0:
                self.cb_seg.current(0)
        else:
            self.var_seg.set("")
        if pt_names:
            if self.cb_p1.current() < 0:
                self.cb_p1.current(0)
            if self.cb_p2.current() < 0:
                self.cb_p2.current(min(1, len(pt_names) - 1))
        else:
            self.var_p1.set("")
            self.var_p2.set("")

        self.listbox.delete(0, tk.END)
        for mt in state.motors:
            self.listbox.insert(tk.END, f"{mt.__class__.__name__} (v={mt.velocity:.3f})")
