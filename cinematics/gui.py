"""Interactive Tkinter + Matplotlib GUI for building and animating 2D mechanisms."""

import tkinter as tk
from tkinter import ttk, messagebox
from math import pi, radians, atan2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from .geometry import Point2D, Segment2D, Structure2D, Ground2D
from .joints import (
    RevoluteJoint2D,
    PrismaticJoint2D,
    PinSlotJoint2D,
    FixedJoint2D,
)
from .motors import RotaryMotor2D, LinearMotor2D
from .mechanism import Mechanism
from .constants import Colors


COLORS = ["black", "royalblue", "crimson", "forestgreen", "darkorange", "purple", "teal"]


class MechanismGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("2D Kinematic Simulator")
        self.root.geometry("1280x780")

        # Model data
        self.points: dict[str, Point2D] = {}
        self.initial_coords: dict[str, tuple[float, float]] = {}
        self.segments: dict[str, Segment2D] = {}
        self.ground: Ground2D | None = None
        self.structures: dict[str, Structure2D] = {}
        self.joints: list[tuple[str, object]] = []
        self.motors: list[tuple[str, object]] = []

        self.anim = None
        self.mechanism: Mechanism | None = None

        self._build_layout()
        self._redraw_preview()

    # =========================================================================
    # UI LAYOUT CONSTRUCTION
    # =========================================================================
    def _build_layout(self) -> None:
        # Left panel: creation tabs
        left_frame = ttk.Frame(self.root, width=430, padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.Y)
        left_frame.pack_propagate(False)

        # Quick toolbar at top left
        top_tools = ttk.Frame(left_frame)
        top_tools.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(top_tools, text="Load example (Crank-Slider)", command=self._load_example).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        ttk.Button(top_tools, text="Clear all", command=self._clear_all).pack(side=tk.LEFT)

        self.notebook = ttk.Notebook(left_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self._build_tab_points()
        self._build_tab_segments()
        self._build_tab_structures()
        self._build_tab_joints()
        self._build_tab_motors()
        self._build_tab_ground()

        # Right panel: plot + animation controls
        right_frame = ttk.Frame(self.root, padding=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Animation control bar
        ctrl_bar = ttk.LabelFrame(right_frame, text="Simulation & Animation", padding=8)
        ctrl_bar.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(ctrl_bar, text="dt (s):").pack(side=tk.LEFT)
        self.var_dt = tk.StringVar(value="0.05")
        ttk.Entry(ctrl_bar, textvariable=self.var_dt, width=6).pack(side=tk.LEFT, padx=(2, 10))

        ttk.Label(ctrl_bar, text="Frames:").pack(side=tk.LEFT)
        self.var_frames = tk.StringVar(value="200")
        ttk.Entry(ctrl_bar, textvariable=self.var_frames, width=6).pack(side=tk.LEFT, padx=(2, 10))

        ttk.Button(ctrl_bar, text="▶ Animate", command=self._start_animation).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl_bar, text="⏸ Pause / Resume", command=self._toggle_pause).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl_bar, text="⏹ Stop & Reset", command=self._stop_animation).pack(side=tk.LEFT, padx=3)

        self.lbl_status = ttk.Label(ctrl_bar, text="Status: -", font=("Segoe UI", 9, "bold"))
        self.lbl_status.pack(side=tk.RIGHT, padx=5)

        # Matplotlib canvas
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._is_paused = False

    # --- Tab 1: Points ---
    def _build_tab_points(self) -> None:
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="1. Points")

        form = ttk.LabelFrame(tab, text="New Point2D", padding=8)
        form.pack(fill=tk.X)

        self.var_pt_name = tk.StringVar(value="O")
        self.var_pt_x = tk.StringVar(value="0.0")
        self.var_pt_y = tk.StringVar(value="0.0")

        ttk.Label(form, text="Name:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_pt_name, width=15).grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="X:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_pt_x, width=15).grid(row=1, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Y:").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_pt_y, width=15).grid(row=2, column=1, sticky="ew", pady=2)

        ttk.Button(form, text="Add point", command=self._add_point).grid(row=3, column=0, columnspan=2, pady=6, sticky="ew")

        self.list_points = tk.Listbox(tab, height=15)
        self.list_points.pack(fill=tk.BOTH, expand=True, pady=(8, 4))
        ttk.Button(tab, text="Delete selected", command=self._del_point).pack(fill=tk.X)

    # --- Tab 2: Segments ---
    def _build_tab_segments(self) -> None:
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="2. Segments")

        form = ttk.LabelFrame(tab, text="New Segment2D", padding=8)
        form.pack(fill=tk.X)

        self.cb_seg_p1 = ttk.Combobox(form, state="readonly")
        self.cb_seg_p2 = ttk.Combobox(form, state="readonly")
        self.cb_seg_color = ttk.Combobox(form, values=COLORS, state="readonly")
        self.cb_seg_color.set("black")

        ttk.Label(form, text="Point 1:").grid(row=0, column=0, sticky="w", pady=2)
        self.cb_seg_p1.grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Point 2:").grid(row=1, column=0, sticky="w", pady=2)
        self.cb_seg_p2.grid(row=1, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Color:").grid(row=2, column=0, sticky="w", pady=2)
        self.cb_seg_color.grid(row=2, column=1, sticky="ew", pady=2)

        ttk.Button(form, text="Add segment", command=self._add_segment).grid(row=3, column=0, columnspan=2, pady=6, sticky="ew")

        self.list_segments = tk.Listbox(tab, height=15)
        self.list_segments.pack(fill=tk.BOTH, expand=True, pady=(8, 4))
        ttk.Button(tab, text="Delete selected", command=self._del_segment).pack(fill=tk.X)

    # --- Tab 3: Structures ---
    def _build_tab_structures(self) -> None:
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="3. Structures")

        form = ttk.LabelFrame(tab, text="New Structure2D", padding=8)
        form.pack(fill=tk.X)

        self.var_st_name = tk.StringVar(value="Body_1")
        self.cb_st_color = ttk.Combobox(form, values=COLORS, state="readonly")
        self.cb_st_color.set("royalblue")

        ttk.Label(form, text="Name:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_st_name).grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Color:").grid(row=1, column=0, sticky="w", pady=2)
        self.cb_st_color.grid(row=1, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Segments (Ctrl+click):").grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 2))
        self.lb_st_segs = tk.Listbox(form, selectmode=tk.MULTIPLE, height=5, exportselection=False)
        self.lb_st_segs.grid(row=3, column=0, columnspan=2, sticky="ew")

        ttk.Button(form, text="Create structure", command=self._add_structure).grid(row=4, column=0, columnspan=2, pady=6, sticky="ew")

        self.list_structures = tk.Listbox(tab, height=10)
        self.list_structures.pack(fill=tk.BOTH, expand=True, pady=(8, 4))
        ttk.Button(tab, text="Delete selected", command=self._del_structure).pack(fill=tk.X)

    # --- Tab 4: Joints ---
    def _build_tab_joints(self) -> None:
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="4. Joints")

        form = ttk.LabelFrame(tab, text="New Joint", padding=8)
        form.pack(fill=tk.X)

        types = [
            "RevoluteJoint2D",
            "PrismaticJoint2D",
            "PinSlotJoint2D",
            "FixedJoint2D",
        ]
        self.cb_joint_type = ttk.Combobox(form, values=types, state="readonly")
        self.cb_joint_type.set("RevoluteJoint2D")
        self.cb_joint_type.bind("<<ComboboxSelected>>", lambda e: self._update_joint_fields())

        ttk.Label(form, text="Type:").grid(row=0, column=0, sticky="w", pady=2)
        self.cb_joint_type.grid(row=0, column=1, sticky="ew", pady=2)

        self.lbl_l1 = ttk.Label(form, text="Structure 1:")
        self.cb_l_st1 = ttk.Combobox(form, state="readonly")
        self.lbl_l1.grid(row=1, column=0, sticky="w", pady=2)
        self.cb_l_st1.grid(row=1, column=1, sticky="ew", pady=2)

        self.lbl_l2 = ttk.Label(form, text="Structure 2:")
        self.cb_l_st2 = ttk.Combobox(form, state="readonly")
        self.lbl_l2.grid(row=2, column=0, sticky="w", pady=2)
        self.cb_l_st2.grid(row=2, column=1, sticky="ew", pady=2)

        self.lbl_l3 = ttk.Label(form, text="Point:")
        self.cb_l_pt1 = ttk.Combobox(form, state="readonly")
        self.lbl_l3.grid(row=3, column=0, sticky="w", pady=2)
        self.cb_l_pt1.grid(row=3, column=1, sticky="ew", pady=2)

        self.lbl_l4 = ttk.Label(form, text="Ground angle (deg):")
        self.var_l_angle = tk.StringVar(value="0.0")
        self.entry_l_angle = ttk.Entry(form, textvariable=self.var_l_angle)
        self.cb_l_seg = ttk.Combobox(form, state="readonly")
        self.lbl_l4.grid(row=4, column=0, sticky="w", pady=2)
        self.entry_l_angle.grid(row=4, column=1, sticky="ew", pady=2)

        ttk.Button(form, text="Add joint", command=self._add_joint).grid(row=5, column=0, columnspan=2, pady=6, sticky="ew")

        self.list_joints = tk.Listbox(tab, height=11)
        self.list_joints.pack(fill=tk.BOTH, expand=True, pady=(8, 4))
        ttk.Button(tab, text="Delete selected", command=self._del_joint).pack(fill=tk.X)

        self._update_joint_fields()

    # --- Tab 5: Motors ---
    def _build_tab_motors(self) -> None:
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="5. Motors")

        form = ttk.LabelFrame(tab, text="New Motor", padding=8)
        form.pack(fill=tk.X)

        self.cb_mot_type = ttk.Combobox(form, values=["RotaryMotor2D", "LinearMotor2D"], state="readonly")
        self.cb_mot_type.set("RotaryMotor2D")
        self.cb_mot_type.bind("<<ComboboxSelected>>", lambda e: self._update_motor_fields())

        ttk.Label(form, text="Type:").grid(row=0, column=0, sticky="w", pady=2)
        self.cb_mot_type.grid(row=0, column=1, sticky="ew", pady=2)

        # Rotary fields
        self.lbl_m_seg = ttk.Label(form, text="Motor segment:")
        self.cb_m_seg = ttk.Combobox(form, state="readonly")

        # Linear fields
        self.lbl_m_p1 = ttk.Label(form, text="Point 1:")
        self.cb_m_p1 = ttk.Combobox(form, state="readonly")
        self.lbl_m_p2 = ttk.Label(form, text="Point 2:")
        self.cb_m_p2 = ttk.Combobox(form, state="readonly")

        # Velocity & bounds
        self.lbl_m_vel = ttk.Label(form, text="Velocity (rad/s):")
        self.var_m_vel = tk.StringVar(value="1.57")
        self.entry_m_vel = ttk.Entry(form, textvariable=self.var_m_vel)

        self.lbl_m_min = ttk.Label(form, text="Min stroke (opt):")
        self.var_m_min = tk.StringVar(value="")
        self.entry_m_min = ttk.Entry(form, textvariable=self.var_m_min)

        self.lbl_m_max = ttk.Label(form, text="Max stroke (opt):")
        self.var_m_max = tk.StringVar(value="")
        self.entry_m_max = ttk.Entry(form, textvariable=self.var_m_max)

        self.btn_add_mot = ttk.Button(form, text="Add motor", command=self._add_motor)

        self.list_motors = tk.Listbox(tab, height=11)
        self.list_motors.pack(fill=tk.BOTH, expand=True, pady=(8, 4))
        ttk.Button(tab, text="Delete selected", command=self._del_motor).pack(fill=tk.X)

        self._update_motor_fields()

    # --- Tab 6: Ground ---
    def _build_tab_ground(self) -> None:
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="6. Ground")

        form = ttk.LabelFrame(tab, text="New Ground", padding=8)
        form.pack(fill=tk.X)

        self.var_st_name = tk.StringVar(value="Ground")
        self.cb_st_color = ttk.Combobox(form, values=COLORS, state="readonly")
        self.cb_st_color.set("black")

        ttk.Label(form, text="Name:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.var_st_name).grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Color:").grid(row=1, column=0, sticky="w", pady=2)
        self.cb_st_color.grid(row=1, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Segments (Ctrl+click):").grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 2))
        self.lb_st_segs = tk.Listbox(form, selectmode=tk.MULTIPLE, height=5, exportselection=False)
        self.lb_st_segs.grid(row=3, column=0, columnspan=2, sticky="ew")

        ttk.Button(form, text="Create ground", command=self._add_ground).grid(row=4, column=0, columnspan=2, pady=6, sticky="ew")

        ttk.Button(tab, text="Delete selected", command=self._del_ground).pack(fill=tk.X)

    # =========================================================================
    # DYNAMIC FIELD UPDATES
    # =========================================================================
    def _update_joint_fields(self) -> None:
        jtype = self.cb_joint_type.get()
        self.cb_l_st2.grid_remove()
        self.lbl_l2.grid_remove()
        self.entry_l_angle.grid_remove()
        self.cb_l_seg.grid_remove()
        self.lbl_l4.grid_remove()

        if jtype in ("RevoluteJoint2D", "FixedJoint2D"):
            self.lbl_l1.config(text="Structure 1:")
            self.lbl_l2.config(text="Structure 2:")
            self.lbl_l2.grid(row=2, column=0, sticky="w", pady=2)
            self.cb_l_st2.grid(row=2, column=1, sticky="ew", pady=2)
            self.lbl_l3.config(text="Shared point:")

        elif jtype in ("PrismaticJoint2D", "PinSlotJoint2D"):
            self.lbl_l1.config(text="Rail structure:")
            self.lbl_l2.config(text="Moving structure:")
            self.lbl_l2.grid(row=2, column=0, sticky="w", pady=2)
            self.cb_l_st2.grid(row=2, column=1, sticky="ew", pady=2)
            self.lbl_l3.config(text="Sliding point:")
            self.lbl_l4.config(text="Guide segment:")
            self.lbl_l4.grid(row=4, column=0, sticky="w", pady=2)
            self.cb_l_seg.grid(row=4, column=1, sticky="ew", pady=2)

    def _update_motor_fields(self) -> None:
        for w in (
            self.lbl_m_seg, self.cb_m_seg,
            self.lbl_m_p1, self.cb_m_p1,
            self.lbl_m_p2, self.cb_m_p2,
            self.lbl_m_vel, self.entry_m_vel,
            self.lbl_m_min, self.entry_m_min,
            self.lbl_m_max, self.entry_m_max,
            self.btn_add_mot,
        ):
            w.grid_remove()

        if self.cb_mot_type.get() == "RotaryMotor2D":
            self.lbl_m_seg.grid(row=1, column=0, sticky="w", pady=2)
            self.cb_m_seg.grid(row=1, column=1, sticky="ew", pady=2)
            self.lbl_m_vel.config(text="Velocity (rad/s):")
            self.lbl_m_vel.grid(row=2, column=0, sticky="w", pady=2)
            self.entry_m_vel.grid(row=2, column=1, sticky="ew", pady=2)
            self.btn_add_mot.grid(row=3, column=0, columnspan=2, pady=6, sticky="ew")
        else:
            self.lbl_m_p1.grid(row=1, column=0, sticky="w", pady=2)
            self.cb_m_p1.grid(row=1, column=1, sticky="ew", pady=2)
            self.lbl_m_p2.grid(row=2, column=0, sticky="w", pady=2)
            self.cb_m_p2.grid(row=2, column=1, sticky="ew", pady=2)
            self.lbl_m_vel.config(text="Velocity (u/s):")
            self.lbl_m_vel.grid(row=3, column=0, sticky="w", pady=2)
            self.entry_m_vel.grid(row=3, column=1, sticky="ew", pady=2)
            self.lbl_m_min.grid(row=4, column=0, sticky="w", pady=2)
            self.entry_m_min.grid(row=4, column=1, sticky="ew", pady=2)
            self.lbl_m_max.grid(row=5, column=0, sticky="w", pady=2)
            self.entry_m_max.grid(row=5, column=1, sticky="ew", pady=2)
            self.btn_add_mot.grid(row=6, column=0, columnspan=2, pady=6, sticky="ew")

    def _refresh_selectors(self) -> None:
        pt_names = list(self.points.keys())
        seg_names = list(self.segments.keys())
        st_names = list(self.structures.keys())

        for cb in (self.cb_seg_p1, self.cb_seg_p2, self.cb_l_pt1, self.cb_m_p1, self.cb_m_p2):
            cb["values"] = pt_names
        for cb in (self.cb_l_seg, self.cb_m_seg):
            cb["values"] = seg_names
        for cb in (self.cb_l_st1, self.cb_l_st2):
            cb["values"] = st_names

        self.lb_st_segs.delete(0, tk.END)
        for s in seg_names:
            self.lb_st_segs.insert(tk.END, s)

    # =========================================================================
    # ADD / DELETE ACTIONS
    # =========================================================================
    def _add_point(self) -> None:
        try:
            name = self.var_pt_name.get().strip()
            if not name or name in self.points:
                raise ValueError("Point name is empty or already in use.")
            x = float(self.var_pt_x.get())
            y = float(self.var_pt_y.get())
            self.points[name] = Point2D(x, y, name=name)
            self.initial_coords[name] = (x, y)
            self.list_points.insert(tk.END, f"{name} ({x}, {y})")
            self._refresh_selectors()
            self._redraw_preview()
        except Exception as e:
            messagebox.showerror("Point Error", str(e))

    def _del_point(self) -> None:
        sel = self.list_points.curselection()
        if not sel:
            return
        name = list(self.points.keys())[sel[0]]
        del self.points[name]
        del self.initial_coords[name]
        self.list_points.delete(sel[0])
        self._refresh_selectors()
        self._redraw_preview()

    def _add_segment(self) -> None:
        try:
            n1, n2 = self.cb_seg_p1.get(), self.cb_seg_p2.get()
            if not n1 or not n2:
                raise ValueError("Select two points.")
            seg = Segment2D(self.points[n1], self.points[n2], color=self.cb_seg_color.get())
            if seg.name in self.segments:
                raise ValueError("This segment already exists.")
            self.segments[seg.name] = seg
            self.list_segments.insert(tk.END, f"{seg.name} (L={seg.length:.2f})")
            self._refresh_selectors()
            self._redraw_preview()
        except Exception as e:
            messagebox.showerror("Segment Error", str(e))

    def _del_segment(self) -> None:
        sel = self.list_segments.curselection()
        if not sel:
            return
        name = list(self.segments.keys())[sel[0]]
        del self.segments[name]
        self.list_segments.delete(sel[0])
        self._refresh_selectors()
        self._redraw_preview()

    def _add_structure(self) -> None:
        try:
            name = self.var_st_name.get().strip()
            if not name or name in self.structures:
                raise ValueError("Structure name is empty or already in use.")
            indices = self.lb_st_segs.curselection()
            if not indices:
                raise ValueError("Select at least one segment.")
            seg_keys = list(self.segments.keys())
            selected_segs = [self.segments[seg_keys[i]] for i in indices]
            st = Structure2D(*selected_segs, name=name, color=self.cb_st_color.get())
            self.structures[name] = st
            self.list_structures.insert(tk.END, f"{name}: {[s.name for s in selected_segs]}")
            self._refresh_selectors()
            self._redraw_preview()
        except Exception as e:
            messagebox.showerror("Structure Error", str(e))

    def _del_structure(self) -> None:
        sel = self.list_structures.curselection()
        if not sel:
            return
        name = list(self.structures.keys())[sel[0]]
        del self.structures[name]
        self.list_structures.delete(sel[0])
        self._refresh_selectors()
        self._redraw_preview()

    def _add_joint(self) -> None:
        try:
            jtype = self.cb_joint_type.get()
            st1 = self.structures[self.cb_l_st1.get()]
            pt1 = self.points[self.cb_l_pt1.get()]

            if jtype == "Ground2D":
                ang = radians(float(self.var_l_angle.get()))
                joint = Ground2D(st1, pt1, orientation=ang)
                desc = f"Ground: {st1.name} at {pt1.name}"
            elif jtype == "RevoluteJoint2D":
                st2 = self.structures[self.cb_l_st2.get()]
                joint = RevoluteJoint2D(st1, st2, point1=pt1)
                desc = f"Revolute: {st1.name} / {st2.name} at {pt1.name}"
            elif jtype == "FixedJoint2D":
                st2 = self.structures[self.cb_l_st2.get()]
                joint = FixedJoint2D(st1, st2, point1=pt1)
                desc = f"Fixed: {st1.name} / {st2.name} at {pt1.name}"
            elif jtype == "PrismaticJoint2D":
                st2 = self.structures[self.cb_l_st2.get()]
                seg = self.segments[self.cb_l_seg.get()]
                joint = PrismaticJoint2D(st1, st2, seg, sliding_point=pt1)
                desc = f"Prismatic: {st2.name} on {seg.name} (pt {pt1.name})"
            else:
                st2 = self.structures[self.cb_l_st2.get()]
                seg = self.segments[self.cb_l_seg.get()]
                joint = PinSlotJoint2D(st1, st2, seg, sliding_point=pt1)
                desc = f"Pin-Slot: {st2.name} on {seg.name} (pt {pt1.name})"

            self.joints.append((desc, joint))
            self.list_joints.insert(tk.END, desc)
            self._redraw_preview()
        except Exception as e:
            messagebox.showerror("Joint Error", str(e))

    def _del_joint(self) -> None:
        sel = self.list_joints.curselection()
        if not sel:
            return
        self.joints.pop(sel[0])
        self.list_joints.delete(sel[0])
        self._redraw_preview()

    def _add_motor(self) -> None:
        try:
            mtype = self.cb_mot_type.get()
            vel = float(self.var_m_vel.get())
            if mtype == "RotaryMotor2D":
                seg = self.segments[self.cb_m_seg.get()]
                u = seg.direction_vector
                ang_init = atan2(u[1], u[0])
                mot = RotaryMotor2D(seg, initial_angle=ang_init, angular_velocity=vel)
                desc = f"Rotary on {seg.name} (ω={vel:.2f} rad/s)"
            else:
                p1 = self.points[self.cb_m_p1.get()]
                p2 = self.points[self.cb_m_p2.get()]
                c_min = float(self.var_m_min.get()) if self.var_m_min.get().strip() else None
                c_max = float(self.var_m_max.get()) if self.var_m_max.get().strip() else None
                mot = LinearMotor2D(p1, p2, linear_velocity=vel, min_length=c_min, max_length=c_max)
                mot.min_length = c_min
                mot.max_length = c_max
                desc = f"Linear {p1.name}-{p2.name} (v={vel:.2f})"

            self.motors.append((desc, mot))
            self.list_motors.insert(tk.END, desc)
            self._redraw_preview()
        except Exception as e:
            messagebox.showerror("Motor Error", str(e))

    def _del_motor(self) -> None:
        sel = self.list_motors.curselection()
        if not sel:
            return
        self.motors.pop(sel[0])
        self.list_motors.delete(sel[0])
        self._redraw_preview()

    def _add_ground(self) -> None:
        try:
            name = self.var_st_name.get().strip()
            if not name or name in self.ground:
                raise ValueError("Ground name is empty or already in use.")
            indices = self.lb_st_segs.curselection()
            if not indices:
                raise ValueError("Select at least one segment.")
            seg_keys = list(self.segments.keys())
            selected_segs = [self.segments[seg_keys[i]] for i in indices]
            st = Structure2D(*selected_segs, name=name, color=self.cb_st_color.get())
            self.ground = st
            self._refresh_selectors()
            self._redraw_preview()
        except Exception as e:
            messagebox.showerror("Structure Error", str(e))

    def _del_ground(self) -> None:
        if not sel:
            return
        self.ground = None
        self._refresh_selectors()
        self._redraw_preview()

    # =========================================================================
    # PREVIEW AND ANIMATION
    # =========================================================================
    def _redraw_preview(self) -> None:
        self.ax.clear()
        self.ax.grid(True, linestyle="--", alpha=0.5)
        self.ax.set_aspect("equal", adjustable="box")

        # Draw ground
        if self.ground is not None:
            self.ground.draw(self.ax)

        # Draw structures or standalone segments
        if self.structures:
            for st in self.structures.values():
                st.draw(self.ax)
        else:
            for seg in self.segments.values():
                seg.draw(self.ax)

        # Draw joints
        for _, joint in self.joints:
            joint.draw(self.ax)

        # Draw points and their labels
        for name, pt in self.points.items():
            self.ax.plot(pt.x, pt.y, "ko", markersize=4)
            self.ax.annotate(name, (pt.x, pt.y), textcoords="offset points", xytext=(6, 6))

        # Update kinematic status if the mechanism can be assembled
        if self.structures and self.joints:
            try:
                mechanism = Mechanism(
                    self.ground,
                    list(self.structures.values()),
                    [j for _, j in self.joints],
                    [m for _, m in self.motors],
                )
                self.lbl_status.config(text=f"Status: {mechanism.state.name}")
            except Exception:
                self.lbl_status.config(text="Status: Incomplete")
        else:
            self.lbl_status.config(text="Status: -")

        self.ax.autoscale()
        self.ax.margins(0.2)
        self.canvas.draw()

    def _start_animation(self) -> None:
        if not self.structures or not self.joints or not self.motors or self.ground is None:
            messagebox.showwarning(
                "Incomplete Mechanism",
                "At least one structure, one joint, one motor, and a ground are required to start the animation.",
            )
            return

        self._stop_animation()
        try:
            dt = float(self.var_dt.get())
            frames = int(self.var_frames.get())

            self.mechanism = Mechanism(
                ground=self.ground,
                structures=list(self.structures.values()),
                joints=[j for _, j in self.joints],
                motors=[m for _, m in self.motors],
            )
            self._is_paused = False
            self.anim = self.mechanism.animate(self.ax, dt=dt, frames=frames, repeat=True)
            self.canvas.draw()
        except Exception as e:
            messagebox.showerror("Animation Error", str(e))

    def _toggle_pause(self) -> None:
        if self.anim is None:
            return
        if self._is_paused:
            self.anim.resume()
            self._is_paused = False
        else:
            self.anim.pause()
            self._is_paused = True

    def _stop_animation(self) -> None:
        if self.anim is not None:
            self.anim.event_source.stop()
            self.anim = None

        # Restore initial point positions
        for name, (x0, y0) in self.initial_coords.items():
            if name in self.points:
                self.points[name].x = x0
                self.points[name].y = y0

        # Reset motor targets to initial values
        for _, mot in self.motors:
            if isinstance(mot, RotaryMotor2D):
                u = mot.segment.direction_vector
                mot.set_target(atan2(u[1], u[0]))
            elif isinstance(mot, LinearMotor2D):
                mot.set_target(mot.point1.distance(mot.point2))

        self._redraw_preview()

    # =========================================================================
    # PRELOADED EXAMPLE & RESET
    # =========================================================================
    def _clear_all(self) -> None:
        if self.anim is not None:
            self.anim.event_source.stop()
            self.anim = None
        self.points.clear()
        self.initial_coords.clear()
        self.segments.clear()
        self.structures.clear()
        self.joints.clear()
        self.motors.clear()

        for lb in (self.list_points, self.list_segments, self.list_structures, self.list_joints, self.list_motors):
            lb.delete(0, tk.END)

        self._refresh_selectors()
        self._redraw_preview()

    def _load_example(self) -> None:
        self._clear_all()

        # Points (Crank-Slider)
        for name, x, y in [("O", 0.0, 0.0), ("A", 0.0, 2.0), ("B", 4.0, 0.0), ("R", 8.0, 0.0)]:
            self.points[name] = Point2D(x, y, name=name)
            self.initial_coords[name] = (x, y)
            self.list_points.insert(tk.END, f"{name} ({x}, {y})")

        # Segments
        for p1, p2, col in [("O", "R", "black"), ("O", "A", "royalblue"), ("A", "B", "crimson")]:
            seg = Segment2D(self.points[p1], self.points[p2], color=col)
            self.segments[seg.name] = seg
            self.list_segments.insert(tk.END, f"{seg.name} (L={seg.length:.2f})")

        # Structures
        for st_name, seg_name, col in [
            ("Ground", "[O R]", "black"),
            ("Crank", "[O A]", "royalblue"),
            ("ConnectingRod", "[A B]", "crimson"),
        ]:
            st = Structure2D(self.segments[seg_name], name=st_name, color=col)
            self.structures[st_name] = st
            self.list_structures.insert(tk.END, f"{st_name}: ['{seg_name}']")

        # Joints
        ground_st = self.structures["Ground"]
        crank = self.structures["Crank"]
        connecting_rod = self.structures["ConnectingRod"]

        demo_joints = [
            ("Ground: Ground at R", Ground2D(ground_st, self.points["R"], orientation=pi / 4)),
            ("Revolute: Ground / Crank at O", RevoluteJoint2D(ground_st, crank, point1=self.points["O"])),
            ("Revolute: Crank / ConnectingRod at A", RevoluteJoint2D(crank, connecting_rod, point1=self.points["A"])),
            ("Pin-Slot: ConnectingRod on [O R] (pt B)", PinSlotJoint2D(ground_st, connecting_rod, self.segments["[O R]"], sliding_point=self.points["B"])),
        ]
        for desc, j in demo_joints:
            self.joints.append((desc, j))
            self.list_joints.insert(tk.END, desc)

        # Motor
        mot = RotaryMotor2D(self.segments["[O A]"], initial_angle=pi / 2, angular_velocity=pi / 2)
        desc_m = "Rotary on [O A] (ω=1.57 rad/s)"
        self.motors.append((desc_m, mot))
        self.list_motors.insert(tk.END, desc_m)

        self._refresh_selectors()
        self._redraw_preview()


if __name__ == "__main__":
    root = tk.Tk()
    app = MechanismGUI(root)
    root.mainloop()