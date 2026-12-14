# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/mechanism.py                            #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Wednesday, 09 December 2026 10:00:21 PM    #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 08:26:48 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""Planar mechanism assembly, Levenberg-Marquardt kinematic solver, simulation, animation, and CSV export."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from scipy import optimize
from tqdm import tqdm

from .constants import (
    ALL,
    COMPONENT,
    COMPONENT_COLOR,
    DISTANCE_UNIT,
    DISTANCE_UNIT_VALUE,
    JOINT_RADIUS,
    JOINT_VALUE,
    KINEMATICS_VALUE,
    MOTOR_VALUE,
    TOLERANCE,
    VECTORS_VALUE,
    SystemStatus,
)
from .geometry import Ground2D, Point2D, Segment2D, Structure2D, to_structure2d
from .joints import Joint
from .motors import Motor


class Mechanism:
    """Assembled 2D multibody mechanism with position, velocity, and acceleration solvers.

    Solves the nonlinear constraint system `Phi(X, t) = 0` via Levenberg-Marquardt
    (`scipy.optimize.least_squares`) and computes first- and second-order kinematics
    using the constraint Jacobian `J = dPhi/dX`.

    Attributes:
        ground (Ground2D): Fixed reference frame.
        structures (list[Structure2D]): Moving rigid-body structures.
        joints (list[Joint]): Kinematic joints connecting structures.
        motors (list[Motor]): Driving actuators.
        name (str): Mechanism identifier.
        joint_radius (float): Default visual radius for joint symbols [m].
        tolerance (float): Maximum allowed constraint residual norm.
        points (list[Point2D]): All points in the mechanism.
        fixed_points (set[Point2D]): Grounded points held fixed.
        moving_points (list[Point2D]): Free points whose coordinates form state vector `X`.
        X0 (np.ndarray): Initial generalized coordinate vector of shape `(2*n_moving,)` [m].
        X (np.ndarray | None): Current solved coordinate vector of shape `(2*n_moving,)` [m].
        X_dot (np.ndarray): Current velocity vector of shape `(2*n_moving,)` [m/s].
        X_ddot (np.ndarray): Current acceleration vector of shape `(2*n_moving,)` [m/s^2].
        is_solved (bool): Whether the most recent solver call converged within `tolerance`.
    """

    def __init__(
        self,
        ground: Ground2D,
        structures: list[Structure2D | Segment2D],
        joints: list[Joint],
        motors: list[Motor] | None = None,
        name: str | None = None,
        joint_radius: float | None = None,
        tolerance: float | None = None,
        distance_unit: DISTANCE_UNIT_VALUE | None = None
    ) -> None:

        self.ground = ground
        self.structures = [to_structure2d(s) for s in structures]
        self.structures_by_name: dict[str, Structure2D] = {
            st.name: st for st in self.structures
        }
        self.joints = joints
        self.motors = motors or []

        self.name = name or "mechanism"
        self.joint_radius = joint_radius or JOINT_RADIUS
        self.tolerance = tolerance or TOLERANCE
        self.distance_unit = distance_unit or DISTANCE_UNIT

        # Collect all points by object identity so distinct coincident points are preserved
        points_by_id: dict[int, Point2D] = {}
        for pt in self.ground.structure.points:
            points_by_id.setdefault(id(pt), pt)
        for structure in self.structures:
            for pt in structure.points:
                points_by_id.setdefault(id(pt), pt)
        self.points: list[Point2D] = list(points_by_id.values())
        self.point_from_name: dict[str, Point2D] = {pt.name: pt for pt in self.points}

        # Identify fixed ground points by identity
        fixed_ids: set[int] = {id(pt) for pt in self.ground.structure.points}
        self.fixed_points: set[Point2D] = set(self.ground.structure.points)

        # Identify moving points by identity
        self.moving_points: list[Point2D] = [
            point for point in self.points if id(point) not in fixed_ids
        ]

        # Initial state vector X0 = [xA, yA, xB, yB, ...] and motor initial states
        self.X0 = np.array(
            [coord for point in self.moving_points for coord in (point.x, point.y)]
        )
        self._init_motor_targets = [m.target_value for m in self.motors]
        self._init_motor_velocities = [m.velocity for m in self.motors]

        # Intermediate state vectors X, X_dot, X_ddot (position, velocity, acceleration)
        self.X: np.ndarray | None = None
        self.X_dot: np.ndarray = np.zeros_like(self.X0)
        self.X_ddot: np.ndarray = np.zeros_like(self.X0)

        # Simulation and animation state
        self.is_solved: bool = True
        self._stop_on_block: bool = True
        self._is_simulated: bool = False
        self._simulate_params: tuple[float, int, bool] | None = None

        # Trajectory display state
        self._trajectory_points: tuple[Point2D] | None = None

        # Label display state
        self._label_points: tuple[Point2D | Structure2D | Joint | Motor, ...] | None = None

        # Kinematics plot display state
        self._kinematics_axes: np.ndarray | None
        self._kinematics_points: tuple[Point2D] | None = None
        self._kinematics_values: tuple[KINEMATICS_VALUE] | None
        self._kinematics_components: tuple[COMPONENT] | None

        # Vector overlay display state
        self._vectors_points: tuple[Point2D] | None = None
        self._vectors_values: tuple[VECTORS_VALUE] | None
        self._vectors_components: tuple[COMPONENT] | None
        self._vectors_scales: tuple[float, float] = (0.0, 0.0)

        # Dictionary storing kinematic history across simulation steps
        self._history: dict[
            str,
            list[float | bool | np.ndarray]
            | dict[int, list[float] | dict[str, list[Sequence[float] | float]]],
        ]

        self._init_history()

    @property
    def state(self) -> SystemStatus:
        """Classify mechanism mobility using Grübler's planar criterion `h = Ic + m - 3*n_bodies`."""

        Ec = 3 * len(self.structures)
        Ic = 0
        for joint in self.joints:
            Ic += 3 - joint.num_dof
        m = len(self.motors)

        h = Ic + m - Ec
        if h == 0:
            return SystemStatus.ISOSTATIC
        elif h > 0:
            return SystemStatus.HYPERSTATIC
        else:
            return SystemStatus.HYPOSTATIC

    ### Kinematic history management ###

    def _init_history(self) -> None:
        """Reset kinematic history storage."""
        self._history: dict[
            str,
            list[float | bool | np.ndarray]
            | dict[int, list[float] | dict[str, list[Sequence[float] | float]]],
        ] = {
            "t": [],
            "solved": [],
            "X": [],
            "X_dot": [],
            "X_ddot": [],
            "motor_targets": [],
            "motor_velocities": [],
            "p": {id(p): [] for p in self.points},
            "v": {id(p): [] for p in self.points},
            "a": {id(p): [] for p in self.points},
            "joints": {id(j): {k: [] for k in j.STATE_KEYS} for j in self.joints},
            "motors": {id(m): {k: [] for k in m.STATE_KEYS} for m in self.motors},
        }

    def _record_step(self, t: float) -> None:
        """Record the current kinematic state into history."""
        self._history["t"].append(t)
        self._history["solved"].append(self.is_solved)
        self._history["X"].append(
            self.X.copy() if self.X is not None else self.X0.copy()
        )
        self._history["X_dot"].append(self.X_dot.copy())
        self._history["X_ddot"].append(self.X_ddot.copy())
        self._history["motor_targets"].append([m.target_value for m in self.motors])
        self._history["motor_velocities"].append([m.velocity for m in self.motors])

        kin_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for p in self.points:
            p_id = id(p)
            v_p = self.get_velocity(p)
            a_p = self.get_acceleration(p)
            self._history["p"][p_id].append(p.array.copy())
            self._history["v"][p_id].append(v_p)
            self._history["a"][p_id].append(a_p)
            kin_map[p_id] = (v_p, a_p)

        for j in self.joints:
            j_id = id(j)
            j_data = j.get_state(kin=kin_map)
            for key in j.STATE_KEYS:
                self._history["joints"][j_id][key].append(j_data[key])

        for m in self.motors:
            m_id = id(m)
            m_data = m.get_state()
            for key in m.STATE_KEYS:
                self._history["motors"][m_id][key].append(m_data[key])

    ### Mechanism solver ###

    def _update_positions(self, X: np.ndarray) -> None:
        for i, point in enumerate(self.moving_points):
            point.x = float(X[2 * i])
            point.y = float(X[2 * i + 1])

    def constraint_equations(self, X: np.ndarray) -> list[float]:
        """Evaluate the global constraint residual vector `Phi(X, t)`.

        Updates moving point coordinates to `X`, then concatenates rigid-body,
        joint, motor, and ground residuals in deterministic order.

        Args:
            X (np.ndarray): Generalized coordinate vector of shape `(2*n_moving,)` [m].

        Returns:
            list[float]: Scalar constraint residuals `Phi(X, t)`.
        """
        self._update_positions(X)
        residuals: list[float] = []

        # 1. Rigid-body internal constraints for each structure
        for st in self.structures:
            residuals.extend(st.equations())

        # 2. Kinematic joint constraints
        for joint in self.joints:
            residuals.extend(joint.equations())

        # 3. Motor driving constraints
        for motor in self.motors:
            residuals.extend(motor.equations())

        # 4. Ground anchor constraints
        residuals.extend(self.ground.equations())

        return residuals

    def solve(self, tolerance: float | None = None) -> bool:
        """Solve `Phi(X, t) = 0` for the current motor targets using Levenberg-Marquardt.

        Falls back to re-solving from `X0` if the warm-started solve stalls near
        a kinematic singularity. On convergence, updates `X`, `X_dot`, and `X_ddot`.

        Args:
            tolerance (float | None, optional): Residual infinity-norm threshold.
                Defaults to `self.tolerance`.

        Returns:
            bool: `True` if converged with `max(|Phi|) < tolerance`, else `False`.
        """
        tolerance = tolerance or self.tolerance

        X = self.X if self.X is not None else self.X0
        sol = optimize.least_squares(self.constraint_equations, X, method="lm")

        max_residuals = float(np.max(np.abs(sol.fun))) if len(sol.fun) > 0 else 0.0
        if sol.success and max_residuals < tolerance:
            self.X = sol.x
            self._update_positions(self.X)
            self._compute_kinematics(sol.jac)
            self.is_solved = True
            return True

        # Retry from the known-good initial configuration X0 if stuck near a singularity
        if self.X is not None:
            sol_init = optimize.least_squares(
                self.constraint_equations, self.X0, method="lm"
            )
            max_residuals_init = (
                float(np.max(np.abs(sol_init.fun))) if len(sol_init.fun) > 0 else 0.0
            )
            if sol_init.success and max_residuals_init < tolerance:
                self.X = sol_init.x
                self._update_positions(self.X)
                self._compute_kinematics(sol_init.jac)
                self.is_solved = True
                return True

        self._update_positions(X)
        self.X_dot = np.zeros_like(self.X0)
        self.X_ddot = np.zeros_like(self.X0)
        self.is_solved = False
        return False

    def _rhs_dt(self) -> np.ndarray:
        """Build the d(Phi)/dt vector in the same order as constraint_equations."""
        dt_vec: list[float] = []

        # 1. Structures (time-independent)
        for st in self.structures:
            dt_vec.extend([0.0] * len(st.equations()))

        # 2. Joints (time-independent)
        for joint in self.joints:
            dt_vec.extend([0.0] * len(joint.equations()))

        # 3. Motors (time-dependent)
        for motor in self.motors:
            dt_vec.extend(motor.dt_equations())

        # 4. Ground (time-independent)
        dt_vec.extend([0.0] * len(self.ground.equations()))

        return np.array(dt_vec, dtype=float)

    def _rhs_d2t(self) -> np.ndarray:
        """Build the d²(Phi)/dt² vector."""
        d2t_vec: list[float] = []

        for st in self.structures:
            d2t_vec.extend([0.0] * len(st.equations()))
        for joint in self.joints:
            d2t_vec.extend([0.0] * len(joint.equations()))
        for motor in self.motors:
            d2t_vec.extend(motor.d2t_equations())

        d2t_vec.extend([0.0] * len(self.ground.equations()))

        return np.array(d2t_vec, dtype=float)

    def _compute_kinematics(self, J: np.ndarray) -> None:
        """Compute velocities X_dot and accelerations X_ddot using Jacobian J."""
        if self.X is None or len(self.X) == 0:
            return

        # 1. Velocities: J * X_dot = -d(Phi)/dt
        rhs_v = -self._rhs_dt()
        self.X_dot, _, _, _ = np.linalg.lstsq(J, rhs_v, rcond=None)

        # 2. Accelerations: J * X_ddot = -(J_dot * X_dot + d²(Phi)/dt²)
        # Convective term J_dot * X_dot = (Phi(X + eps*X_dot) - 2*Phi(X) + Phi(X - eps*X_dot)) / eps²
        eps = 1e-6
        X_save = self.X.copy()
        phi_0 = np.array(self.constraint_equations(X_save), dtype=float)
        phi_plus = np.array(
            self.constraint_equations(X_save + eps * self.X_dot), dtype=float
        )
        phi_minus = np.array(
            self.constraint_equations(X_save - eps * self.X_dot), dtype=float
        )
        self._update_positions(X_save)

        j_dot_x_dot = (phi_plus - 2.0 * phi_0 + phi_minus) / (eps**2)
        rhs_a = -(j_dot_x_dot + self._rhs_d2t())
        self.X_ddot, _, _, _ = np.linalg.lstsq(J, rhs_a, rcond=None)

    ### Simulation management ###

    def _step_simulate(self, step: int, dt: float) -> None:
        """Execute one simulation step (motors + solver + recording)."""
        if step > 0:
            for motor in self.motors:
                motor.update(dt)

        if not self.solve() and not self._stop_on_block and step > 0 :
            for motor in self.motors:
                motor.update(dt, blocked=True)
            self.solve()

        self._record_step(step * dt)

    def simulate(
        self,
        dt: float = 0.05,
        frames: int = 200,
        stop_on_block: bool = True,
        reset: bool = True,
    ) -> dict[str, Any]:
        """Simulate the mechanism over `frames` time steps without rendering and store history."""
        self._stop_on_block = stop_on_block
        self._init_history()

        if reset:
            self.X = None
            self._update_positions(self.X0)
            for motor in self.motors:
                motor.reset()

        steps_iter = tqdm(
            range(frames),
            desc=f"Simulation ({self.name})",
            unit="step",
        )

        for step in steps_iter:
            self._step_simulate(step, dt)

        self._is_simulated = True
        self._simulate_params = (dt, frames, stop_on_block)
        return self._history

    ### Display & rendering ###

    def _apply_frame_state(self, frame: int) -> int:
        """Restore the full mechanism state at `frame` (supports negative indices)."""
        n_frames = len(self._history["t"])
        if n_frames == 0:
            raise RuntimeError(
                "No recorded data: run simulate() or animate() first."
            )

        if frame < 0:
            frame += n_frames
        if not (0 <= frame < n_frames):
            raise IndexError(f"Frame {frame} out of bounds [0, {n_frames - 1}].")

        self.X = self._history["X"][frame]
        self.X_dot = self._history["X_dot"][frame]
        self.X_ddot = self._history["X_ddot"][frame]
        self.is_solved = self._history["solved"][frame]
        self._update_positions(self.X)

        for motor, target_val, vel_val in zip(
            self.motors,
            self._history["motor_targets"][frame],
            self._history["motor_velocities"][frame],
        ):
            motor.target_value = target_val
            motor.velocity = vel_val

        return frame

    def _configure_display(
        self,
        show_labels: Point2D | Structure2D | Sequence[Point2D | Structure2D] | bool = False,
        show_trajectories: Point2D | Sequence[Point2D] | bool = False,
        show_vectors: Point2D | Sequence[Point2D] | bool | None = None,
        vectors_value: VECTORS_VALUE | Sequence[VECTORS_VALUE] | ALL = "all",
        vectors_component: COMPONENT | Sequence[COMPONENT] | ALL = "norm",
        vectors_scales_v: float = 0.0,
        vectors_scales_a: float = 0.0,
    ) -> None:
        """Configure display options (labels, trajectories, vectors)."""
        # 1. Labels
        if show_labels is True:
            self._label_points = (*self.moving_points, *self.structures)
        elif show_labels:
            if isinstance(show_labels, (Point2D, Structure2D)):
                self._label_points = (show_labels,)
            else:
                self._label_points = tuple(show_labels)
        else:
            self._label_points = None

        # 2. Trajectories
        if show_trajectories is True:
            self._trajectory_points = tuple(self.moving_points)
        elif show_trajectories:
            self._trajectory_points = self._normalize_points(show_trajectories)
        else:
            self._trajectory_points = None

        # 3. Vectors
        if show_vectors is True:
            self._vectors_points = tuple(self.moving_points)
        elif show_vectors:
            self._vectors_points = self._normalize_points(show_vectors)
        else:
            self._vectors_points = None

        if self._vectors_points is not None:
            self._vectors_values = self._normalize_options(vectors_value, VECTORS_VALUE)
            self._vectors_components = self._normalize_options(
                vectors_component, COMPONENT
            )
            self._vectors_scales = (vectors_scales_v, vectors_scales_a)
        else:
            self._vectors_values = None
            self._vectors_components = None
            self._vectors_scales = (0.0, 0.0)

    def draw(
        self,
        ax: plt.Axes | None = None,
        frame: int | None = None,
        joint_radius: float | None = None,
        show_labels: Point2D | Structure2D | Sequence[Point2D | Structure2D] | bool = False,
        show_trajectories: Point2D | Sequence[Point2D] | bool = False,
        show_vectors: Point2D | Sequence[Point2D] | bool | None = None,
        vectors_value: VECTORS_VALUE | Sequence[VECTORS_VALUE] | ALL = "all",
        vectors_component: COMPONENT | Sequence[COMPONENT] | ALL = "norm",
        vectors_scales_v: float = 0.0,
        vectors_scales_a: float = 0.0,
        from_animate: bool = False,
    ) -> plt.Axes:
        """Draw the mechanism in its current state or at a given `frame`."""
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 7))

        joint_radius = joint_radius or self.joint_radius

        if not from_animate:
            self._configure_display(
                show_labels=show_labels,
                show_trajectories=show_trajectories,
                show_vectors=show_vectors,
                vectors_value=vectors_value,
                vectors_component=vectors_component,
                vectors_scales_v=vectors_scales_v,
                vectors_scales_a=vectors_scales_a,
            )

        resolved_frame: int | None = None
        if frame is not None:
            resolved_frame = self._apply_frame_state(frame)

        # 1. Geometry (structures, ground, joints)
        for structure in self.structures:
            structure.draw(ax)

        self.ground.draw(ax)

        for joint in self.joints:
            joint.draw(ax, joint_radius)

        # 2. Trajectories (up to `resolved_frame` if specified, otherwise full)
        if self._trajectory_points is not None:
            self._plot_trajectories(ax, *self._trajectory_points, max_frame=resolved_frame)

        # 3. Labels
        if self._label_points:
            self._draw_labels(ax)

        # 4. Velocity / acceleration vectors
        if self._vectors_points:
            self._draw_vectors(
                ax,
                points=self._vectors_points,
                scale_v=self._vectors_scales[0],
                scale_a=self._vectors_scales[1],
            )

        # 5. Blocking alert
        if not self.is_solved:
            self._draw_error_badge(ax)

        # 6. Automatic layout for static user calls
        if not from_animate:
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.3)
            ax.autoscale_view()

        return ax

    def _draw_error_badge(self, ax: plt.Axes) -> plt.Axes:
        # 1. Warning triangle icon (normalized axes coordinates 0..1)
        ax.text(
            0.04,
            0.95,
            "⚠",
            transform=ax.transAxes,
            fontsize=18,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=100,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "#D32F2F",
                "edgecolor": "#B71C1C",
                "linewidth": 1.5,
            },
        )

        targets = []
        for idx, m in enumerate(self.motors, start=1):
            if hasattr(m, "target_angle"):
                targets.append(f"M{idx}: {np.degrees(m.target_angle) % 360:.1f}°")
            elif hasattr(m, "target_length"):
                targets.append(f"M{idx}: {m.target_length:.2f}")
        detail = f" ({', '.join(targets)})" if targets else ""

        # 2. Explanatory message next to the icon
        ax.text(
            0.09,
            0.95,
            f"Unresolvable mechanism\n{detail}",
            transform=ax.transAxes,
            fontsize=9.5,
            fontweight="bold",
            color="#B71C1C",
            ha="left",
            va="center",
            zorder=100,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "#FFEBEE",
                "edgecolor": "#D32F2F",
                "linewidth": 1.5,
                "alpha": 0.95,
            },
        )

        return ax

    def _draw_labels(self, ax: plt.Axes) -> plt.Axes:
        """Draw point and structure labels on the plot."""

        for label in self._label_points:
            if isinstance(label, Point2D):
                if label.name:
                    ax.annotate(
                        label.name,
                        xy=(label.x, label.y),
                        xytext=(5, 5),
                        textcoords="offset points",
                        fontsize=9,
                        fontweight="bold",
                        color="#222222",
                        zorder=50,
                    )
            elif isinstance(label, Structure2D):
                if label.name and len(label.points) > 0:
                    gx = float(np.mean([p.x for p in label.points]))
                    gy = float(np.mean([p.y for p in label.points]))
                    ax.annotate(
                        label.name,
                        xy=(gx, gy),
                        xytext=(0, -12),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8.5,
                        fontstyle="italic",
                        color=label.color,
                        bbox={
                            "boxstyle": "round,pad=0.2",
                            "facecolor": "white",
                            "edgecolor": label.color,
                            "alpha": 0.85,
                        },
                        zorder=45,
                    )
            else:
                raise TypeError(f"{label} is not a Point2D or Structure2D")

        return ax

    def _compute_vector_scales(self, target_ratio: float = 1) -> tuple[float, float]:
        """Compute visual arrow scale factors (scale_v, scale_a) from mechanism size."""
        lengths = [seg.length for st in self.structures for seg in st.segments]
        lengths.extend(seg.length for seg in self.ground.structure.segments)
        ref_size = max(lengths) if lengths else 1.0
        max_arrow_len = target_ratio * ref_size

        if len(self._history["t"]) > 0 and len(self.moving_points) > 0:
            all_vel = np.concatenate(
                [np.asarray(self._history["v"][id(p)]) for p in self._vectors_points],
                axis=0,
            )
            all_acc = np.concatenate(
                [np.asarray(self._history["a"][id(p)]) for p in self._vectors_points],
                axis=0,
            )
            max_v = float(np.max(np.linalg.norm(all_vel, axis=1)))
            max_a = float(np.max(np.linalg.norm(all_acc, axis=1)))
        else:
            max_v = float(np.max(np.linalg.norm(self.X_dot.reshape(-1, 2), axis=1))) if len(self.X_dot) > 0 else 0.0
            max_a = float(np.max(np.linalg.norm(self.X_ddot.reshape(-1, 2), axis=1))) if len(self.X_ddot) > 0 else 0.0

        scale_v = (max_arrow_len / max_v) if max_v > 1e-12 else 0.0
        scale_a = (max_arrow_len / max_a) if max_a > 1e-12 else 0.0

        return scale_v, scale_a

    def _draw_vectors(
        self,
        ax: plt.Axes,
        points: Sequence[Point2D],
        scale_v: float = 0.0,
        scale_a: float = 0.0,
    ) -> plt.Axes:
        """Draw velocity and/or acceleration vectors at the selected points."""
        if scale_v == 0.0 or scale_a == 0.0:
            auto_sv, auto_sa = self._compute_vector_scales()
            scale_v = auto_sv if scale_v == 0.0 else scale_v
            scale_a = auto_sa if scale_a == 0.0 else scale_a

        show_v = "v" in self._vectors_values
        show_a = "a" in self._vectors_values

        for pt in points:
            pt_name = pt.name or "P"
            if show_v and scale_v > 0.0:
                vel = self.get_velocity(pt)
                if np.linalg.norm(vel) > 1e-9:
                    end_v = pt.array + scale_v * vel
                    xy_by_c = {
                        "x": (end_v[0], pt.y),
                        "y": (pt.x, end_v[1]),
                        "norm": (end_v[0], end_v[1]),
                    }
                    for c in self._vectors_components:
                        ax.annotate(
                            "",
                            xy=xy_by_c[c],
                            xytext=(pt.x, pt.y),
                            arrowprops={
                                "arrowstyle": "->,head_width=0.35,head_length=0.45",
                                "color": "darkorange",
                                "lw": 1.8,
                            },
                            zorder=60,
                        )
                        ax.text(
                            end_v[0],
                            end_v[1],
                            f"$\\vec{{v}}_{{{pt_name}}}$",
                            color="darkorange",
                            fontsize=9,
                            fontweight="bold",
                            zorder=61,
                        )

            if show_a and scale_a > 0.0:
                acc = self.get_acceleration(pt)
                if np.linalg.norm(acc) > 1e-9:
                    end_a = pt.array + scale_a * acc
                    xy_by_c = {
                        "x": (end_a[0], pt.y),
                        "y": (pt.x, end_a[1]),
                        "norm": (end_a[0], end_a[1]),
                    }
                    for c in self._vectors_components:
                        ax.annotate(
                            "",
                            xy=xy_by_c[c],
                            xytext=(pt.x, pt.y),
                            arrowprops={
                                "arrowstyle": "->,head_width=0.35,head_length=0.45",
                                "color": "crimson",
                                "lw": 1.8,
                            },
                            zorder=60,
                        )
                        ax.text(
                            end_a[0],
                            end_a[1],
                            f"$\\vec{{a}}_{{{pt_name}}}$",
                            color="crimson",
                            fontsize=9,
                            fontweight="bold",
                            zorder=61,
                        )

        return ax

    def _step_animate(
        self,
        frame: int,
        ax: plt.Axes,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
    ) -> list:
        ax.clear()
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(which="both", alpha=0.3)

        # 1. Restore state at `frame` and draw everything onto `ax`
        self.draw(ax, frame=frame, from_animate=True)

        # 2. Update secondary kinematics plots if enabled
        if self._kinematics_points is not None and self._kinematics_axes is not None:
            for i, pt in enumerate(self._kinematics_points):
                self._plot_kinematics(
                    axes=self._kinematics_axes[i],
                    point=pt,
                    max_frame=frame,
                    value=self._kinematics_values,
                    component=self._kinematics_components,
                )

        return []

    def animate(
        self,
        ax: plt.Axes,
        dt: float | None = None,
        frames: int | None = None,
        stop_on_block: bool | None = None,
        repeat: bool = True,
        show_labels: Point2D | Structure2D | Sequence[Point2D | Structure2D] | bool = False,
        show_trajectories: Point2D | Sequence[Point2D] | bool = False,
        show_kinematics: Point2D | Sequence[Point2D] | None = None,
        kinematics_value: KINEMATICS_VALUE | Sequence[KINEMATICS_VALUE] | ALL = "all",
        kinematics_component: COMPONENT | Sequence[COMPONENT] | ALL = "norm",
        show_vectors: Point2D | Sequence[Point2D] | bool | None = None,
        vectors_value: VECTORS_VALUE | Sequence[VECTORS_VALUE] | ALL = "all",
        vectors_component: COMPONENT | Sequence[COMPONENT] | ALL = "norm",
        vectors_scales_v: float = 0.0,
        vectors_scales_a: float = 0.0,
        force_simulate: bool = False,
    ) -> FuncAnimation:
        # 1. Simulation parameters (from cache or defaults)
        ref_dt, ref_frames, ref_stop_on_block = (
            self._simulate_params
            if (self._is_simulated and self._simulate_params is not None)
            else (0.05, 200, True)
        )
        dt = ref_dt if dt is None else dt
        frames = ref_frames if frames is None else frames
        stop_on_block = ref_stop_on_block if stop_on_block is None else stop_on_block

        if not self._is_simulated or (dt, frames, stop_on_block) != self._simulate_params or force_simulate:
            self.simulate(dt=dt, frames=frames, stop_on_block=stop_on_block)

        # 2. Shared display configuration
        self._configure_display(
            show_labels=show_labels,
            show_trajectories=show_trajectories,
            show_vectors=show_vectors,
            vectors_value=vectors_value,
            vectors_component=vectors_component,
            vectors_scales_v=vectors_scales_v,
            vectors_scales_a=vectors_scales_a,
        )

        # 3. Secondary kinematics plots
        if show_kinematics:
            self._kinematics_points = self._normalize_points(show_kinematics)
            self._kinematics_values = self._normalize_options(
                kinematics_value, KINEMATICS_VALUE
            )
            self._kinematics_components = self._normalize_options(
                kinematics_component, COMPONENT
            )
            nb_subplots = len(self._kinematics_values)
            list_axes_kin: list[np.ndarray] = []
            for _ in self._kinematics_points:
                fig_kin, axes_kin = plt.subplots(
                    nb_subplots, 1, figsize=(8, 7), sharex=True
                )
                list_axes_kin.append(np.atleast_1d(axes_kin))
                fig_kin.show()
            self._kinematics_axes = np.asarray(list_axes_kin)
        else:
            self._kinematics_points = None
            self._kinematics_values = None
            self._kinematics_components = None
            self._kinematics_axes = None

        # 4. Global mechanism bounding box across the entire simulation
        lengths = [seg.length for st in self.structures for seg in st.segments]
        lengths.extend(seg.length for seg in self.ground.structure.segments)
        margin = max(lengths)

        all_pos = np.concatenate(
            [np.asarray(self._history["p"][id(p)]) for p in self.points], axis=0
        )
        xlim = (
            float(np.min(all_pos[:, 0])) - margin,
            float(np.max(all_pos[:, 0])) + margin,
        )
        ylim = (
            float(np.min(all_pos[:, 1])) - margin,
            float(np.max(all_pos[:, 1])) + margin,
        )

        return FuncAnimation(
            ax.get_figure(),
            self._step_animate,
            frames=len(self._history["t"]),
            fargs=(ax, xlim, ylim),
            interval=int(dt * 1000),
            repeat=repeat,
        )

    def _extract_kinematics_series(
        self,
        point: Point2D,
        max_frame: int | None = None,
        value: tuple[KINEMATICS_VALUE] = ("p", "v", "a"),
        component: tuple[COMPONENT] = ("norm",),
    ) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
        """Extract (t, p, v, a) time series from history for a given point."""
        if len(self._history["t"]) == 0:
            raise RuntimeError("No recorded data: run simulate() or animate() first.")

        end = len(self._history["t"]) if max_frame is None else max_frame + 1

        point_series: dict[str, dict[str, np.ndarray]] = {}
        point_series["t"] = np.array(self._history["t"][:end])
        p_id = id(point)
        for v in value:
            point_series[v] = {}
            arr = np.array(self._history[v][p_id][:end])
            for c in component:
                if c == "x":
                    point_series[v][c] = arr[:, 0]
                elif c == "y":
                    point_series[v][c] = arr[:, 1]
                elif c == "norm":
                    point_series[v][c] = np.linalg.norm(arr, axis=1)
                else:
                    raise ValueError(f"{c} is not a valid component")

        return point_series

    def _plot_trajectories(
        self,
        ax: plt.Axes,
        *points: Point2D,
        color: str | None = None,
        max_frame: int | None = None,
    ) -> plt.Axes:
        if len(self._history["t"]) == 0:
            raise RuntimeError(
                "No recorded data: run simulate() or animate() first."
            )

        end = len(self._history["t"]) if max_frame is None else max_frame + 1
        targets = points if len(points) > 0 else tuple(self.moving_points)
        for pt in targets:
            pid = id(pt)
            if pid in self._history["p"] and end > 1:
                traj = np.array(self._history["p"][pid][:end])
                ax.plot(
                    traj[:, 0],
                    traj[:, 1],
                    linestyle="--",
                    linewidth=1.3,
                    color=color,
                    label=f"Trajectory {pt.name or 'P'}",
                )
        return ax

    def _plot_kinematics(
        self,
        axes: Sequence[plt.Axes],
        point: Point2D,
        max_frame: int | None = None,
        value: tuple[KINEMATICS_VALUE] = ("p", "v", "a"),
        component: tuple[COMPONENT] = ("norm",),
    ) -> np.ndarray:
        """Update position, velocity, and acceleration curves on `axes`."""
        ax_arr = np.asarray(axes)
        if len(self._history["t"]) == 0:
            return ax_arr

        series_point = self._extract_kinematics_series(
            point=point, max_frame=max_frame, value=value, component=component
        )
        pt_name = point.name or "P"

        label_value = {"p": "Position", "v": "Velocity", "a": "Acceleration"}

        ax_arr: list[plt.Axes]
        for sub_ax in ax_arr:
            sub_ax.clear()
            sub_ax.grid(True, alpha=0.3)

        for i, v in enumerate(value):
            for c in component:
                ax_arr[i].plot(
                    series_point["t"],
                    series_point[v][c],
                    color=COMPONENT_COLOR[c],
                    linewidth=1.8,
                    label=f"{label_value[v]}: {pt_name}_{c}(t)",
                )
                ax_arr[i].set_ylabel(f"{label_value[v]}")
                ax_arr[i].legend(loc="upper right")

        ax_arr[-1].set_xlabel("Time [s]")

        fig = ax_arr[0].get_figure()
        fig.suptitle(f"Kinematics of {pt_name} (component: {component})")
        fig.canvas.draw_idle()

        return ax_arr

    def show_trajectory(
        self,
        *points: Point2D,
        ax: plt.Axes | None = None,
        show_labels: bool = False,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Display recorded trajectories after simulation."""
        traj_arg: Sequence[Point2D] | bool = points if len(points) > 0 else True
        ax = self.draw(
            ax=ax,
            show_labels=show_labels,
            show_trajectories=traj_arg,
        )
        ax.legend()
        return ax.get_figure(), ax

    def show_kinematics(
        self,
        point: Point2D,
        axes: Sequence[plt.Axes] | None = None,
        value: Sequence[KINEMATICS_VALUE] | ALL = "all",
        component: COMPONENT = "norm",
    ) -> tuple[plt.Figure, np.ndarray]:
        """Display position, velocity, and acceleration curves after simulation."""
        if len(self._history["t"]) == 0:
            raise RuntimeError("No recorded data: run simulate() or animate() first.")

        value = self._normalize_options(value, KINEMATICS_VALUE)
        component = self._normalize_options(component, COMPONENT)

        if axes is None:
            nb_subplots = 3 if value == "all" else len(value)
            fig, ax_arr = plt.subplots(nb_subplots, 1, figsize=(8, 7), sharex=True)
            ax_arr = np.atleast_1d(ax_arr)
        else:
            ax_arr = np.atleast_1d(axes)
            fig = ax_arr[0].get_figure()

        self._plot_kinematics(ax_arr, point, value=value, component=component)
        return fig, ax_arr

    ### Point velocity & acceleration accessors ###

    def get_velocity(self, point: Point2D) -> np.ndarray:
        """Return velocity vector [vx, vy] of a point in the mechanism."""
        if any(point is p for p in self.fixed_points):
            return np.array([0.0, 0.0])
        idx = next(i for i, p in enumerate(self.moving_points) if p is point)
        return self.X_dot[2 * idx : 2 * idx + 2].copy()

    def get_acceleration(self, point: Point2D) -> np.ndarray:
        """Return acceleration vector [ax, ay] of a point in the mechanism."""
        if any(point is p for p in self.fixed_points):
            return np.array([0.0, 0.0])
        idx = next(i for i, p in enumerate(self.moving_points) if p is point)
        return self.X_ddot[2 * idx : 2 * idx + 2].copy()

    ### Serialization ###

    def to_json(self, path: str | Path) -> None:
        from .serialization import save_mechanism_json

        save_mechanism_json(self, path)

    @classmethod
    def from_json(cls, path: str | Path) -> Mechanism:
        from .serialization import load_mechanism_json

        return load_mechanism_json(path)

    ### CSV export ###

    def simulate_to_csv(
        self,
        path: str | Path,
        points: list[Point2D] | bool = True,
        joints: list[Joint] | bool = True,
        motors: list[Motor] | bool = True,
        value_kinematics: Sequence[KINEMATICS_VALUE] | ALL = "all",
        value_component: Sequence[COMPONENT] | ALL = "all",
        value_joints: Sequence[JOINT_VALUE] | ALL = "all",
        value_motors: Sequence[MOTOR_VALUE] | ALL = "all",
        delimiter: str = ";",
    ) -> None:
        if len(self._history["t"]) == 0:
            raise RuntimeError(
                "No recorded data: run simulate() or animate() first."
            )

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Select points to export
        if points is True:
            points: list[Point2D] = self.points
        elif not points:
            points = False
        elif isinstance(points, Point2D):
            points = [points]
        elif isinstance(points, (list, tuple)):
            pass
        else:
            raise TypeError("Invalid points selection")

        # Select joints to export
        if joints is True:
            joints: list[Joint] = self.joints
        elif not joints:
            joints = False
        elif isinstance(joints, Joint):
            joints = [joints]
        elif isinstance(joints, (list, tuple)):
            pass
        else:
            raise TypeError("Invalid joints selection")

        # Select motors to export
        if motors is True:
            motors: list[Motor] = self.motors
        elif not motors:
            motors = False
        elif isinstance(motors, Motor):
            motors = [motors]
        elif isinstance(motors, (list, tuple)):
            pass
        else:
            raise TypeError("Invalid motors selection")

        # Select columns for Points / Joints / Motors
        value_points: list[str] = []
        if points:
            kin_opts = self._normalize_options(value_kinematics, KINEMATICS_VALUE)
            comp_opts = self._normalize_options(value_component, COMPONENT)

            if "p" in kin_opts:
                value_points.extend([c for c in ("x", "y") if c in comp_opts])
            if "v" in kin_opts:
                value_points.extend([f"v{c}" for c in ("x", "y", "norm") if c in comp_opts])
            if "a" in kin_opts:
                value_points.extend([f"a{c}" for c in ("x", "y", "norm") if c in comp_opts])

            if not value_points:
                raise ValueError(
                    "The combination of `value_kinematics` and `value_component` selects no columns."
                )

        allowed_joints: list[str] = []
        if joints:
            raw_joints = list(self._normalize_options(value_joints, JOINT_VALUE))
            for item in raw_joints:
                if item == "center":
                    allowed_joints.extend(["x", "y"])
                else:
                    allowed_joints.append(item)

        allowed_motors: list[str] = []
        if motors:
            allowed_motors = list(self._normalize_options(value_motors, MOTOR_VALUE))

        # 1. Build CSV header rows
        headers: list[list[str]] = [["", ""], ["t", "solved"]]
        if points:
            len_pt_cols = len(value_points)
            for i, pt in enumerate(points):
                pt_name = pt.name or f"P_{i}"
                headers[0].append(pt_name)
                headers[0].extend([""] * (len_pt_cols - 1))
                headers[1].extend(value_points)

        if joints:
            joint_cols: dict[int, list[str]] = {}
            for i, j in enumerate(joints):
                available_keys: list[str] = []
                for k in j.STATE_KEYS:
                    if k == "center":
                        available_keys.extend(["x", "y"])
                    else:
                        available_keys.append(k)

                cols = [k for k in available_keys if k in allowed_joints]
                joint_cols[id(j)] = cols
                if cols:
                    j_name = f"{j.__class__.__name__}_{i}"
                    headers[0].append(j_name)
                    headers[0].extend([""] * (len(cols) - 1))
                    headers[1].extend(cols)

        if motors:
            motor_cols: dict[int, list[str]] = {}
            for i, m in enumerate(motors):
                cols = [k for k in m.STATE_KEYS if k in allowed_motors]
                motor_cols[id(m)] = cols
                if cols:
                    m_name = f"{m.__class__.__name__}_{i}"
                    headers[0].append(m_name)
                    headers[0].extend([""] * (len(cols) - 1))
                    headers[1].extend(cols)

        # 2. Prepare data series
        n_steps = len(self._history["t"])

        if points:
            series_points: dict[int, dict[str, np.ndarray]] = {}
            for pt in points:
                p_id = id(pt)
                p = np.array(self._history["p"][p_id], dtype=float)
                v = np.array(self._history["v"][p_id], dtype=float)
                a = np.array(self._history["a"][p_id], dtype=float)

                series_points[p_id] = {
                    "x": p[:, 0],
                    "y": p[:, 1],
                    "vx": v[:, 0],
                    "vy": v[:, 1],
                    "vnorm": np.linalg.norm(v, axis=1),
                    "ax": a[:, 0],
                    "ay": a[:, 1],
                    "anorm": np.linalg.norm(a, axis=1),
                }

        if joints:
            series_joints: dict[int, dict[str, np.ndarray]] = {}
            for j in joints:
                j_id = id(j)
                j_hist = self._history["joints"][j_id]
                j_series: dict[str, np.ndarray] = {}
                for k in j.STATE_KEYS:
                    if k == "center":
                        c = np.asarray(j_hist["center"], dtype=float)
                        j_series["x"] = c[:, 0]
                        j_series["y"] = c[:, 1]
                    else:
                        j_series[k] = np.asarray(j_hist[k], dtype=float)
                series_joints[j_id] = j_series

        if motors:
            series_motors: dict[int, dict[str, np.ndarray]] = {}
            for m in motors:
                m_id = id(m)
                m_hist = self._history["motors"][m_id]
                series_motors[m_id] = {
                    k: np.asarray(m_hist[k], dtype=float) for k in m.STATE_KEYS
                }

        # 3. Write rows
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter=delimiter)
            writer.writerows(headers)

            for i in range(n_steps):
                row: list[str | int | bool] = [
                    self._history["t"][i],
                    self._history["solved"][i],
                ]
                if points:
                    for pt in points:
                        pt_data = series_points[id(pt)]
                        for v in value_points:
                            row.append(pt_data[v][i])

                if joints:
                    for j in joints:
                        j_id = id(j)
                        j_data = series_joints[j_id]
                        for col in joint_cols[j_id]:
                            row.append(j_data[col][i])

                if motors:
                    for m in motors:
                        m_id = id(m)
                        m_data = series_motors[m_id]
                        for col in motor_cols[m_id]:
                            row.append(m_data[col][i])

                writer.writerow(row)

    ### Parameter normalization helpers ###

    @staticmethod
    def _normalize_options(
        value: str | Sequence[str],
        literal_type: Any,
    ) -> tuple[str, ...]:
        allowed = get_args(literal_type)

        if value == "all":
            return tuple(allowed)

        if isinstance(value, str):
            if value in allowed:
                return (value,)
            if value and all(v in allowed for v in value):
                return tuple(value)
            raise ValueError(
                f"Invalid value: {value!r} (expected: {allowed} or 'all')"
            )

        items = tuple(value)
        if not items or any(item not in allowed for item in items):
            raise ValueError(
                f"Invalid value: {value!r} (expected: {allowed} or 'all')"
            )
        return items

    @staticmethod
    def _normalize_points(points: Point2D | Sequence[Point2D]) -> tuple[Point2D, ...]:
        return (points,) if isinstance(points, Point2D) else tuple(points)


if __name__ == "__main__":
    pass
