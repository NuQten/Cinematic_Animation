# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/joints.py                               #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Wednesday, 09 December 2026 10:17:23 PM    #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 07:34:11 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""2D kinematic joint models, constraint residuals, state extractors, and rendering."""

from __future__ import annotations

from abc import ABC, abstractmethod
from math import atan2, degrees, pi
from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches, transforms

from .constants import JOINT_RADIUS, Colors, JointName, ZOrder
from .errors import JunctionError
from .geometry import (
    Ground2D,
    Point2D,
    Segment2D,
    Structure2D,
    cross_2d,
    to_structure2d,
)


def _segment_kinematics(
    seg: Segment2D,
    kin: dict[int, tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    """Compute angular velocity and acceleration of a rigid segment from endpoint kinematics.

    Uses the rigid-body relations `omega = (r x dv) / ||r||^2` and
    `alpha = (r x da) / ||r||^2` where `r = P2 - P1`.

    Args:
        seg (Segment2D): Rigid segment.
        kin (dict[int, tuple[np.ndarray, np.ndarray]]): Map from `id(Point2D)` to
            `(velocity, acceleration)`, each of shape `(2,)` [m/s, m/s^2].

    Returns:
        tuple[float, float]: `(omega, alpha)` angular velocity [rad/s] and
            angular acceleration [rad/s^2].
    """
    v1, a1 = kin[id(seg.point1)]
    v2, a2 = kin[id(seg.point2)]

    dx = seg.point2.x - seg.point1.x
    dy = seg.point2.y - seg.point1.y
    L2 = dx**2 + dy**2
    if L2 < 1e-16:
        return 0.0, 0.0

    dv = v2 - v1
    da = a2 - a1
    omega = float((dx * dv[1] - dy * dv[0]) / L2)
    alpha = float((dx * da[1] - dy * da[0]) / L2)
    return omega, alpha


class Joint(ABC):
    """Abstract base class for 2D kinematic joints between two rigid structures.

    Attributes:
        STATE_KEYS (ClassVar[list[str]]): Keys returned by `get_state()`.
        structure1 (Structure2D): First connected structure.
        structure2 (Structure2D): Second connected structure.
        dof_matrix (np.ndarray): 3x2 binary DOF table `[[Tx, Rx], [Ty, Ry], [Tz, Rz]]`.
    """

    STATE_KEYS: ClassVar[list[str]]

    def __init__(
        self,
        structure1: Structure2D | Segment2D,
        structure2: Structure2D | Segment2D,
        dof_matrix: np.ndarray,
    ) -> None:
        """Initialize a kinematic joint between two distinct structures.

        Args:
            structure1 (Structure2D | Segment2D): First structure or segment.
            structure2 (Structure2D | Segment2D): Second structure or segment.
            dof_matrix (np.ndarray): Binary array of shape `(3, 2)` encoding free DOFs.

        Raises:
            ValueError: If `structure1` and `structure2` resolve to the same structure.
        """
        self.structure1 = to_structure2d(structure1)
        self.structure2 = to_structure2d(structure2)

        if self.structure1 == self.structure2:
            raise ValueError("The two structures must be distinct")

        self.dof_matrix = dof_matrix
        # 0: Constrained / 1: Free
        # (Tx, Rx)
        # (Ty, Ry)
        # (Tz, Rz)

    @property
    def num_dof(self) -> int:
        """Total number of unconstrained degrees of freedom."""
        return np.sum(self.dof_matrix)

    def __str__(self) -> str:
        """Return a human-readable summary of the joint."""
        return f"{self.__class__.__name__} between {self.structure1.name} and {self.structure2.name} at {self.center.name}"

    @property
    @abstractmethod
    def center(self) -> Point2D | None:
        """Return the center point of the joint."""

    @abstractmethod
    def equations(self) -> list[float]:
        """Return scalar constraint residuals for the joint (must vanish at equilibrium)."""

    @abstractmethod
    def draw(self, ax: plt.Axes, joint_radius: float | None) -> plt.Axes:
        """Render the joint symbol onto Matplotlib `Axes`."""

    @abstractmethod
    def get_state(self) -> dict[str, float | np.ndarray]:
        """Return the current kinematic state dictionary for this joint."""

class RevoluteJoint2D(Joint):
    """2D revolute (pin) joint allowing relative rotation `Rz` at a shared point.

    Attributes:
        point1 (Point2D): Coincident anchor point on `structure1`.
        point2 (Point2D): Coincident anchor point on `structure2`.
    """

    STATE_KEYS: ClassVar[list[str]] = ["center", "angle", "omega", "alpha"]

    def __init__(
        self,
        structure1: Ground2D | Structure2D | Segment2D,
        structure2: Structure2D | Segment2D,
        point1: Point2D,
        point2: Point2D | None = None,
    ) -> None:
        """Initialize a 2D revolute joint at coincident points `point1` and `point2`.

        Args:
            structure1 (Ground2D | Structure2D | Segment2D): First structure.
            structure2 (Structure2D | Segment2D): Second structure.
            point1 (Point2D): Joint point belonging to `structure1`.
            point2 (Point2D | None, optional): Joint point belonging to `structure2`.
                Defaults to `point1` when shared.

        Raises:
            JunctionError: If points do not belong to their respective structures
                or are not initially coincident.
        """
        # In 2D: locks Tx, Ty; allows Rz
        dof_matrix = np.array(
            [
                [0, 0],  # Tx, Rx
                [0, 0],  # Ty, Ry
                [0, 1],  # Tz, Rz
            ]
        )

        super().__init__(structure1, structure2, dof_matrix)

        # If a single point is passed, it is shared between both structures
        p1 = point1
        p2 = point2 if point2 is not None else point1

        if p1 not in self.structure1:
            raise JunctionError(f"Point {p1} does not belong to structure 1")
        if p2 not in self.structure2:
            raise JunctionError(f"Point {p2} does not belong to structure 2")
        if p1 != p2:
            raise JunctionError(
                "Revolute joint points must be initially coincident"
            )

        self.point1 = p1
        self.point2 = p2

        u1 = self.structure1.segments[0].direction_vector
        u2 = self.structure2.segments[0].direction_vector
        self._initial_angle = atan2(cross_2d(u1, u2), float(u1 @ u2))

    @property
    def center(self) -> Point2D:
        """Joint center `Point2D`."""
        return self.point1

    @property
    def relative_angle(self) -> float:
        """Relative rotation angle of `structure2` w.r.t. `structure1` in `[-pi, pi)` [rad]."""
        u1 = self.structure1.segments[0].direction_vector
        u2 = self.structure2.segments[0].direction_vector
        angle_now = atan2(cross_2d(u1, u2), float(u1 @ u2))
        relative_angle = (angle_now - self._initial_angle + pi) % (2 * pi) - pi

        return relative_angle

    def equations(self) -> list[float]:
        """Evaluate point-coincidence residuals `[x1 - x2, y1 - y2]` [m].

        Returns:
            list[float]: Two scalar position residuals [m].
        """
        return [self.point1.x - self.point2.x, self.point1.y - self.point2.y]

    def draw(self, ax: plt.Axes, joint_radius: float = JOINT_RADIUS) -> plt.Axes:
        """Render concentric revolute-joint circles onto Matplotlib `Axes`.

        Args:
            ax (plt.Axes): Target Matplotlib axes.
            joint_radius (float, optional): Outer circle radius [m]. Defaults to `JOINT_RADIUS`.

        Returns:
            plt.Axes: The updated axes.
        """
        radius = joint_radius

        color1 = self.structure1.color
        color2 = self.structure2.color
        center = self.center

        # 1. Outer circle (structure 1)
        outer_circle = patches.Circle(
            (center.array), radius=radius, facecolor=color1, zorder=ZOrder.JOINT
        )
        ax.add_patch(outer_circle)

        # 2. White spacer ring between the two circles
        white_circle = patches.Circle(
            (center.array),
            radius=radius * 0.8,
            facecolor=Colors.WHITE,
            zorder=ZOrder.JOINT,
        )
        ax.add_patch(white_circle)

        # 3. Inner circle (structure 2) + segment linked to the pivot
        inner_circle = patches.Circle(
            (center.array), radius=radius * 0.6, facecolor=color2, zorder=ZOrder.JOINT
        )
        ax.add_patch(inner_circle)

        # 4. Segment stubs extending to the center point
        vectors_pt = []
        for segment in self.structure2.segments:
            if center in segment:
                if center == segment.point1:
                    vectors_pt.append((segment.direction_vector, False))
                else:
                    vectors_pt.append((segment.direction_vector, True))

        for u, minus in vectors_pt:
            if minus:
                x = [center.x - u[0] * radius, center.x]
                y = [center.y - u[1] * radius, center.y]
            else:
                x = [center.x + u[0] * radius, center.x]
                y = [center.y + u[1] * radius, center.y]

            ax.plot(x, y, color=color2, linewidth=2, zorder=ZOrder.JOINT_SEGMENT)

        return ax

    def get_state(self, kin: dict[int, tuple[np.ndarray, np.ndarray]] | None = None) -> dict[str, np.ndarray | float]:
        """Extract joint center, relative angle, angular velocity, and angular acceleration.

        Args:
            kin (dict[int, tuple[np.ndarray, np.ndarray]] | None, optional): Point
                kinematics map `{id(Point2D): (v, a)}`.

        Returns:
            dict[str, np.ndarray | float]: Keys `center` `(2,)` [m], `angle` [rad],
                `omega` [rad/s], `alpha` [rad/s^2].
        """
        omega, alpha = 0.0, 0.0
        if kin is not None:
            w1, a1 = _segment_kinematics(self.structure1.segments[0], kin)
            w2, a2 = _segment_kinematics(self.structure2.segments[0], kin)
            omega = w2 - w1
            alpha = a2 - a1

        return {
            "center": self.center.array,
            "angle": self.relative_angle,
            "omega": omega,
            "alpha": alpha,
        }

class PrismaticJoint2D(Joint):
    """2D prismatic (slider) joint allowing pure translation `Tx` along a guide segment.

    Attributes:
        rail_structure (Structure2D): Structure carrying the guide segment.
        moving_structure (Structure2D): Translating structure.
        guide_segment (Segment2D): Segment defining the translation axis.
        sliding_point (Point2D): Point on `moving_structure` constrained to the rail.
    """

    STATE_KEYS: ClassVar[list[str]] = ["center", "displacement", "velocity", "acceleration"]

    def __init__(
        self,
        rail_structure: Structure2D | Segment2D,
        moving_structure: Structure2D | Segment2D,
        guide_segment: Segment2D,
        sliding_point: Point2D,
    ) -> None:
        """Initialize a 2D prismatic joint along `guide_segment`.

        Args:
            rail_structure (Structure2D | Segment2D): Structure containing the rail.
            moving_structure (Structure2D | Segment2D): Sliding structure.
            guide_segment (Segment2D): Guide segment in `rail_structure`.
            sliding_point (Point2D): Point in `moving_structure` initially on the rail.

        Raises:
            ValueError: If `guide_segment` is not in `rail_structure`,
                `sliding_point` is not in `moving_structure`, or `sliding_point`
                is not collinear with `guide_segment`.
        """

        # In 2D: locks Ty, Rz; allows Tx
        dof_matrix = np.array(
            [
                [1, 0],  # Tx, Rx
                [0, 0],  # Ty, Ry
                [0, 0],  # Tz, Rz
            ]
        )

        super().__init__(rail_structure, moving_structure, dof_matrix)

        self.rail_structure = self.structure1
        self.moving_structure = self.structure2

        if guide_segment not in self.rail_structure:
            raise ValueError("The guide segment must belong to the rail structure")
        if sliding_point not in self.moving_structure:
            raise ValueError(
                "The sliding point must belong to the moving structure"
            )
        if not guide_segment.line.contains_point(sliding_point):
            raise ValueError(
                "The sliding point must be initially aligned on the rail"
            )

        self.guide_segment = guide_segment
        self.sliding_point = sliding_point
        self._initial_sliding_coords = sliding_point.array

        # Initial relative angle
        self._ref_moving_segment = self.structure2.segments[0]
        u_rail = self.guide_segment.direction_vector
        u_guide = self._ref_moving_segment.direction_vector
        dot0 = u_rail @ u_guide
        det0 = cross_2d(u_rail, u_guide)
        self._initial_theta = atan2(det0, dot0)

    @property
    def direction_vector(self) -> np.ndarray:
        """Unit direction vector u of the translation axis."""
        return self.guide_segment.direction_vector

    @property
    def normal_vector(self) -> np.ndarray:
        """Unit normal vector v (+90 deg relative to translation axis)."""
        return self.guide_segment.normal_vector

    @property
    def angle_from_ux(self) -> float:
        """Inclination angle of the prismatic axis relative to +x."""
        u = self.direction_vector
        return atan2(u[1], u[0])

    @property
    def center(self) -> Point2D:
        """Center point representing the prismatic joint."""
        return self.sliding_point

    @property
    def relative_displacement(self) -> float:
        pt = self.sliding_point
        dx = pt.x - self._initial_sliding_coords[0]
        dy = pt.y - self._initial_sliding_coords[1]
        displacement = (dx**2 + dy**2) ** 0.5
        du = np.array([dx, dy])
        u = self.direction_vector
        if du @ u == 0:
            return 0.0
        elif du @ u > 0:
            return displacement
        else:
            return -displacement

    def __str__(self):
        return f"PrismaticJoint2D between {self.structure1} and {self.structure2} with rail {self.guide_segment} and sliding point {self.sliding_point}"

    def equations(self) -> list[float]:

        # 1. Normal separation: distance projected onto normal vector v
        pt_rail = self.guide_segment.point1
        dx = self.sliding_point.x - pt_rail.x
        dy = self.sliding_point.y - pt_rail.y
        v = self.normal_vector
        normal_separation = dx * v[0] + dy * v[1]

        # 2. Locked relative orientation
        u_rail = self.guide_segment.direction_vector
        u_guide = self._ref_moving_segment.direction_vector
        dot = u_rail @ u_guide
        det = cross_2d(u_rail, u_guide)
        actual_theta = atan2(det, dot)
        d_theta = (actual_theta - self._initial_theta + pi) % (2 * pi) - pi

        return [normal_separation, d_theta]

    def draw(
        self,
        ax: plt.Axes,
        joint_radius: float = JOINT_RADIUS,
    ) -> plt.Axes:

        length = 4 * joint_radius
        width = 2 * joint_radius

        center = self.center
        angle_x_rad = self.angle_from_ux
        angle_x_deg = degrees(angle_x_rad)
        color2 = self.moving_structure.color

        # 1. Rotation
        rotation = (
            transforms.Affine2D().rotate_deg_around(center.x, center.y, angle_x_deg)
            + ax.transData
        )

        # 2. Outer colored rectangle
        bottom_left = (center.x - length / 2, center.y - width / 2)
        rect = patches.Rectangle(
            bottom_left,
            width=length,
            height=width,
            facecolor=color2,
            zorder=ZOrder.JOINT,
            transform=rotation,
        )
        ax.add_patch(rect)

        # 3. Inner white rectangle
        d_side = 0.2 * min(length, width)
        length -= d_side
        width -= d_side
        bottom_left = (center.x - length / 2, center.y - width / 2)
        rect = patches.Rectangle(
            bottom_left,
            width=length,
            height=width,
            facecolor=Colors.WHITE,
            zorder=ZOrder.JOINT,
            transform=rotation,
        )
        ax.add_patch(rect)

        return ax

    def _slide_kinematics(
        self, kin: dict[int, tuple[np.ndarray, np.ndarray]]
    ) -> tuple[float, float]:
        """Compute sliding velocity and acceleration along the moving rail frame.

        Applies the moving-frame transport relation along unit rail axis `u`
        (with normal `n` and rail angular kinematics `w_rail`, `alpha_rail`):
        `s_dot = vr · u`
        `s_ddot = ar · u + 2*w_rail*(vr · n) + alpha_rail*(r · n) - w_rail^2*(r · u)`

        Args:
            kin (dict[int, tuple[np.ndarray, np.ndarray]]): Point kinematics map.

        Returns:
            tuple[float, float]: `(s_dot, s_ddot)` [m/s, m/s^2].
        """
        p1 = self.guide_segment.point1
        m = self.sliding_point
        v1, a1 = kin[id(p1)]
        vm, am = kin[id(m)]

        u = self.direction_vector
        n = self.normal_vector
        r = np.array([m.x - p1.x, m.y - p1.y])
        vr = vm - v1
        ar = am - a1

        w_rail, alpha_rail = _segment_kinematics(self.guide_segment, kin)
        s_dot = float(vr @ u)
        s_ddot = float(
            (ar @ u)
            + 2.0 * w_rail * (vr @ n)
            + alpha_rail * (r @ n)
            - (w_rail**2) * (r @ u)
        )
        return s_dot, s_ddot

    def get_state(
        self, kin: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    ) -> dict[str, np.ndarray | float]:
        v_slide, a_slide = 0.0, 0.0
        if kin is not None:
            v_slide, a_slide = self._slide_kinematics(kin)

        return {
            "center": self.center.array.copy(),
            "displacement": self.relative_displacement,
            "velocity": v_slide,
            "acceleration": a_slide,
        }


class PinSlotJoint2D(PrismaticJoint2D):
    """2D pin-in-slot (revolute-prismatic) joint allowing translation `Tx` and rotation `Rz`."""

    STATE_KEYS: ClassVar[list[str]] = [
        "center",
        "angle",
        "omega",
        "alpha",
        "displacement",
        "velocity",
        "acceleration",
    ]

    def __init__(
        self,
        rail_structure: Ground2D | Structure2D | Segment2D,
        moving_structure: Structure2D | Segment2D,
        guide_segment: Segment2D,
        sliding_point: Point2D,
    ) -> None:

        super().__init__(
            rail_structure, moving_structure, guide_segment, sliding_point
        )

        self.dof_matrix = np.array(
            [
                [1, 0],  # Tx, Rx
                [0, 0],  # Ty, Ry
                [0, 1],  # Tz, Rz
            ]
        )

        u1 = self.structure1.segments[0].direction_vector
        u2 = self.structure2.segments[0].direction_vector
        self._initial_angle = atan2(cross_2d(u1, u2), float(u1 @ u2))

    @property
    def relative_angle(self) -> float:
        u1 = self.structure1.segments[0].direction_vector
        u2 = self.structure2.segments[0].direction_vector
        angle_now = atan2(cross_2d(u1, u2), float(u1 @ u2))
        relative_angle = (angle_now - self._initial_angle + pi) % (2 * pi) - pi

        return relative_angle

    def equations(self) -> list[float]:

        pt_rail = self.guide_segment.point1
        dx = self.sliding_point.x - pt_rail.x
        dy = self.sliding_point.y - pt_rail.y
        v = self.normal_vector

        return [dx * v[0] + dy * v[1]]

    def draw(
        self,
        ax: plt.Axes,
        joint_radius: float = JOINT_RADIUS,
    ) -> plt.Axes:

        length = 4 * joint_radius
        width = 2 * joint_radius
        radius = joint_radius

        center = self.center
        angle_x_rad = self.angle_from_ux
        angle_x_deg = degrees(angle_x_rad)
        color1 = self.rail_structure.color
        color2 = self.moving_structure.color

        # 1. Rotation
        rotation = (
            transforms.Affine2D().rotate_deg_around(center.x, center.y, angle_x_deg)
            + ax.transData
        )

        # 2. Outer colored rectangle
        bottom_left = (center.x - length / 2, center.y - width / 2)
        rect = patches.Rectangle(
            bottom_left,
            width=length,
            height=width,
            facecolor=color2,
            zorder=ZOrder.JOINT,
            transform=rotation,
        )
        ax.add_patch(rect)

        # 3. Inner white rectangle
        d_side = 0.2 * min(length, width)
        length -= d_side
        width -= d_side
        bottom_left = (center.x - length / 2, center.y - width / 2)
        rect = patches.Rectangle(
            bottom_left,
            width=length,
            height=width,
            facecolor=Colors.WHITE,
            zorder=ZOrder.JOINT,
            transform=rotation,
        )
        ax.add_patch(rect)

        # 4. Outer circle (moving structure)
        outer_circle = patches.Circle(
            (center.array), radius=radius, facecolor=color2, zorder=ZOrder.JOINT
        )
        ax.add_patch(outer_circle)

        # 5. White spacer ring
        white_circle = patches.Circle(
            (center.array),
            radius=radius * 0.8,
            facecolor=Colors.WHITE,
            zorder=ZOrder.JOINT,
        )
        ax.add_patch(white_circle)

        # 6. Inner circle (rail structure)
        inner_circle = patches.Circle(
            (center.array), radius=radius * 0.6, facecolor=color1, zorder=ZOrder.JOINT
        )
        ax.add_patch(inner_circle)

        # 7. Segment stubs extending to the center point
        vectors_pt = []
        for segment in self.moving_structure.segments:
            if self.sliding_point in segment:
                if self.sliding_point == segment.point1:
                    vectors_pt.append((segment.direction_vector, False))
                else:
                    vectors_pt.append((segment.direction_vector, True))

        distance = (width**2 + length**2) ** 0.5
        for u, minus in vectors_pt:
            if minus:
                border_x = center.x - radius * u[0]
                border_y = center.y - radius * u[1]
                x = [center.x - u[0] * distance, border_x]
                y = [center.y - u[1] * distance, border_y]
            else:
                border_x = center.x + radius * u[0]
                border_y = center.y + radius * u[1]
                x = [center.x + u[0] * distance, border_x]
                y = [center.y + u[1] * distance, border_y]
            ax.plot(x, y, color=color2, linewidth=2, zorder=ZOrder.JOINT_SEGMENT)

        return ax

    def get_state(
        self, kin: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    ) -> dict[str, np.ndarray | float]:
        omega, alpha, v_slide, a_slide = 0.0, 0.0, 0.0, 0.0
        if kin is not None:
            w1, a1 = _segment_kinematics(self.structure1.segments[0], kin)
            w2, a2 = _segment_kinematics(self.structure2.segments[0], kin)
            omega = w2 - w1
            alpha = a2 - a1
            v_slide, a_slide = self._slide_kinematics(kin)

        return {
            "center": self.center.array.copy(),
            "angle": self.relative_angle,
            "omega": omega,
            "alpha": alpha,
            "displacement": self.relative_displacement,
            "velocity": v_slide,
            "acceleration": a_slide,
        }


class FixedJoint2D(Joint):
    """2D fixed (clamped/weld) joint locking all three planar DOFs `(Tx, Ty, Rz)`."""

    STATE_KEYS: ClassVar[list[str]] = ["center"]

    def __init__(
        self,
        structure1: Ground2D | Structure2D | Segment2D,
        structure2: Ground2D | Structure2D | Segment2D,
        point1: Point2D,
        point2: Point2D | None = None,
    ) -> None:
        """2D fixed (clamped) joint connecting two structures."""

        dof_matrix = np.array(
            [
                [0, 0],  # Tx, Rx
                [0, 0],  # Ty, Ry
                [0, 0],  # Tz, Rz
            ]
        )

        super().__init__(structure1, structure2, dof_matrix)

        self.point1 = point1
        self.point2 = point2 if point2 is not None else point1

        if self.point1 not in self.structure1:
            raise JunctionError(
                f"Point {self.point1} does not belong to structure 1"
            )
        if self.point2 not in self.structure2:
            raise JunctionError(
                f"Point {self.point2} does not belong to structure 2"
            )
        if self.point1 != self.point2:
            raise JunctionError(
                "Fixed joint points must be initially coincident"
            )

        self._ref_seg1 = self.structure1.segments[0]
        self._ref_seg2 = self.structure2.segments[0]

        # Initial relative angle between structure 1 and structure 2
        u1 = self._ref_seg1.direction_vector
        u2 = self._ref_seg2.direction_vector
        dot = u1 @ u2
        det = cross_2d(u1, u2)
        self._initial_theta = atan2(det, dot)

    @property
    def center(self) -> Point2D:
        return self.point1

    def equations(self) -> list[float]:

        u1 = self._ref_seg1.direction_vector
        u2 = self._ref_seg2.direction_vector
        dot = u1 @ u2
        det = cross_2d(u1, u2)
        current_theta = atan2(det, dot)
        rotation = (current_theta - self._initial_theta + pi) % (2 * pi) - pi

        return [
            self.point1.x - self.point2.x,
            self.point1.y - self.point2.y,
            rotation,
        ]

    def draw(self, ax: plt.Axes, joint_radius: float = JOINT_RADIUS) -> plt.Axes:

        width = 2 * joint_radius

        center = self.center
        bottom_left = (center.x - width / 2, center.y - width / 2)
        square = patches.Rectangle(
            bottom_left,
            width=width,
            height=width,
            facecolor=Colors.BLACK,
            zorder=ZOrder.JOINT,
        )

        ax.add_patch(square)
        return ax

    def get_state(
        self, kin: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    ) -> dict[str, np.ndarray]:
        return {"center": self.center.array.copy()}


# TODO: Implement point-on-curve joint if needed
class PointOnCurveJoint2D(Joint):
    pass

JOINT: dict[str, Joint] = {
    JointName.REVOLUTE: RevoluteJoint2D,
    JointName.PRISMATIC: PrismaticJoint2D,
    JointName.PIN_SLOT: PinSlotJoint2D,
    JointName.FIXED: FixedJoint2D,
} 


if __name__ == "__main__":
    pass
