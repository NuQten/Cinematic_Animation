# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/geometry.py                             #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Wednesday, 09 December 2026 10:17:56 PM    #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 07:34:09 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""2D geometric primitives and rigid-body structures for planar kinematic modeling."""

from __future__ import annotations

import math
from math import atan2, cos, pi, sin
from typing import Literal, overload

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .constants import JOINT_RADIUS, TOLERANCE, Colors
from .errors import JunctionError


class Point2D:
    """2D Cartesian point with tolerance-based equality and hashing.

    Attributes:
        name (str | None): Optional human-readable identifier.
        x (float): Horizontal coordinate [m].
        y (float): Vertical coordinate [m].
    """

    @overload
    def __init__(
        self, x: float = 0.0, y: float = 0.0, name: str | None = None
    ) -> None: ...

    @overload
    def __init__(
        self, array: np.ndarray | tuple | list = (0.0, 0.0), name: str | None = None
    ) -> None: ...

    def __init__(self, *args, name: str | None = None) -> None:
        """Initialize a 2D point from coordinates or a 2-element sequence.

        Args:
            *args: Positional arguments matching one of:
                - `()` -> `(0.0, 0.0)`
                - `(array,)` -> `(array[0], array[1])`
                - `(x, y)` or `(array, name)`
                - `(x, y, name)`
            name (str | None, optional): Optional point name.

        Raises:
            TypeError: If the positional arguments do not match any supported signature.
        """
        # Default : Point2D() -> (0, 0)
        if len(args) == 0:
            x, y = 0.0, 0.0
        # 1 Arg : Point2D(array)
        elif len(args) == 1:
            x = float(args[0][0])
            y = float(args[0][1])
        # 2 Args :
        elif len(args) == 2:
            # Point2D(x, y)
            if isinstance(args[0], (float, int, np.number)):
                x = args[0]
                y = args[1]
            # Point2D(array, name)
            else:
                x = args[0][0]
                y = args[0][1]
                name = args[1]
        # 3 Args : Point2D(x, y, name)
        elif len(args) == 3:
            x = args[0]
            y = args[1]
            name = args[2]
        else:
            raise TypeError("Invalid arguments to initialize Point2D")

        self.name: str | None = name
        self.x: float = x
        self.y: float = y

    @property
    def distance_from_origin(self) -> float:
        """Euclidean norm from the origin `(0, 0)` [m]."""
        return (self.x**2 + self.y**2) ** 0.5

    @property
    def array(self) -> np.ndarray:
        """Coordinate vector `[x, y]` as a `np.ndarray` of shape `(2,)` [m]."""
        return np.array([self.x, self.y])

    def __str__(self) -> str:
        """Return a human-readable representation of the point."""
        return f"Point : {self.name}({self.x}, {self.y})"

    def __eq__(self, other: Point2D) -> bool:
        """Check coordinate equality quantized to `TOLERANCE`."""
        if not isinstance(other, Point2D):
            return False

        # Quantize to TOLERANCE grid so __eq__ and __hash__ remain consistent
        return (round(self.x / TOLERANCE), round(self.y / TOLERANCE)) == (round(other.x / TOLERANCE), round(other.y / TOLERANCE),)

    def __hash__(self) -> int:
        """Return a tolerance-quantized hash consistent with `__eq__`."""
        return hash((round(self.x / TOLERANCE), round(self.y / TOLERANCE)))

    def distance(self, other: Point2D) -> float:
        """Compute Euclidean distance to another `Point2D`.

        Args:
            other (Point2D): Target point.

        Returns:
            float: Euclidean distance [m].
        """
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5


class Line2D:
    """Infinite 2D line defined by two `Point2D` instances.

    Attributes:
        name (str): Formatted line label `"(p1 p2)"`.
        point1 (Point2D): First defining point.
        point2 (Point2D): Second defining point.
        points (tuple[Point2D, Point2D]): Tuple `(point1, point2)`.
    """

    def __init__(self, point1: Point2D, point2: Point2D):
        """Initialize a 2D line passing through `point1` and `point2`.

        Args:
            point1 (Point2D): First point on the line.
            point2 (Point2D): Second point on the line.
        """
        n1 = point1.name or "?"
        n2 = point2.name or "?"
        self.name = f"({n1} {n2})"

        self.point1 = point1
        self.point2 = point2
        self.points = (point1, point2)

    @property
    def direction_vector(self) -> np.ndarray:
        """Unit direction vector `u` from `point1` to `point2`, shape `(2,)`."""
        dx = self.point2.x - self.point1.x
        dy = self.point2.y - self.point1.y
        L = self.point1.distance(self.point2)

        if math.isclose(L, 0, abs_tol=TOLERANCE):
            return np.array([1.0, 0.0])

        return np.array([dx / L, dy / L])

    @property
    def normal_vector(self) -> np.ndarray:
        """Unit normal vector `v` rotated +90 deg from `direction_vector`, shape `(2,)`."""
        u = self.direction_vector
        return np.array([-u[1], u[0]])

    def __str__(self) -> str:
        """Return a human-readable description of the line."""
        return f"Line : {self.name} between {self.point1} and {self.point2}"

    def intersection_point(self, other: Line2D) -> Point2D | None:
        """Compute the intersection point of two 2D lines.

        Solves `P1 + t * u = Q1 + s * v` via 2D cross product:
        `t = ((Q1 - P1) x v) / (u x v)`.

        Args:
            other (Line2D): Second line to intersect with.

        Returns:
            Point2D | None: Intersection point, or `None` if lines are parallel.
        """
        u = self.direction_vector
        v = other.direction_vector
        det_uv = u[0] * v[1] - u[1] * v[0]
        if abs(det_uv) < TOLERANCE:
            return None

        AC = other.point1.array - self.point1.array
        det_AC_v = AC[0] * v[1] - AC[1] * v[0]
        t = det_AC_v / det_uv
        I = self.point1.array + t * u
        return Point2D(I)

    def orthogonal_projection(self, P: Point2D) -> Point2D:
        """Compute the orthogonal projection of `P` onto this line.

        Args:
            P (Point2D): Point to project.

        Returns:
            Point2D: Projected point `H = P1 + ((P - P1) · u) * u`.
        """
        A = self.point1
        AP = P.array - self.point1.array
        u = self.direction_vector
        dot_AP_u = np.dot(AP, u)
        H = A.array + dot_AP_u * u
        return Point2D(H)

    def orthogonal_distance(self, P: Point2D) -> float:
        """Compute the perpendicular distance from `P` to this line.

        Args:
            P (Point2D): Query point.

        Returns:
            float: Orthogonal distance [m].
        """
        H = Line2D.orthogonal_projection(self, P)
        return P.distance(H)

    def contains_point(self, P: Point2D) -> bool:
        """Check whether `P` lies on the line within `TOLERANCE`.

        Args:
            P (Point2D): Query point.

        Returns:
            bool: `True` if orthogonal distance is below `TOLERANCE`.
        """
        H = Line2D.orthogonal_projection(self, P)
        return P.distance(H) < TOLERANCE


class Segment2D(Line2D):
    """Finite 2D line segment between two distinct `Point2D` endpoints.

    Attributes:
        name (str): Bracketed label `"[p1 p2]"`.
        color (Colors): Matplotlib rendering color.
    """

    @overload
    def __init__(
        self,
        point1: Point2D,
        point2: Point2D,
        color: Colors = Colors.BLACK,
    ) -> None: ...

    @overload
    def __init__(
        self,
        point: Point2D,
        direction_vector: np.ndarray | list[int, int],
        length: float,
        color: Colors = Colors.BLACK,
    ) -> None: ...

    @overload
    def __init__(
        self,
        point: Point2D,
        angle: float,
        length: float,
        color: Colors = Colors.BLACK,
    ) -> None: ...

    def __init__(
        self,
        point1: Point2D,
        *args,
        color: Colors = Colors.BLACK,
    ) -> None:
        """Initialize a 2D segment from two points, or a start point, direction/angle, and length.

        Args:
            point1 (Point2D): Starting endpoint.
            *args: Either `(point2,)`, `(angle, length)` [rad, m], or
                `(direction_vector, length)` [shape `(2,)`, m].
            color (Colors, optional): Display color. Defaults to `Colors.BLACK`.

        Raises:
            TypeError: If positional arguments do not match any supported signature.
            ValueError: If `point1` and the resulting `point2` are coincident.
        """
        # 1 Argument : (point1, point2)
        if len(args) == 1 and isinstance(args[0], Point2D):
            point2 = args[0]
        # 2 Arguments : (point, angle, length)
        elif len(args) == 2 and isinstance(args[0], (int, float)) and not isinstance(args[0], bool):
            angle = float(args[0])
            length = args[1]
            u = np.array([cos(angle), sin(angle)])
            point2 = Point2D(point1.array + u * length)
        # 2 Arguments : (point, direction_vector, length)
        elif len(args) == 2 and isinstance(args[0], (np.ndarray, list)):
            u = np.asarray(args[0], dtype=float)
            norm = float(np.linalg.norm(u))
            if norm < TOLERANCE:
                raise ValueError("Direction vector must be non-zero")
            u = u / norm
            length = args[1]
            point2 = Point2D(point1.array + u * length)
        else:
            raise TypeError("Invalid parameters provided")

        if point1 == point2:
            raise ValueError("The two points must be distinct")

        super().__init__(point1, point2)

        n1 = point1.name or "?"
        n2 = point2.name or "?"
        self.name = f"[{n1} {n2}]"
        self.color = color

    @property
    def length(self) -> float:
        """Euclidean length of the segment [m]."""
        dx = self.point1.x - self.point2.x
        dy = self.point1.y - self.point2.y
        return (dx**2 + dy**2) ** 0.5

    @property
    def center(self) -> tuple[float, float]:
        """Midpoint coordinates `(x, y)` of the segment [m]."""
        return (
            (self.point1.x + self.point2.x) / 2,
            (self.point1.y + self.point2.y) / 2,
        )

    @property
    def line(self) -> Line2D:
        """Infinite support `Line2D` passing through `point1` and `point2`."""
        return Line2D(self.point1, self.point2)

    def __str__(self) -> str:
        """Return a human-readable description of the segment."""
        return f"Segment : {self.name} between {self.point1} and {self.point2}"

    def __eq__(self, other: object) -> bool:
        """Check segment equality regardless of endpoint ordering."""
        if not isinstance(other, Segment2D):
            return False

        p1 = self.point1 == other.point1 and self.point2 == other.point2
        p2 = self.point2 == other.point1 and self.point1 == other.point2
        return p1 or p2

    def __hash__(self) -> int:
        """Return an order-independent hash of the two endpoints."""
        return hash(frozenset({self.point1, self.point2}))

    def __contains__(self, item: object) -> bool:
        """Check whether `item` is one of the segment's two endpoints."""
        return item == self.point1 or item == self.point2

    def contains_point(self, P: Point2D) -> bool:
        """Check whether `P` lies on the finite segment within `TOLERANCE`.

        Args:
            P (Point2D): Query point.

        Returns:
            bool: `True` if `P` is collinear with the segment and `0 <= AP·AB <= ||AB||^2`.
        """
        if super().contains_point(P):
            A = self.point1
            B = self.point2
            AB = B.array - A.array
            AP = P.array - A.array
            dot_AP_AB = np.dot(AP, AB)
            dot_AB2 = np.dot(AB, AB)
            return dot_AP_AB >= 0 and dot_AP_AB <= dot_AB2
        else:
            return False

    def intersection_point(self, other: Line2D) -> Point2D | None:
        """Compute the intersection point if it lies on both segments/lines.

        Args:
            other (Line2D): Another `Line2D` or `Segment2D`.

        Returns:
            Point2D | None: Intersection point, or `None` if parallel or out of bounds.
        """
        I = super().intersection_point(other)
        if I is None:
            return None

        if self.contains_point(I) and other.contains_point(I):
            return I
        else:
            return None

    def orthogonal_projection(self, P: Point2D) -> Point2D | None:
        """Compute the orthogonal projection of `P` if it falls within the segment.

        Args:
            P (Point2D): Point to project.

        Returns:
            Point2D | None: Projected point, or `None` if outside segment bounds.
        """
        H = super().orthogonal_projection(P)
        if self.contains_point(H):
            return H
        else:
            return None

    def orthogonal_distance(self, P: Point2D) -> float | None:
        """Compute the orthogonal distance from `P` to the segment if projection lies inside.

        Args:
            P (Point2D): Query point.

        Returns:
            float | None: Distance [m], or `None` if projection falls outside.
        """
        H = super().orthogonal_projection(P)

        if self.contains_point(H):
            return P.distance(H)
        else:
            return None

    def distance_to_point(self, P: Point2D) -> float:
        """Compute the minimum Euclidean distance from `P` to the finite segment.

        Args:
            P (Point2D): Query point.

        Returns:
            float: Minimum distance [m] (orthogonal if projected inside, else to nearest endpoint).
        """
        H = super().orthogonal_projection(P)
        if self.contains_point(H):
            return P.distance(H)
        else:
            return min(P.distance(self.point1), P.distance(self.point2))

    def draw(self, ax: plt.Axes, color: Colors | None = None, **kwargs) -> plt.Axes:
        """Plot the segment on Matplotlib `Axes`.

        Args:
            ax (plt.Axes): Target Matplotlib axes.
            color (Colors | None, optional): Override color; defaults to `self.color`.
            **kwargs: Additional keyword arguments forwarded to `ax.plot`.

        Returns:
            plt.Axes: The updated axes.
        """
        color = color or self.color
        x_values = [self.point1.x, self.point2.x]
        y_values = [self.point1.y, self.point2.y]
        ax.plot(x_values, y_values, color=color, linewidth=2, **kwargs)

        return ax


class Structure2D:
    """Rigid 2D body composed of one or more connected `Segment2D` elements.

    Preserves internal segment lengths and relative inter-segment angles as
    kinematic constraint residuals during mechanism solving.

    Attributes:
        name (str): Structure identifier.
        color (Colors): Matplotlib rendering color.
        segments_set (set[Segment2D]): Unique set of segments.
        segments (list[Segment2D]): Ordered list of segments.
        points_set (set[Point2D]): Unique set of endpoint vertices.
        points (list[Point2D]): Ordered list of endpoint vertices.
    """

    def __init__(
        self,
        *segments: Segment2D,
        name: str | None = None,
        color: Colors = Colors.BLACK,
    ) -> None:
        """Initialize a rigid 2D structure from one or more segments.

        Args:
            *segments (Segment2D): Segments forming the rigid body.
            name (str | None, optional): Structure name.
            color (Colors, optional): Display color. Defaults to `Colors.BLACK`.

        Raises:
            ValueError: If no segments are provided.
        """
        if len(segments) == 0:
            raise ValueError("A 2D structure must contain at least one segment")

        self.name = name or f"Structure({', '.join(s.name for s in segments)})"
        self.color = color
        self.segments_set = set(segments)
        self.segments = list(segments)

        # Define unique points
        pts: set[Point2D] = set()
        for s in self.segments:
            pts.add(s.point1)
            pts.add(s.point2)
        self.points_set = pts
        self.points: list[Point2D] = list(pts)

        # Record initial segment lengths for rigid-body distance constraints
        self._initial_distances: dict[tuple[Point2D, Point2D], float] = {}
        for s in self.segments:
            self._initial_distances[(s.point1, s.point2)] = s.length

        # Record initial relative angles between the reference segment and all others
        # to prevent internal hinge flexing in multi-segment rigid bodies
        self._initial_angles: dict[tuple[Segment2D, Segment2D], float] = {}
        if len(self.segments) > 1:
            s_ref = self.segments[0]
            u1 = s_ref.direction_vector
            for s in self.segments[1:]:
                u2 = s.direction_vector
                theta0 = atan2(cross_2d(u1, u2), float(u1 @ u2))
                self._initial_angles[(s_ref, s)] = theta0

    @property
    def center_of_gravity(self) -> Point2D:
        """Geometric centroid of the structure's vertices."""
        mean_x = sum(p.x for p in self.points) / len(self.points)
        mean_y = sum(p.y for p in self.points) / len(self.points)
        return Point2D(mean_x, mean_y, name=f"G_{self.name}")

    def __str__(self) -> str:
        """Return a summary string of the structure."""
        return f"Structure2D : {self.name} ({len(self.segments)} segments, {len(self.points)} points)"

    def __contains__(self, item: object) -> bool:
        """Check whether a `Segment2D` or `Point2D` belongs to this structure."""
        if isinstance(item, Segment2D):
            return item in self.segments
        elif isinstance(item, Point2D):
            return item in self.points
        else:
            return False

    def __eq__(self, other: object) -> bool:
        """Check structural equality based on the set of constituent segments."""
        if not isinstance(other, Structure2D):
            return False

        return self.segments_set == other.segments_set

    def __hash__(self) -> int:
        """Return hash based on the frozenset of segments."""
        return hash(frozenset(self.segments))

    def equations(self) -> list[float]:
        """Evaluate rigid-body constraint residuals for this structure.

        Computes squared-length residuals `(dx^2 + dy^2) - L0^2` [m^2] for each
        segment and wrapped angular residuals `(theta - theta0)` [rad] in
        `[-pi, pi)` for multi-segment structures.

        Returns:
            list[float]: Scalar constraint residuals (all `0.0` when rigid).
        """
        residuals = []

        # 1. Segment length preservation: ||P2 - P1||^2 - L0^2 = 0
        for (p1, p2), l0 in self._initial_distances.items():
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            residuals.append((dx**2 + dy**2) - l0**2)

        # 2. Relative angle preservation wrapped to [-pi, pi)
        for (s1, s2), theta0 in self._initial_angles.items():
            u1 = s1.direction_vector
            u2 = s2.direction_vector
            current_theta = atan2(cross_2d(u1, u2), float(u1 @ u2))
            d_theta = (current_theta - theta0 + pi) % (2 * pi) - pi
            residuals.append(d_theta)

        return residuals

    def draw(self, ax: plt.Axes, color: Colors | None = None) -> plt.Axes:
        """Render all segments of the structure onto a Matplotlib `Axes`.

        Args:
            ax (plt.Axes): Target Matplotlib axes.
            color (Colors | None, optional): Override color; defaults to `self.color`.

        Returns:
            plt.Axes: The updated axes.
        """
        segment_coords = [
            [(segment.point1.x, segment.point1.y), (segment.point2.x, segment.point2.y)]
            for segment in self.segments
        ]
        color_segment = [color or self.color for _ in range(len(self.segments))]
        lc = LineCollection(segment_coords, colors=color_segment, linewidths=2)
        ax.add_collection(lc)

        return ax

    @overload
    def add_structures(self, structures: list[Structure2D], /): ...

    @overload
    def add_structures(self, *structures: Structure2D): ...

    def add_structures(self, *structures: Structure2D | list[Structure2D]) -> None:
        """Merge one or more connected `Structure2D` objects into this structure.

        Args:
            *structures (Structure2D | list[Structure2D]): Structures sharing at
                least one point with `self`.

        Raises:
            TypeError: If arguments are not `Structure2D` instances or a list/tuple thereof.
            JunctionError: If a structure shares no point with `self`.
        """
        if len(structures) == 1 and isinstance(structures[0], (list, tuple)):
            item = structures[0]
        elif isinstance(structures, tuple):
            item = structures
        else:
            raise TypeError("structures must be a list of Structure2D or Structure2D arguments")

        for st in item:
            if isinstance(st, Structure2D) and st.points_set.intersection(self.points_set):
                self.points_set = self.points_set.union(st.points_set)
                self.points = list(self.points_set)

                self.segments_set = self.segments_set.union(st.segments_set)
                self.segments = list(self.segments_set)
            else:
                raise JunctionError("At least one point must be shared between the structures")

    def add_segment(self, segment: Segment2D) -> None:
        """Attach a connected `Segment2D` to this structure.

        Args:
            segment (Segment2D): Segment sharing at least one endpoint with `self`.

        Raises:
            TypeError: If `segment` is not a `Segment2D`.
            JunctionError: If `segment` shares no point with `self`.
        """
        if isinstance(segment, Segment2D):
            pt_set = set(segment.points)
            if pt_set.intersection(self.points_set):
                self.points_set = self.points_set.union(pt_set)
                self.points = list(self.points_set)

                self.segments_set.add(segment)
                self.segments = list(self.segments_set)
            else:
                raise JunctionError("At least one point must be shared between the segment and the structure")
        else:
            raise TypeError("segment must be a Segment2D")


class Ground2D:
    """Fixed ground reference frame anchoring a `Structure2D` in the 2D plane.

    Attributes:
        structure (Structure2D): Underlying fixed structure.
        ground_symbol (Structure2D): Hatched ground symbol geometry for rendering.
        ext_point1 (Point2D): First endpoint of the ground base bar.
        anchor_point (Point2D): Anchor point attaching the symbol to `structure`.
        ext_point2 (Point2D): Second endpoint of the ground base bar.
        color (Colors): Rendering color.
        orientation (Literal["x", "y"] | float): Support bar orientation.
        invert (bool): Whether the ground hatching normal is flipped.
    """

    @overload
    def __init__(
        self,
        structure: Structure2D | Segment2D,
        point: Point2D | None = None,
        axis: Literal["x", "y"] = "x",
        invert: bool = False,
        color: Colors = Colors.BLACK,
    ) -> None: ...

    @overload
    def __init__(
        self,
        structure: Structure2D | Segment2D,
        point: Point2D | None = None,
        angle: float = 0.0,
        invert: bool = False,
        color: Colors = Colors.BLACK,
    ) -> None: ...

    def __init__(
        self,
        structure: Structure2D | Segment2D,
        point: Point2D | None = None,
        orientation: Literal["x", "y"] | float = "x",
        invert: bool = False,
        color: Colors = Colors.BLACK,
    ):
        """Initialize a fixed ground frame.

        Args:
            structure (Structure2D | Segment2D): Structure or segment fixed to ground.
            point (Point2D | None, optional): Anchor point for the ground symbol.
                Defaults to the first point of `structure`.
            orientation (Literal["x", "y"] | float, optional): Ground support axis
                (`"x"`, `"y"`) or angle [rad]. Defaults to `"x"`.
            invert (bool, optional): Flip the ground symbol normal direction.
            color (Colors, optional): Display color. Defaults to `Colors.BLACK`.

        Raises:
            JunctionError: If `point` does not belong to `structure`.
            ValueError: If `orientation` is not `"x"`, `"y"`, or a numeric angle.
        """
        structure = to_structure2d(structure)

        if point is None:
            point = structure.points[0]
        elif point not in structure:
            raise JunctionError(
                f"The anchor point {point} must belong to the ground structure"
            )

        # u: unit direction vector of the ground support bar
        # n: unit normal vector pointing from the support bar toward the anchor point
        if isinstance(orientation, str) and orientation.lower() == "x":
            u = np.array([1.0, 0.0])
            n = np.array([0.0, 1.0])
        elif isinstance(orientation, str) and orientation.lower() == "y":
            u = np.array([0.0, 1.0])
            n = np.array([1.0, 0.0])
        elif isinstance(orientation, (float, int, np.number)) and not isinstance(orientation, bool):
            angle = float(orientation)
            n = np.array([-cos(angle), -sin(angle)])
            u = np.array([sin(angle), -cos(angle)])
        else:
            raise ValueError("Orientation must be 'x', 'y', or an angle in radians")

        if invert:
            u = -u
            n = -n

        # Ground hatching geometry
        ground_point0 = Point2D(point.array - JOINT_RADIUS * n, name="Ground_0")
        ground_point1 = Point2D(ground_point0.array - JOINT_RADIUS * u, name="Ground_1")
        ground_point2 = Point2D(ground_point0.array + JOINT_RADIUS * u, name="Ground_2")
        ground_point3 = Point2D(ground_point0.array - JOINT_RADIUS * n - JOINT_RADIUS * u, name="Ground_3")
        ground_point4 = Point2D(ground_point1.array - JOINT_RADIUS * n - JOINT_RADIUS * u, name="Ground_4")
        ground_point5 = Point2D(ground_point2.array - JOINT_RADIUS * n - JOINT_RADIUS * u, name="Ground_5")

        ground_structure = Structure2D(
            Segment2D(point, ground_point0),
            Segment2D(ground_point0, ground_point1),
            Segment2D(ground_point0, ground_point2),
            Segment2D(ground_point0, ground_point3),
            Segment2D(ground_point1, ground_point4),
            Segment2D(ground_point2, ground_point5),
        )

        # Properties
        self.structure = structure
        self.ground_symbol = ground_structure
        self.ext_point1 = ground_point1
        self.anchor_point = point
        self.ext_point2 = ground_point2

        self.color = color
        self.orientation = orientation
        self.invert = invert
        self._init_points = [p.array for p in self.structure.points]

    def equations(self) -> list[float]:
        """Evaluate fixed-position residuals for all ground points.

        Returns:
            list[float]: Euclidean displacements [m] of each ground point from its initial position.
        """
        residuals: list[float] = []
        for i, point in enumerate(self.structure.points):
            residuals.append(point.distance(Point2D(self._init_points[i])))

        return residuals

    def draw(
        self,
        ax: plt.Axes,
    ) -> plt.Axes:
        """Render the ground structure and hatched anchor symbol.

        Args:
            ax (plt.Axes): Target Matplotlib axes.

        Returns:
            plt.Axes: The updated axes.
        """
        self.structure.draw(ax, self.color)

        self.ground_symbol.draw(ax, self.color)

        return ax


def to_structure2d(element: Ground2D | Structure2D | Segment2D) -> Structure2D:
    """Convert a `Ground2D`, `Structure2D`, or `Segment2D` into a `Structure2D`.

    Args:
        element (Ground2D | Structure2D | Segment2D): Geometric element to normalize.

    Returns:
        Structure2D: Corresponding `Structure2D` instance.

    Raises:
        TypeError: If `element` is not one of the supported types.
    """
    if isinstance(element, Structure2D):
        return element
    elif isinstance(element, Segment2D):
        return Structure2D(element)
    elif isinstance(element, Ground2D):
        return element.structure
    else:
        raise TypeError(
            f"Expected Structure2D, Segment2D, or Ground2D, got {type(element).__name__}"
        )


def cross_2d(u: np.ndarray, v: np.ndarray) -> float:
    """Compute the 2D scalar cross product `u_x * v_y - u_y * v_x`.

    Args:
        u (np.ndarray): First 2D vector of shape `(2,)`.
        v (np.ndarray): Second 2D vector of shape `(2,)`.

    Returns:
        float: Signed 2D determinant `u x v`.

    Raises:
        TypeError: If `u` or `v` is not a `np.ndarray`.
    """
    if isinstance(u, np.ndarray):
        pass
    else:
        raise TypeError("u must be a np.ndarray")

    if isinstance(v, np.ndarray):
        pass
    else:
        raise TypeError("v must be a np.ndarray")

    return float(u[0] * v[1] - u[1] * v[0])



if __name__ == "__main__":
    a = Point2D(1, 2)
    print(a)
