from __future__ import annotations

import math
from math import atan2, cos, log10, pi, sin
from typing import overload, Literal

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from .constants import DECIMAL, TOLERANCE, RAYON_LAISON, Colors, Zorder
from .errors import JonctionError


class Point2D:
    @overload
    def __init__(
        self, x: float = 0.0, y: float = 0.0, name: str | None = None
    ) -> None: ...

    @overload
    def __init__(
        self, array: np.ndarray | tuple | list = (0.0, 0.0), name: str | None = None
    ) -> None: ...

    def __init__(self, *args, name: str | None = None) -> None:

        self.name = name

        # Default : Point2D() -> (0, 0)
        if len(args) == 0:
            self.x, self.y = 0.0, 0.0

        # 1 Arg : Point2D(array)
        elif len(args) == 1:
            self.x = float(args[0][0])
            self.y = float(args[0][1])

        # 2 Args :
        elif len(args) == 2:
            # Point2D(x, y)
            if isinstance(args[0], (float, int, np.number)):
                self.x = args[0]
                self.y = args[1]

            # Point2D(array, name)
            else:
                self.x = args[0][0]
                self.y = args[0][1]
                self.name = args[1]

        # 3 Args : Point2D(x, y, name)
        elif len(args) == 3:
            self.x = args[0]
            self.y = args[1]
            self.name = args[2]

        else:
            raise TypeError("Arguments invalide pour initialiser un Point2D")

    @property
    def distance_from_origin(self) -> float:
        return (self.x**2 + self.y**2) ** 0.5

    @property
    def array(self) -> np.ndarray:
        return np.array([self.x, self.y])

    def __str__(self) -> str:
        return f"Point : {self.name}({self.x}, {self.y})"

    def __eq__(self, other: Point2D) -> bool:
        if not isinstance(other, Point2D):
            return False

        return (round(self.x / TOLERANCE), round(self.y / TOLERANCE)) == (round(other.x / TOLERANCE), round(other.y / TOLERANCE),)

    def __hash__(self) -> int:
        return hash((round(self.x / TOLERANCE), round(self.y / TOLERANCE)))

    def distance(self, other: Point2D) -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5


class Droite2D:
    def __init__(self, point1: Point2D, point2: Point2D):

        n1 = point1.name or "?"
        n2 = point2.name or "?"
        self.name = f"({n1} {n2})"

        self.point1 = point1
        self.point2 = point2
        self.points = (point1, point2)

    @property
    def vector_director(self) -> np.ndarray:
        """Vecteur directeur unitaire u du segment allant du Point1 au Point2"""

        dx = self.point2.x - self.point1.x
        dy = self.point2.y - self.point1.y
        L = self.point1.distance(self.point2)

        if math.isclose(L, 0, abs_tol=TOLERANCE):
            return np.array([1.0, 0.0])

        return np.array([dx / L, dy / L])

    @property
    def vector_normal(self) -> np.ndarray:
        """Vecteur normal unitaire v du segment (+90° par rapport à u)"""
        u = self.vector_director
        return np.array([-u[1], u[0]])

    def __str__(self) -> str:
        return f"Droite : {self.name} entre {self.point1} et {self.point2}"

    ### Methode ###

    def point_croisement(self, other: Droite2D) -> Point2D | None:
        """Donne le point de croisement I de deux droites"""
        u = self.vector_director
        v = other.vector_director
        det_uv = u[0] * v[1] - u[1] * v[0]
        if abs(det_uv) < TOLERANCE:
            return None

        AC = other.point1.array - self.point1.array
        det_AC_v = AC[0] * v[1] - AC[1] * v[0]
        t = det_AC_v / det_uv
        I = self.point1.array + t * u
        return Point2D(I)

    def projete_orthogonal(self, P: Point2D) -> Point2D:
        """Donne le projeté orthogonal H de P sur la droite AB"""
        A = self.point1
        AP = P.array - self.point1.array
        u = self.vector_director
        dot_AP_u = np.dot(AP, u)
        H = A.array + dot_AP_u * u
        return Point2D(H)

    def distance_orthogonal(self, P: Point2D) -> float:
        """Donne la distance orthogonal entre le point P et la droite AB"""
        H = Droite2D.projete_orthogonal(self, P)
        return P.distance(H)

    def is_include(self, P: Point2D) -> bool:
        """Dit si le point P appartient à la droite"""
        H = Droite2D.projete_orthogonal(self, P)
        return P.distance(H) < TOLERANCE


class Segment2D(Droite2D):

    @overload
    def __init__(
        self, 
        point1: Point2D, 
        point2: Point2D, 
        name: str|None = None, 
        color: Colors = Colors.BLACK
    ) -> None : ...

    @overload
    def __init__(
        self, 
        point: Point2D, 
        vecteur_directeur: np.ndarray | list[int,int], 
        longeur: float, 
        color: Colors = Colors.BLACK
    ) -> None : ...

    @overload
    def __init__(
        self, 
        point: Point2D, 
        angle: float, 
        longeur: float, 
        color: Colors = Colors.BLACK
    ) -> None : ...

    def __init__(
            self,
            point1: Point2D, 
            *args, 
            color: Colors = Colors.BLACK
    ) -> None:

        # 1 Argument : (point1, point2)
        if len(args) == 1 and isinstance(args[0], Point2D) : 
            point2 = args[0]
        # 2 Arguments : (point, angle, longeur)
        elif len(args) == 2 and isinstance(args[0], float):
            angle = args[0]
            longeur = args[0]
            u = np.array([cos(angle), sin(angle)])
            point2 = Point2D(point1.array + u*longeur)
        # 2 Arguments : (point, vecteur_directeur, longeur)
        elif len(args) == 2 and isinstance(args[0], (np.ndarray, list[int, int])):
            u = args[0]
            longeur = args[0]
            point2 = Point2D(point1.array + u*longeur)
        else : 
            raise TypeError('Les paramètres renseigner ne sont pas correcte')


        if point1 == point2:
            raise ValueError("Les deux points doivent être différent")

        super().__init__(point1, point2)

        n1 = point1.name or "?"
        n2 = point2.name or "?"
        self.name = f"[{n1} {n2}]"
        self.color = color

    @property
    def longeur(self):
        """Longeur du segment"""
        dx = self.point1.x - self.point2.x
        dy = self.point1.y - self.point2.y
        return (dx**2 + dy**2) ** 0.5

    @property
    def center(self) -> tuple[float, float]:
        """Centre du segment"""
        return (
            (self.point1.x + self.point2.x) / 2,  # X
            (self.point1.y + self.point2.y) / 2,
        )  # Y

    @property
    def droite2D(self) -> Droite2D:
        return Droite2D(self.point1, self.point2)

    def __str__(self) -> str:
        return f"Segment : {self.name} entre {self.point1} et {self.point2}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Segment2D):
            return False

        p1 = self.point1 == other.point1 and self.point2 == other.point2
        p2 = self.point2 == other.point1 and self.point1 == other.point2
        return p1 or p2

    def __hash__(self) -> int:
        return hash(frozenset({self.point1, self.point2}))

    def __contains__(self, item):
        return item == self.point1 or item == self.point2

    def is_include(self, P):
        """Dit si le point P appartient au segment"""
        if super().is_include(P):
            A = self.point1
            B = self.point2
            AB = B.array - A.array
            AP = P.array - A.array
            dot_AP_AB = np.dot(AP, AB)
            dot_AB2 = np.dot(AB, AB)
            return dot_AP_AB >= 0 and dot_AP_AB <= dot_AB2
        else:
            return False

    def point_croisement(self, other: Droite2D) -> Point2D | None:
        """Donne le point de croisement I de deux segments"""
        I = super().point_croisement(other)
        if I is None:
            return None

        if self.is_include(I) and other.is_include(I):
            return I
        else:
            return None

    def projete_orthogonal(self, P: Point2D) -> Point2D | None:
        """Donne le projeté orthogonal H de P sur le segment AB"""
        H = super().projete_orthogonal(P)
        if self.is_include(H):
            return H
        else:
            return None

    def distance_orthogonal(self, P: Point2D) -> float | None:
        """Donne la distance orthogonal entre le point P et le segment AB"""
        H = super().projete_orthogonal(P)

        if self.is_include(H):
            return P.distance(H)
        else:
            return None

    def distance_point(self, P: Point2D) -> float:
        H = super().projete_orthogonal(P)
        if self.is_include(H):
            return P.distance(H)
        else:
            return min(P.distance(self.point1), P.distance(self.point2))

    def draw(self, ax: plt.Axes, color: Colors | None = None, **kwargs) -> plt.Axes:
        color = color or self.color
        x_values = [self.point1.x, self.point2.x]
        y_values = [self.point1.y, self.point2.y]
        ax.plot(x_values, y_values, color=color, linewidth=2, **kwargs)

        return ax


class Structure2D:
    def __init__(
        self,
        *segments: Segment2D,
        name: str | None = None,
        color: Colors = Colors.BLACK,
    ) -> None:

        if len(segments) == 0:
            raise ValueError("Une structure 2D doit contenir au moins un segment")

        self.name = name or f"Structure({', '.join(s.name for s in segments)})"
        self.color = color
        self.segments_set = set(segments)
        self.segments = list(segments)

        # Define point unique
        pts: set[Point2D] = set()
        for s in self.segments:
            pts.add(s.point1)
            pts.add(s.point2)
        self.points_set = pts
        self.points: list[Point2D] = list(pts)

        # Distances initiales entre les points
        self._distances_initiales: dict[tuple[Point2D, Point2D], float] = {}
        for s in self.segments:
            self._distances_initiales[(s.point1, s.point2)] = s.longeur

        # Angles initiaux entre le 1er segment de référence et tous les autres segments
        self._angles_initiaux: dict[tuple[Segment2D, Segment2D, float]] = {}
        if len(self.segments) > 1:
            s_ref = self.segments[0]
            u1 = s_ref.vector_director
            for s in self.segments[1:]:
                u2 = s.vector_director
                theta0 = atan2(det_2_vector2d(u1, u2), float(u1 @ u2))
                self._angles_initiaux[(s_ref, s)] =  theta0

    @property
    def centre_gravite(self) -> Point2D:
        x_moy = sum(p.x for p in self.points) / len(self.points)
        y_moy = sum(p.y for p in self.points) / len(self.points)
        return Point2D(x_moy, y_moy, name=f"G_{self.name}")

    def __str__(self) -> str:
        return f"Structure2D : {self.name} ({len(self.segments)} segments, {len(self.points)} points)"

    def __contains__(self, item: object) -> bool:
        if isinstance(item, Segment2D):
            return item in self.segments
        elif isinstance(item, Point2D):
            return item in self.points
        else:
            return False

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Structure2D):
            return False

        return self.segments_set == other.segments_set

    def __hash__(self) -> int:
        return hash(frozenset(self.segments))

    def equations(self) -> list[float]:
        residus = []

        # 1. conservations des longeurs
        for (p1, p2), l0 in self._distances_initiales.items():
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            residus.append((dx**2 + dy**2) - l0**2)

        # 2. Conservations des angles relatifs entre les segments
        for (s1, s2), theta0 in self._angles_initiaux.items():
            u1 = s1.vector_director
            u2 = s2.vector_director
            actuel_theta = atan2(det_2_vector2d(u1, u2), float(u1 @ u2))
            d_theta = (actuel_theta - theta0 + pi) % (2 * pi) - pi
            residus.append(d_theta)

        return residus

    def draw(self, ax: plt.Axes, color: Colors | None = None) -> plt.Axes:

        print_segment = [
            [(segment.point1.x, segment.point1.y), (segment.point2.x, segment.point2.y)]
            for segment in self.segments
        ]
        color_segment = [color or self.color for i in range(len(self.segments))]
        lc = LineCollection(print_segment, colors=color_segment, linewidths=2)
        ax.add_collection(lc)

        return ax

    @overload
    def add_structures(self, structures: list[Structure2D], /): ...

    @overload
    def add_structures(self, *structures: Structure2D): ...

    def add_structures(self, *structures: Structure2D | list[Structure2D]) -> None:

        if len(structures) == 1 and isinstance(structures[0], (list, tuple)):
            item = structures[0]
        elif isinstance(structures, tuple) : 
            item = structures
        else : 
            raise TypeError('structure doit être une liste de Structure2D ou des paramètre Structure2D')

        for st in item : 
            if isinstance(st, Structure2D) and st.points_set.intersection(self.points_set): 
                self.points_set = self.points_set.union(st.points_set)
                self.points = list(self.points_set)

                self.segments_set = self.segments_set.union(st.segments_set)
                self.segments = list(self.segments_set)
            else : 
                raise JonctionError('Au moints un point doit être commun entre la structure et le bati')

    def add_segment(self, segment: Segment2D) -> None :

        if isinstance(segment, Segment2D):
            pt_set = set(segment.points)
            if pt_set.intersection(self.points_set):
                self.points_set = self.points_set.union(pt_set)
                self.points = list(self.points_set)

                self.segments_set = self.segments_set.add(segment)
                self.segments = list(self.segments_set)
            else :
                raise JonctionError('Au moins un point doit être commun entre le segment et le bati')
        else : 
            raise TypeError('segment doit être un Segment2D')


class Bati2D:
    @overload
    def __init__(
        self,
        bati: Structure2D | Segment2D,
        point: Point2D | None = None,
        axe: Literal["x", "y"] = "x",
        inverser: bool = False,
        color: Colors = Colors.BLACK
    ) -> None: ...

    @overload
    def __init__(
        self, 
        bati: Structure2D | Segment2D, 
        point: Point2D | None = None, 
        angle: float = 0.0,
        inverser: bool = False,
        color: Colors = Colors.BLACK
    ) -> None: ...

    def __init__(
        self,
        bati: Structure2D | Segment2D,
        point: Point2D | None = None,
        orientation: Literal["x", "y"] | float = "x",
        inverser: bool = False,
        color: Colors = Colors.BLACK
    ):

        bati = to_structure2d(bati)

        if point is None : 
            point = bati.points[0]
        elif point not in bati:
            raise JonctionError(
                f"Le point d'ancrage {point} doit appartenir à la structure à encastrer"
            )

        # u : vecteur directeur de la barre d'appui du bâti
        # n : vecteur normal pointant de la barre d'appui vers le point d'ancrage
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
            raise ValueError("L'axe doit être 'x', 'y' ou un angle en radians")

        if inverser:
            u = -u
            n = -n

        # Affichage bati
        sol_point0 = Point2D(point.array - RAYON_LAISON * n, name="Bati_0")
        sol_point1 = Point2D(sol_point0.array - RAYON_LAISON * u, name="Bati_1")
        sol_point2 = Point2D(sol_point0.array + RAYON_LAISON * u, name="Bati_2")
        sol_point3 = Point2D(sol_point0.array - RAYON_LAISON * n - RAYON_LAISON * u, name="Bati_3")
        sol_point4 = Point2D(sol_point1.array - RAYON_LAISON * n - RAYON_LAISON * u, name="Bati_4")
        sol_point5 = Point2D(sol_point2.array - RAYON_LAISON * n - RAYON_LAISON * u, name="Bati_5")

        structure_sol = Structure2D(
            Segment2D(point, sol_point0),
            Segment2D(sol_point0, sol_point1),
            Segment2D(sol_point0, sol_point2),
            Segment2D(sol_point0, sol_point3),
            Segment2D(sol_point1, sol_point4),
            Segment2D(sol_point2, sol_point5),
        )

        # Propriétées
        self.bati = bati
        self.jonction_bati = structure_sol
        self.point_ext1 = sol_point1
        self.point_jonction = point
        self.point_ext2 = sol_point2

        self.color = color
        self.orientation = orientation
        self.inverser = inverser 
        self._init_points = [point.array for point in self.bati.points]

    def equations(self) -> list[float]:
        residus: list[float] = []
        for i, point in enumerate(self.bati.points) : 
            residus.append(point.distance(Point2D(self._init_points[i])))

        return residus

    def draw(
        self, 
        ax: plt.Axes, 
    ) -> plt.Axes:

        self.bati.draw(ax, self.color)

        self.jonction_bati.draw(ax, self.color)

        return ax


def to_structure2d(element: Bati2D | Structure2D | Segment2D) -> Structure2D:

    if isinstance(element, Structure2D):
        return element
    elif isinstance(element, Segment2D):
        return Structure2D(element)
    elif isinstance(element, Bati2D):
        return element.bati
    else:
        raise TypeError(
            f"Attendu Structure2D ou Segment2D, reçu {type(element).__name__}"
        )


def det_2_vector2d(u: np.ndarray, v: np.ndarray) -> float:

    if isinstance(u, np.ndarray):
        pass
    else : 
        raise TypeError('u doit être un np.ndarray')
    
    if isinstance(v, np.ndarray):
        pass
    else : 
        raise TypeError('v doit être un np.ndarray')
    
    return float(u[0] * v[1] - u[1] * v[0])



if __name__ == "__main__":
    a = Point2D(1, 2)
    print(a)
