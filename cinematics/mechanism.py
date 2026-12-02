from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, get_args

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from scipy import optimize
from tqdm import tqdm

from .constants import RAYON_LAISON, TOLERANCE, Colors, Statut
from .geometry import Bati2D, Point2D, Segment2D, Structure2D, to_structure2d
from .joints import (
    Liaison,
    LiaisonEncastrement2D,
    LiaisonGlissiere2D,
    LiaisonPivot2D,
    LiaisonPivotGlissant2D,
)
from .motors import Motor, MotorLinear2D, MotorRotatif2D

KINEMATICS_VALUE = Literal["p", "v", "a"]
VECTORS_VALUE = Literal["v", "a"]
LIAISON_VALUE = Literal["centre", "angle", "course"]
MOTORS_VALUE = Literal[
    "target_angle", "actual_angle", "target_length", "actual_length", "vitesse"
]

COMPOSANTE = Literal["x", "y", "norm"]
COLOR_COMPOSANTE = {"x": Colors.RED, "y": Colors.GREEN, "norm": Colors.BLACK}

ALL = Literal["all"]



class Mechanism:
    def __init__(
        self,
        bati: Bati2D,
        structures: list[Structure2D | Segment2D],
        liaisons: list[Liaison],
        motors: list[Motor] | None = None,
        name: str | None = None,
        rayon_liaison: float | None = None,
        tolerance: float | None = None,
    ) -> None:

        self.bati = bati
        self.structures = [to_structure2d(s) for s in structures]
        self.structures_by_name: dict[str, Structure2D] = {
            st.name: st for st in self.structures
        }
        self.liaisons = liaisons
        self.motors = motors or []

        self.name = name or "mechanism"
        self.rayon_liaison = rayon_liaison or RAYON_LAISON
        self.tolerance = tolerance or TOLERANCE

        # Identifie tout les points du mecanisme
        self.points: set[Point2D] = set()
        self.points.update(self.bati.bati.points)
        for structure in self.structures:
            self.points.update(structure.points)
        self.points: list[Point2D] = list(self.points)
        self.point_from_name: dict[str, Point2D] = {pt.name: pt for pt in self.points}

        # Identifie tout les points fixe
        self.points_fixes: set[Point2D] = set(self.bati.bati.points)

        # Identifie les points mobiles
        self.points_mobiles: list[Point2D] = [
            point for point in self.points if point not in self.points_fixes
        ]

        # Vecteur d'état inital X0 = [xA, yA, xB, yB, ...] et des moteurs
        self.X0 = np.array(
            [coord for point in self.points_mobiles for coord in (point.x, point.y)]
        )
        self._init_motor_targets = [m.target_value for m in self.motors]
        self._init_motor_vitesses = [m.vitesse for m in self.motors]

        # Vecteur d'était intermédiarie X, X_dot et X_ddot (positions, vitesse, accélerations)
        self.X: np.ndarray | None = None
        self.X_dot: np.ndarray = np.zeros_like(self.X0)
        self.X_ddot: np.ndarray = np.zeros_like(self.X0)

        # Propriéte d'animation
        self.is_solved: bool = True
        self._bloquage: bool = True
        self._is_simulated: bool = False
        self._simulate_params: tuple[float, int, bool] | None = None

        # Propriéte d'affichage des trajectoires
        self._trajectory_points: tuple[Point2D] | None = None

        # Propriété d'affichage des labels
        self._label_points: tuple[Point2D | Structure2D | Liaison | Motor, ...] | None = None

        # Propriéte d'affichage des valeurs kinematiques
        self._kinematics_axes: np.ndarray | None
        self._kinematics_points: tuple[Point2D] | None = None
        self._kinematics_values: tuple[KINEMATICS_VALUE] | None
        self._kinematics_composantes: tuple[COMPOSANTE] | None

        # Propriéte d'affiche des vecteurs
        self._vectors_points: tuple[Point2D] | None = None
        self._vectors_values: tuple[VECTORS_VALUE] | None
        self._vectors_composantes: tuple[COMPOSANTE] | None
        self._vectors_scales: tuple[float, float] = (0.0, 0.0)

        # Dictionnaire stockant les valeurs cinématiques des points mobiles
        self._history: dict[
            str,
            list[float | bool | np.ndarray]
            | dict[int, list[float] | dict[str, list[Sequence[float] | float]]],
        ]
        """{
            't': [],                               # list[float]
            'solved: [],                           # list[str]
            "X": [],                               # list[np.ndarray]
            "X_dot": [],                           # list[np.ndarray]
            "X_ddot": [],                          # list[np.ndarray]
            "motor_targets": [],                   # list[np.ndarray]
            "motor_vitesses": [],                  # list[np.ndarray]
            'p': {id(Point2D): [(x, y), ...]},   # dict[int, Sequence[float]]
            'v': {id(Point2D): [(vx, vy), ...]}, # dict[int, Sequence[float]]
            'a': {id(Point2D): [(ax, ay), ...]}, # dict[int, Sequence[float]]
            "liaisons": {id(Liaison): {}},         # dict[int, dict[str, Sequence[float | Sequence[float]]]]
            "moteurs": {id(Motor): {}}             # dict[int, dict[str, Sequence[float | Sequence[float]]]]
        }"""

        self._init_history()

    @property
    def state(self) -> Statut:

        Ec = 3 * len(self.structures)
        Ic = 0
        for liaison in self.liaisons:
            Ic += 3 - liaison.nb_ddl
        m = len(self.motors)

        h = Ic + m - Ec
        if h == 0:
            return Statut.ISOSTATIC
        elif h > 0:
            return Statut.HYPERSTATIC
        else:
            return Statut.HYPOSTATIC

    ### Gestion de stockage des valeurs kinétique du mécanisme ###

    def _init_history(self) -> None:
        """Réinitialise le stockage des données cinématiques."""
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
            "motor_vitesses": [],
            "p": {id(p): [] for p in self.points},
            "v": {id(p): [] for p in self.points},
            "a": {id(p): [] for p in self.points},
            "liaisons": {id(l): {} for l in self.liaisons},
            "motors": {id(m): {} for m in self.motors},
        }
        for l in self.liaisons:
            l_id = id(l)
            if isinstance(l, LiaisonPivot2D):
                self._history["liaisons"][l_id]["centre"] = []
                self._history["liaisons"][l_id]["angle"] = []
            elif isinstance(l, LiaisonPivotGlissant2D):
                self._history["liaisons"][l_id]["centre"] = []
                self._history["liaisons"][l_id]["angle"] = []
                self._history["liaisons"][l_id]["course"] = []
            elif isinstance(l, LiaisonGlissiere2D):
                self._history["liaisons"][l_id]["centre"] = []
                self._history["liaisons"][l_id]["course"] = []
            elif isinstance(l, LiaisonEncastrement2D):
                self._history["liaisons"][l_id]["centre"] = []

        for m in self.motors:
            m_id = id(m)
            if isinstance(m, MotorRotatif2D):
                self._history["motors"][m_id]["target_angle"] = []
                self._history["motors"][m_id]["actual_angle"] = []
                self._history["motors"][m_id]["vitesse"] = []
            if isinstance(m, MotorLinear2D):
                self._history["motors"][m_id]["target_length"] = []
                self._history["motors"][m_id]["actual_length"] = []
                self._history["motors"][m_id]["vitesse"] = []

    def _record_step(self, t: float) -> None:
        """Enregistre l'état cinématique courant dans l'historique."""
        self._history["t"].append(t)
        self._history["solved"].append(self.is_solved)
        self._history["X"].append(
            self.X.copy() if self.X is not None else self.X0.copy()
        )
        self._history["X_dot"].append(self.X_dot.copy())
        self._history["X_ddot"].append(self.X_ddot.copy())
        self._history["motor_targets"].append([m.target_value for m in self.motors])
        self._history["motor_vitesses"].append([m.vitesse for m in self.motors])
        for p in self.points:
            p_id = id(p)
            self._history["p"][p_id].append(p.array.copy())
            self._history["v"][p_id].append(self.get_velocity(p))
            self._history["a"][p_id].append(self.get_acceleration(p))

        for l in self.liaisons:
            l_id = id(l)
            l_data = l.get_state()
            if isinstance(l, LiaisonPivot2D):
                self._history["liaisons"][l_id]["centre"].append(l_data["centre"])
                self._history["liaisons"][l_id]["angle"].append(l_data["angle"])
            elif isinstance(l, LiaisonPivotGlissant2D):
                self._history["liaisons"][l_id]["centre"].append(l_data["centre"])
                self._history["liaisons"][l_id]["angle"].append(l_data["angle"])
                self._history["liaisons"][l_id]["course"].append(l_data["course"])
            elif isinstance(l, LiaisonGlissiere2D):
                self._history["liaisons"][l_id]["centre"].append(l_data["centre"])
                self._history["liaisons"][l_id]["course"].append(l_data["course"])
            elif isinstance(l, LiaisonEncastrement2D):
                self._history["liaisons"][l_id]["centre"].append(l_data["centre"])

        for m in self.motors:
            m_id = id(m)
            m_data = m.get_state()
            if isinstance(m, MotorRotatif2D):
                self._history["motors"][m_id]["target_angle"].append(
                    m_data["target_angle"]
                )
                self._history["motors"][m_id]["actual_angle"].append(
                    m_data["actual_angle"]
                )
                self._history["motors"][m_id]["vitesse"].append(m_data["vitesse"])
            if isinstance(m, MotorLinear2D):
                self._history["motors"][m_id]["target_length"].append(
                    m_data["target_length"]
                )
                self._history["motors"][m_id]["actual_length"].append(
                    m_data["actual_length"]
                )
                self._history["motors"][m_id]["vitesse"].append(m_data["vitesse"])

    ### Gestion du mécanisme ###

    def _update_positions(self, X: np.ndarray) -> None:
        for i, point in enumerate(self.points_mobiles):
            point.x = float(X[2 * i])
            point.y = float(X[2 * i + 1])

    def systeme_constraintes(self, X: np.ndarray) -> list[float]:
        self._update_positions(X)
        residus: list[float] = []

        # 1. Contraintes de rigidité interne de chaque structures
        for st in self.structures:
            residus.extend(st.equations())

        # 2. Contraintes cinématique des liaisons
        for liaison in self.liaisons:
            residus.extend(liaison.equations())

        # 3. Contraintes cinématique des liaisons
        for motor in self.motors:
            residus.extend(motor.equations())

        # 4. Contraintes cinématique du bati
        residus.extend(self.bati.equations())

        return residus

    def solve(self, tolerance: float | None = None) -> bool:
        tolerance = tolerance or self.tolerance

        X = self.X if self.X is not None else self.X0
        sol = optimize.least_squares(self.systeme_constraintes, X, method="lm")

        # Défini la contrainte avec le max de residus
        max_residus = float(np.max(np.abs(sol.fun))) if len(sol.fun) > 0 else 0.0
        if sol.success and max_residus < tolerance:
            self.X = sol.x
            self._update_positions(self.X)
            self._compute_kinematics(sol.jac)
            self.is_solved = True
            return True

        # Si on était bloqué près d'une singularité (self.X != self.X0),
        # on retente depuis la configuration initiale saine self.X0
        if self.X is not None:
            sol_init = optimize.least_squares(
                self.systeme_constraintes, self.X0, method="lm"
            )
            max_residus_init = (
                float(np.max(np.abs(sol_init.fun))) if len(sol_init.fun) > 0 else 0.0
            )
            if sol_init.success and max_residus_init < tolerance:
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
        """Construit le vecteur d(Phi)/dt dans le même ordre que systeme_constraintes."""
        dt_vec: list[float] = []

        # 1. Structures (indépendant du temps)
        for st in self.structures:
            dt_vec.extend([0.0] * len(st.equations()))

        # 2. Liaisons (indépendant du temps)
        for liaison in self.liaisons:
            dt_vec.extend([0.0] * len(liaison.equations()))

        # 3. Moteurs (dépendant du temps)
        for motor in self.motors:
            dt_vec.extend(motor.dt_equations())

        # 4. Bâti (indépendant du temps)
        dt_vec.extend([0.0] * len(self.bati.equations()))

        return np.array(dt_vec, dtype=float)

    def _rhs_d2t(self) -> np.ndarray:
        """Construit le vecteur d²(Phi)/dt²."""
        d2t_vec: list[float] = []

        for st in self.structures:
            d2t_vec.extend([0.0] * len(st.equations()))
        for liaison in self.liaisons:
            d2t_vec.extend([0.0] * len(liaison.equations()))
        for motor in self.motors:
            d2t_vec.extend(motor.d2t_equations())

        d2t_vec.extend([0.0] * len(self.bati.equations()))

        return np.array(d2t_vec, dtype=float)

    def _compute_kinematics(self, J: np.ndarray) -> None:
        """Calcule les vitesses X_dot et accélérations X_ddot via la jacobienne J."""
        if self.X is None or len(self.X) == 0:
            return

        # 1. Vitesses : J * X_dot = -d(Phi)/dt
        rhs_v = -self._rhs_dt()
        self.X_dot, _, _, _ = np.linalg.lstsq(J, rhs_v, rcond=None)

        # 2. Accélérations : J * X_ddot = -(J_dot * X_dot + d²(Phi)/dt²)
        # Terme convectif J_dot * X_dot = (Phi(X + eps*X_dot) - 2*Phi(X) + Phi(X - eps*X_dot)) / eps²
        eps = 1e-6
        X_save = self.X.copy()
        phi_0 = np.array(self.systeme_constraintes(X_save), dtype=float)
        phi_plus = np.array(
            self.systeme_constraintes(X_save + eps * self.X_dot), dtype=float
        )
        phi_minus = np.array(
            self.systeme_constraintes(X_save - eps * self.X_dot), dtype=float
        )
        self._update_positions(X_save)  # Restaure exactement les positions

        j_dot_x_dot = (phi_plus - 2.0 * phi_0 + phi_minus) / (eps**2)
        rhs_a = -(j_dot_x_dot + self._rhs_d2t())
        self.X_ddot, _, _, _ = np.linalg.lstsq(J, rhs_a, rcond=None)

    ### Gestion de la simulation ###

    def _step_simulate(self, step: int, dt: float) -> None:
        """Exécute un pas de simulation (moteurs + solveur + enregistrement)."""
        if step > 0:
            for motor in self.motors:
                motor.update(dt)

        if not self.solve():
            if not self._bloquage and step > 0:
                for motor in self.motors:
                    motor.update(dt, blocked=True)
                self.solve()

        self._record_step(step * dt)

    def simulate(
        self,
        dt: float = 0.05,
        frames: int = 200,
        bloquage: bool = True,
        reset: bool = True,
    ) -> dict[str, Any]:
        """Simule le mécanisme sur `frames` pas de temps sans affichage et stocke l'historique."""
        self._bloquage = bloquage
        self._init_history()

        if reset:
            self.X = None
            self._update_positions(self.X0)
            for motor, target_0, vit_0 in zip(
                self.motors, self._init_motor_targets, self._init_motor_vitesses
            ):
                motor.target_value = target_0
                motor.vitesse = vit_0

        # Barre de chargement
        steps_iter = tqdm(
            range(frames),
            desc=f"Simulation ({self.name})",
            unit="step",
        )

        for step in steps_iter:
            self._step_simulate(step, dt)

        self._is_simulated = True
        self._simulate_params = (dt, frames, bloquage)
        return self._history

    ### Gestion de l'affichage ###

    def _apply_frame_state(self, frame: int) -> int:
        """Restaure l'état complet du mécanisme à l'indice `frame` (supporte les indices négatifs)."""
        n_frames = len(self._history["t"])
        if n_frames == 0:
            raise RuntimeError(
                "Aucune donnée enregistrée : lancez d'abord simulate() ou animate()."
            )

        if frame < 0:
            frame += n_frames
        if not (0 <= frame < n_frames):
            raise IndexError(f"Frame {frame} hors limites [0, {n_frames - 1}].")

        self.X = self._history["X"][frame]
        self.X_dot = self._history["X_dot"][frame]
        self.X_ddot = self._history["X_ddot"][frame]
        self.is_solved = self._history["solved"][frame]
        self._update_positions(self.X)

        for motor, target_val, vit_val in zip(
            self.motors,
            self._history["motor_targets"][frame],
            self._history["motor_vitesses"][frame],
        ):
            motor.target_value = target_val
            motor.vitesse = vit_val

        return frame

    def _configure_display(
        self,
        show_labels: Point2D | Structure2D | Sequence[Point2D | Structure2D] | bool = False,
        show_trajectories: Point2D | Sequence[Point2D] | bool = False,
        show_vectors: Point2D | Sequence[Point2D] | bool | None = None,
        vectors_value: VECTORS_VALUE | Sequence[VECTORS_VALUE] | ALL = "all",
        vectors_composante: COMPOSANTE | Sequence[COMPOSANTE] | ALL = "norm",
        vectors_scales_v: float = 0.0,
        vectors_scales_a: float = 0.0,
    ) -> None:
        """Configure les options d'affichage (labels, trajectoires, vecteurs)."""
        # 1. Labels
        if show_labels is True:
            self._label_points = (*self.points_mobiles, *self.structures)
        elif show_labels:
            if isinstance(show_labels, (Point2D, Structure2D)):
                self._label_points = (show_labels,)
            else:
                self._label_points = tuple(show_labels)
        else:
            self._label_points = None

        # 2. Trajectoires
        if show_trajectories is True:
            self._trajectory_points = tuple(self.points_mobiles)
        elif show_trajectories:
            self._trajectory_points = self._normalize_points(show_trajectories)
        else:
            self._trajectory_points = None

        # 3. Vecteurs
        if show_vectors is True:
            self._vectors_points = tuple(self.points_mobiles)
        elif show_vectors:
            self._vectors_points = self._normalize_points(show_vectors)
        else:
            self._vectors_points = None

        if self._vectors_points is not None:
            self._vectors_values = self._normalize_options(vectors_value, VECTORS_VALUE)
            self._vectors_composantes = self._normalize_options(
                vectors_composante, COMPOSANTE
            )
            self._vectors_scales = (vectors_scales_v, vectors_scales_a)
        else:
            self._vectors_values = None
            self._vectors_composantes = None
            self._vectors_scales = (0.0, 0.0)

    def draw(
        self,
        ax: plt.Axes | None = None,
        frame: int | None = None,
        rayon_liaison: float | None = None,
        show_labels: Point2D | Structure2D | Sequence[Point2D | Structure2D] | bool = False,
        show_trajectories: Point2D | Sequence[Point2D] | bool = False,
        show_vectors: Point2D | Sequence[Point2D] | bool | None = None,
        vectors_value: VECTORS_VALUE | Sequence[VECTORS_VALUE] | ALL = "all",
        vectors_composante: COMPOSANTE | Sequence[COMPOSANTE] | ALL = "norm",
        vectors_scales_v: float = 0.0,
        vectors_scales_a: float = 0.0,
        from_animate: bool = False,
    ) -> plt.Axes:
        """Dessine le mécanisme dans son état courant ou à une `frame` donnée."""
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 7))

        rayon_liaison = rayon_liaison or self.rayon_liaison

        # Si appelé directement par l'utilisateur, on applique ses options d'affichage
        if not from_animate:
            self._configure_display(
                show_labels=show_labels,
                show_trajectories=show_trajectories,
                show_vectors=show_vectors,
                vectors_value=vectors_value,
                vectors_composante=vectors_composante,
                vectors_scales_v=vectors_scales_v,
                vectors_scales_a=vectors_scales_a,
            )

        # Restauration de l'état à `frame` si demandé
        resolved_frame: int | None = None
        if frame is not None:
            resolved_frame = self._apply_frame_state(frame)

        # 1. Géométrie (structures, bâti, liaisons)
        for structure in self.structures:
            structure.draw(ax)

        self.bati.draw(ax)

        for liaison in self.liaisons:
            liaison.draw(ax, rayon_liaison)

        # 2. Trajectoires (jusqu'à `resolved_frame` si précisé, sinon complètes)
        if self._trajectory_points is not None:
            self._plot_trajectorys(ax, *self._trajectory_points, max_frame=resolved_frame)

        # 3. Labels
        if self._label_points:
            self._draw_labels(ax)

        # 4. Vecteurs vitesse / accélération
        if self._vectors_points:
            self._draw_vectors(
                ax,
                points=self._vectors_points,
                scale_v=self._vectors_scales[0],
                scale_a=self._vectors_scales[1],
            )

        # 5. Alerte de blocage
        if not self.is_solved:
            self._draw_error_badge(ax)

        # 6. Mise en page automatique lors d'un appel statique utilisateur
        if not from_animate:
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.3)
            ax.autoscale_view()

        return ax

    def _draw_error_badge(self, ax: plt.Axes) -> plt.Axes:
        # 1. Icône triangle d'avertissement (coordonnées normalisées 0..1 sur l'axe)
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

        consignes = []
        for idx, m in enumerate(self.motors, start=1):
            if hasattr(m, "target_angle"):
                consignes.append(f"M{idx}: {np.degrees(m.target_angle) % 360:.1f}°")
            elif hasattr(m, "target_length"):
                consignes.append(f"M{idx}: {m.target_length:.2f}")
        detail = f" ({', '.join(consignes)})" if consignes else ""

        # 2. Message explicatif à côté de l'icône
        ax.text(
            0.09,
            0.95,
            f"Mécanisme non résolvable\n{detail}",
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
        """Affiche les noms des points et des structures sur le schéma."""
        
        for label in self._label_points : 
            if isinstance(label, Point2D): 
                if label.name : 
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
                if label.name and len(label.points) > 0 :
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
            else : 
                raise TypeError(f'{label} n\'est pas un Point2D ou une Structure2D')

        return ax

    def _compute_vector_scales(self, target_ratio: float = 1) -> tuple[float, float]:
        """Calcule les facteurs d'échelle visuels (scale_v, scale_a) d'après l'emprise du mécanisme."""
        longueurs = [seg.longeur for st in self.structures for seg in st.segments]
        longueurs.extend(seg.longeur for seg in self.bati.bati.segments)
        ref_size = max(longueurs) if longueurs else 1.0
        max_arrow_len = target_ratio * ref_size

        if len(self._history["t"]) > 0 and len(self.points_mobiles) > 0:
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
        """Trace les vecteurs vitesse et/ou accélération sur les points sélectionnés."""
        if scale_v == 0.0 or scale_a == 0.0:
            auto_sv, auto_sa = self._compute_vector_scales()
            scale_v = auto_sv if scale_v == 0.0 else scale_v
            scale_a = auto_sa if scale_a == 0.0 else scale_a

        show_v = "v" in self._vectors_values
        show_a = "a" in self._vectors_values

        for pt in points:
            nom = pt.name or "P"
            if show_v and scale_v > 0.0:
                vel = self.get_velocity(pt)
                if np.linalg.norm(vel) > 1e-9:
                    end_v = pt.array + scale_v * vel
                    xy_by_c = {
                        'x': (end_v[0], pt.y),
                        'y': (pt.x, end_v[1]),
                        'norm': (end_v[0], end_v[1]),
                    }
                    for c in self._vectors_composantes:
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
                            f"$\\vec{{v}}_{{{nom}}}$",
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
                        'x': (end_a[0], pt.y),
                        'y': (pt.x, end_a[1]),
                        'norm': (end_a[0], end_a[1]),
                    }
                    for c in self._vectors_composantes:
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
                            f"$\\vec{{a}}_{{{nom}}}$",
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

        # 1. Restaure l'état à `frame` et dessine tout sur `ax` (solides, liaisons, trajectoires, labels, vecteurs)
        self.draw(ax, frame=frame, from_animate=True)

        # 2. Met à jour les courbes cinématiques sur la figure secondaire si demandé
        if self._kinematics_points is not None and self._kinematics_axes is not None:
            for i, pt in enumerate(self._kinematics_points):
                self._plots_kinematics(
                    axes=self._kinematics_axes[i],
                    point=pt,
                    max_frame=frame,
                    value=self._kinematics_values,
                    composante=self._kinematics_composantes,
                )

        return []

    def animate(
        self,
        ax: plt.Axes,
        dt: float | None = None,
        frames: int | None = None,
        bloquage: bool | None = None,
        repeat: bool = True,
        show_labels: Point2D | Structure2D | Sequence[Point2D | Structure2D] | bool = False,
        show_trajectories: Point2D | Sequence[Point2D] | bool = False,
        show_kinematics: Point2D | Sequence[Point2D] | None = None,
        kinematics_value: KINEMATICS_VALUE | Sequence[KINEMATICS_VALUE] | ALL = "all",
        kinematics_composante: COMPOSANTE | Sequence[COMPOSANTE] | ALL = "norm",
        show_vectors: Point2D | Sequence[Point2D] | bool | None = None,
        vectors_value: VECTORS_VALUE | Sequence[VECTORS_VALUE] | ALL = "all",
        vectors_composante: COMPOSANTE | Sequence[COMPOSANTE] | ALL = "norm",
        vectors_scales_v: float = 0.0,
        vectors_scales_a: float = 0.0,
    ) -> FuncAnimation:
        # 1. Paramètres de simulation (reprise du cache ou valeurs par défaut)
        ref_dt, ref_frames, ref_bloquage = (
            self._simulate_params
            if (self._is_simulated and self._simulate_params is not None)
            else (0.05, 200, True)
        )
        dt = ref_dt if dt is None else dt
        frames = ref_frames if frames is None else frames
        bloquage = ref_bloquage if bloquage is None else bloquage

        if not self._is_simulated or (dt, frames, bloquage) != self._simulate_params:
            self.simulate(dt=dt, frames=frames, bloquage=bloquage)

        # 2. Configuration partagée avec draw() (labels, trajectoires, vecteurs)
        self._configure_display(
            show_labels=show_labels,
            show_trajectories=show_trajectories,
            show_vectors=show_vectors,
            vectors_value=vectors_value,
            vectors_composante=vectors_composante,
            vectors_scales_v=vectors_scales_v,
            vectors_scales_a=vectors_scales_a,
        )

        # 3. Configuration des graphiques cinématiques secondaires
        if show_kinematics:
            self._kinematics_points = self._normalize_points(show_kinematics)
            self._kinematics_values = self._normalize_options(
                kinematics_value, KINEMATICS_VALUE
            )
            self._kinematics_composantes = self._normalize_options(
                kinematics_composante, COMPOSANTE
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
            self._kinematics_composantes = None
            self._kinematics_axes = None

        # 4. Emprise globale du mécanisme sur toute la simulation
        longueurs = [seg.longeur for st in self.structures for seg in st.segments]
        longueurs.extend(seg.longeur for seg in self.bati.bati.segments)
        marge = max(longueurs)

        all_pos = np.concatenate(
            [np.asarray(self._history["p"][id(p)]) for p in self.points], axis=0
        )
        xlim = (
            float(np.min(all_pos[:, 0])) - marge,
            float(np.max(all_pos[:, 0])) + marge,
        )
        ylim = (
            float(np.min(all_pos[:, 1])) - marge,
            float(np.max(all_pos[:, 1])) + marge,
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
        composante: tuple[COMPOSANTE] = ("norm",),
    ) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
        """Extrait (t, p, v, a, suffixe) depuis self._history pour un point donné."""
        if len(self._history["t"]) == 0:
            raise RuntimeError("Aucune donnée enregistrée : lancez d'abord animate().")

        fin = len(self._history["t"]) if max_frame is None else max_frame + 1

        point_series: dict[str, dict[str, np.ndarray]] = {}
        point_series["t"] = np.array(self._history["t"][:fin])
        p_id = id(point)
        for v in value:
            point_series[v] = {}
            arr = np.array(self._history[v][p_id][:fin])
            for c in composante:
                if c == "x":
                    point_series[v][c] = arr[:, 0]
                elif c == "y":
                    point_series[v][c] = arr[:, 1]
                elif c == "norm":
                    point_series[v][c] = np.linalg.norm(arr, axis=1)
                else:
                    raise ValueError(f"{c} n'est pas une composante")

        return point_series

    def _plot_trajectorys(
        self,
        ax: plt.Axes,
        *points: Point2D,
        color: str | None = None,
        max_frame: int | None = None,
    ) -> plt.Axes:
        if len(self._history["t"]) == 0:
            raise RuntimeError(
                "Aucune donnée enregistrée : lancez d'abord simulate() ou animate()."
            )

        fin = len(self._history["t"]) if max_frame is None else max_frame + 1
        cibles = points if len(points) > 0 else tuple(self.points_mobiles)
        for pt in cibles:
            pid = id(pt)
            if pid in self._history["p"] and fin > 1:
                traj = np.array(self._history["p"][pid][:fin])
                ax.plot(
                    traj[:, 0],
                    traj[:, 1],
                    linestyle="--",
                    linewidth=1.3,
                    color=color,
                    label=f"Trajectoire {pt.name or 'P'}",
                )
        return ax

    def _plots_kinematics(
        self,
        axes: Sequence[plt.Axes],
        point: Point2D,
        max_frame: int | None = None,
        value: tuple[KINEMATICS_VALUE] = ("p", "v", "a"),
        composante: tuple[COMPOSANTE] = ("norm",),
    ) -> np.ndarray:
        """Met à jour les courbes position, vitesse et accélération sur `axes` (pendant animate)."""
        ax_arr = np.asarray(axes)
        if len(self._history["t"]) == 0:
            return ax_arr

        series_point = self._extract_kinematics_series(
            point=point, max_frame=max_frame, value=value, composante=composante
        )
        nom_pt = point.name or "P"

        label_value = {"p": "Position", "v": "Vitesse", "a": "Acceleration"}

        ax_arr: list[plt.Axes]
        for sub_ax in ax_arr:
            sub_ax.clear()
            sub_ax.grid(True, alpha=0.3)

        for i, v in enumerate(value):
            for c in composante:
                ax_arr[i].plot(
                    series_point["t"],
                    series_point[v][c],
                    color=COLOR_COMPOSANTE[c],
                    linewidth=1.8,
                    label=f"{label_value[v]}: {nom_pt}_{c}(t)",
                )
                ax_arr[i].set_ylabel(f"{label_value[v]}")
                ax_arr[i].legend(loc="upper right")

        ax_arr[-1].set_xlabel("Temps [s]")

        fig = ax_arr[0].get_figure()
        fig.suptitle(f"Cinématique de {nom_pt} (composante : {composante})")
        fig.canvas.draw_idle()

        return ax_arr

    def show_trajectory(
        self,
        *points: Point2D,
        ax: plt.Axes | None = None,
        show_labels: bool = False,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Affiche les trajectoires complètes enregistrées après simulation."""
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
        composante: COMPOSANTE = "norm",
    ) -> tuple[plt.Figure, np.ndarray]:
        """Affiche les courbes position, vitesse et accélération après l'exécution de animate()."""
        if len(self._history["t"]) == 0:
            raise RuntimeError("Aucune donnée enregistrée : lancez d'abord animate().")

        value = self._normalize_options(value, KINEMATICS_VALUE)
        composante = self._normalize_options(composante, COMPOSANTE)

        if axes is None:
            nb_subplots = 3 if value == "all" else len(value)
            fig, ax_arr = plt.subplots(nb_subplots, 1, figsize=(8, 7), sharex=True)
            ax_arr = np.atleast_1d(ax_arr)
        else:
            ax_arr = np.atleast_1d(axes)
            fig = ax_arr[0].get_figure()

        self._plots_kinematics(ax_arr, point, value=value, composante=composante)
        return fig, ax_arr

    ### Obtenir velocité / accélerations d'un points ###

    def get_velocity(self, point: Point2D) -> np.ndarray:
        """Retourne le vecteur vitesse [vx, vy] d'un point du mécanisme."""
        if any(point is p for p in self.points_fixes):
            return np.array([0.0, 0.0])
        idx = next(i for i, p in enumerate(self.points_mobiles) if p is point)
        return self.X_dot[2 * idx : 2 * idx + 2].copy()

    def get_acceleration(self, point: Point2D) -> np.ndarray:
        """Retourne le vecteur accélération [ax, ay] d'un point du mécanisme."""
        if any(point is p for p in self.points_fixes):
            return np.array([0.0, 0.0])
        idx = next(i for i, p in enumerate(self.points_mobiles) if p is point)
        return self.X_ddot[2 * idx : 2 * idx + 2].copy()

    ### Gestion de la serialisation ###

    def to_json(self, path: str | Path) -> None:
        from .serialization import save_mechanism_json

        save_mechanism_json(self, path)

    @classmethod
    def from_json(cls, path: str | Path) -> Mechanism:
        from .serialization import load_mechanism_json

        return load_mechanism_json(path)

    ### Gestion des exports de trajectoires et des valeur kinematiques ###

    def simulate_to_csv(
        self,
        path: str | Path,
        points: list[Point2D] | bool = True,
        liaisons: list[Liaison] | bool = True,
        motors: list[Motor] | bool = True,
        value_kinematics: Sequence[KINEMATICS_VALUE] | ALL = "all",
        value_composante: Sequence[COMPOSANTE] | ALL = "all",
        value_liaisons: Sequence[LIAISON_VALUE] | ALL = "all",
        value_motors: Sequence[MOTORS_VALUE] | ALL = "all",
        delimiter: str = ";",
    ) -> None:
        if len(self._history["t"]) == 0:
            raise RuntimeError(
                "Aucune donnée n'a été enregistré : lancez d'abord simulate()/animate()"
            )

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Selection des points à exporter
        if points is True:
            points: list[Point2D] = self.points
        elif points is False or points == []:
            points = False
        elif isinstance(points, (list, tuple)) and len(points) > 0:
            pass
        else:
            raise TypeError("Il n'y a pas de points choisie")

        # Selection des liaisons à exporter
        if liaisons is True:
            liaisons: list[Liaison] = self.liaisons
        elif liaisons is False or liaisons == []:
            liaisons = False
        elif isinstance(liaisons, (list, tuple)) and len(liaisons) > 0:
            pass
        else:
            raise TypeError("Il n'y a pas de liaisons choisie")

        # Selection des motors à exporter
        if motors is True:
            motors: list[Point2D] = self.motors
        elif motors is False or motors == []:
            motors = False
        elif isinstance(motors, (list, tuple)) and len(motors) > 0:
            pass
        else:
            raise TypeError("Il n'y a pas de moteurs choisie")

        n_steps = len(self._history["t"])

        # Choix des valeurs voulue pour Points / Liaisons / Motors
        if points:  # Headers pour points
            want_p = value_kinematics == "all" or "p" in value_kinematics
            want_v = value_kinematics == "all" or "v" in value_kinematics
            want_a = value_kinematics == "all" or "a" in value_kinematics

            comp_set = (
                {"x", "y", "norm"} if value_composante == "all" else value_composante
            )

            header_composante: list[str] = []
            if want_p:
                header_composante.extend([c for c in ("x", "y") if c in comp_set])
            if want_v:
                header_composante.extend(
                    [f"v{c}" for c in ("x", "y", "norm") if c in comp_set]
                )
            if want_a:
                header_composante.extend(
                    [f"a{c}" for c in ("x", "y", "norm") if c in comp_set]
                )
            if not header_composante:
                raise ValueError(
                    "La combinaison de `value` et `composante` ne sélectionne aucune colonne."
                )

            value_points = header_composante
            len_header_point = len(header_composante)

        if liaisons:
            value_liaisons = (
                list(get_args(LIAISON_VALUE))
                if value_liaisons == "all"
                else value_liaisons
            )
            if "centre" in value_liaisons:
                value_liaisons.remove("centre")
                value_liaisons.insert(0, "y")
                value_liaisons.insert(0, "x")

        if motors:
            value_motors = (
                list(get_args(MOTORS_VALUE)) if value_motors == "all" else value_motors
            )
            if "centre" in value_motors:
                value_motors.remove("centre")
                value_motors.insert(0, "y")
                value_motors.insert(0, "x")

        # 1. Construction de l'en-tête
        headers: list[list[str]] = [["", ""], ["t", "solved"]]
        if points:
            for i, pt in enumerate(points):
                nom = pt.name or f"P_{i}"
                headers[0].append(nom)
                headers[0].extend([""] * (len_header_point - 1))
                headers[1].extend(header_composante)

        if liaisons:
            for i, l in enumerate(liaisons):
                nom = f"{l.__class__.__name__}_{i}"
                headers[0].append(nom)
                i = -1
                keys = ["x", "y"]
                keys.extend(l.STATE_KEYS)
                keys.remove("centre")
                for key in keys:
                    if key in value_liaisons or value_liaisons == "all":
                        headers[1].append(key)
                        i += 1
                if i == -1:
                    headers[0].pop(-1)
                elif i > 0:
                    headers[0].extend([""] * i)

        if motors:
            for i, m in enumerate(motors):
                nom = f"{m.__class__.__name__}_{i}"
                headers[0].append(nom)
                i = -1
                for key in m.STATE_KEYS:
                    if key in value_motors or value_motors == "all":
                        headers[1].append(key)
                        i += 1
                if i == -1:
                    headers[0].pop(-1)
                elif i > 0:
                    headers[0].extend([""] * i)

        # 2. Préparation des séries de points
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

        if liaisons:
            series_liaisons: dict[int, dict[str, np.ndarray]] = {}
            for l in liaisons:
                l_id = id(l)
                if isinstance(l, LiaisonPivot2D):
                    c = np.array(self._history["liaisons"][l_id]["centre"])
                    a = np.array(self._history["liaisons"][l_id]["angle"])
                    series_liaisons[l_id] = {"x": c[:, 0], "y": c[:, 1], "angle": a}
                elif isinstance(l, LiaisonPivotGlissant2D):
                    c = np.array(self._history["liaisons"][l_id]["centre"])
                    a = np.array(self._history["liaisons"][l_id]["angle"])
                    g = np.array(self._history["liaisons"][l_id]["course"])
                    series_liaisons[l_id] = {
                        "x": c[:, 0],
                        "y": c[:, 1],
                        "angle": a,
                        "course": g,
                    }
                elif isinstance(l, LiaisonGlissiere2D):
                    c = np.array(self._history["liaisons"][l_id]["centre"])
                    g = np.array(self._history["liaisons"][l_id]["course"])
                    series_liaisons[l_id] = {"x": c[:, 0], "y": c[:, 1], "course": g}
                elif isinstance(l, LiaisonEncastrement2D):
                    c = np.array(self._history["liaisons"][l_id]["centre"])
                    series_liaisons[l_id] = {
                        "x": c[:, 0],
                        "y": c[:, 1],
                    }

        if motors:
            series_motors: dict[int, dict[str, np.ndarray]] = {}
            for m in motors:
                m_id = id(m)
                if isinstance(m, MotorLinear2D):
                    t = np.array(self._history["motors"][m_id]["target_length"])
                    a = np.array(self._history["motors"][m_id]["actual_length"])
                    v = np.array(self._history["motors"][m_id]["vitesse"])
                    series_motors[m_id] = {
                        "target_length": t,
                        "actual_length": a,
                        "vitesse": v,
                    }
                elif isinstance(m, MotorRotatif2D):
                    t = np.array(self._history["motors"][m_id]["target_angle"])
                    a = np.array(self._history["motors"][m_id]["actual_angle"])
                    v = np.array(self._history["motors"][m_id]["vitesse"])
                    series_motors[m_id] = {
                        "target_angle": t,
                        "actual_angle": a,
                        "vitesse": v,
                    }

        # 3. Ecriture ligne par ligne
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

                if liaisons:
                    for l in liaisons:
                        l_data = series_liaisons[id(l)]
                        keys = ["x", "y"]
                        keys.extend(l.STATE_KEYS)
                        keys.remove("centre")
                        for v in value_liaisons:
                            if v in keys:
                                row.append(l_data[v][i])

                if motors:
                    for m in motors:
                        m_data = series_motors[id(m)]
                        for v in value_motors:
                            if v in m.STATE_KEYS:
                                row.append(m_data[v][i])

                writer.writerow(row)

    ### Fonction de normalisation des paramètres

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
                f"Valeur invalide : {value!r} (attendu : {allowed} ou 'all')"
            )

        items = tuple(value)
        if not items or any(item not in allowed for item in items):
            raise ValueError(
                f"Valeur invalide : {value!r} (attendu : {allowed} ou 'all')"
            )
        return items

    @staticmethod
    def _normalize_points(points: Point2D | Sequence[Point2D]) -> tuple[Point2D, ...]:
        return (points,) if isinstance(points, Point2D) else tuple(points)


if __name__ == "__main__":
    pass
