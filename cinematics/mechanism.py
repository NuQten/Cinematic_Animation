from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from scipy import optimize

from .constants import RAYON_LAISON, TOLERANCE, Colors, Statut
from .geometry import Bati2D, Point2D, Segment2D, Structure2D, to_structure2d
from .joints import Liaison
from .motors import Motor


class Mechanism:
    def __init__(
        self,
        bati: Bati2D,
        structures: list[Structure2D | Segment2D],
        liaisons: list[Liaison],
        motors: list[Motor] | None = None,
        name: str | None = None, 
        rayon_liaison: float | None = None,
        tolerance: float | None = None
    ) -> None:

        self.bati = bati
        self.structures = [to_structure2d(s) for s in structures]
        self.structures_by_name: dict[str, Structure2D] = {st.name: st for st in self.structures}
        self.liaisons = liaisons
        self.motors = motors or []
        self.name = name or 'mechanism'
        self.rayon_liaison = rayon_liaison or RAYON_LAISON
        self.tolerance = tolerance or TOLERANCE

        # Identifie tout les points du mecanisme
        all_points = set()
        all_points.update(self.bati.bati.points)
        for structure in self.structures:
            all_points.update(structure.points)
        self.point_from_name: dict[str, Point2D] = {pt.name: pt for pt in all_points}
        

        # Identifie tout les points fixe
        self.points_fixes: set[Point2D] = set(self.bati.bati.points)

        # Identifie les points mobiles
        self.points_mobiles: list[Point2D] = [
            point for point in all_points if point not in self.points_fixes
        ]

        # Vecteur d'état inital X0 = [xA, yA, xB, yB, ...]
        self.X0 = np.array(
            [coord for point in self.points_mobiles for coord in (point.x, point.y)]
        )

        self.X = None
        self.X_dot: np.ndarray = np.zeros_like(self.X0)
        self.X_ddot: np.ndarray = np.zeros_like(self.X0)
        self.is_solved: bool = True
        self.bloquage: bool = True
        self._init_history()


    @property
    def state(self) -> Statut:

        Ec = 3*len(self.structures)
        Ic = 0
        for liaison in self.liaisons:
            Ic += 3 - liaison.nb_ddl
        m = len(self.motors)

        h = Ic + m - Ec  
        if h == 0 : 
            return Statut.ISOSTATIC
        elif h > 0 : 
            return Statut.HYPERSTATIC
        else : 
            return Statut.HYPOSTATIC

    ### Gestion de stockage des valeurs kinétique du mécanisme ###
    def _init_history(self) -> None:
        """Réinitialise le stockage des données cinématiques."""
        self._history: dict[str, Any] = {
            "t": [],
            "solved": [],
            "pos": {id(p): [] for p in self.points_mobiles},
            "vel": {id(p): [] for p in self.points_mobiles},
            "acc": {id(p): [] for p in self.points_mobiles},
        }

    def _record_step(self, t: float) -> None:
        """Enregistre l'état cinématique courant dans l'historique."""
        self._history["t"].append(t)
        self._history["solved"].append(self.is_solved)
        for p in self.points_mobiles:
            pid = id(p)
            self._history["pos"][pid].append(p.array.copy())
            self._history["vel"][pid].append(self.get_velocity(p))
            self._history["acc"][pid].append(self.get_acceleration(p))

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
            sol_init = optimize.least_squares(self.systeme_constraintes, self.X0, method="lm")
            max_residus_init = float(np.max(np.abs(sol_init.fun))) if len(sol_init.fun) > 0 else 0.0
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
        phi_plus = np.array(self.systeme_constraintes(X_save + eps * self.X_dot), dtype=float)
        phi_minus = np.array(self.systeme_constraintes(X_save - eps * self.X_dot), dtype=float)
        self._update_positions(X_save)  # Restaure exactement les positions

        j_dot_x_dot = (phi_plus - 2.0 * phi_0 + phi_minus) / (eps**2)
        rhs_a = -(j_dot_x_dot + self._rhs_d2t())
        self.X_ddot, _, _, _ = np.linalg.lstsq(J, rhs_a, rcond=None)

    ### Gestion de l'affichage ###

    def draw(self, ax: plt.Axes, rayon_liaison: float | None = None) -> plt.Axes:
        rayon_liaison = rayon_liaison or self.rayon_liaison

        for i, structure in enumerate(self.structures):
            structure.draw(ax)

        self.bati.draw(ax)

        for liaison in self.liaisons:
            liaison.draw(ax, rayon_liaison)

        # Affichage de l'alerte si la position n'est pas résolvable
        if not self.is_solved:
            self._draw_error_badge(ax)

        return ax

    def _draw_error_badge(self, ax: plt.Axes) -> None:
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

    def _step_animation(
            self,
            frame: int,
            ax: plt.Axes, 
            dt: float,
            xlim: tuple,
            ylim: tuple
    ) -> list:

        ax.clear()
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(which='both', alpha=0.3)


        # 1. Avance les moteurs (gère automatiquement l'inversion sur val_min / val_max)
        if frame > 0:
            for motor in self.motors:
                motor.update(dt)

        # 2. Résout la géométrie
        if not self.solve():
            # Si bloquage=False, on recule d'un pas et on inverse le sens des moteurs
            if not self.bloquage and frame > 0:
                for motor in self.motors:
                    motor.update(dt, blocked=True)
                self.solve()

        # 3. Enregistre les données sur le premier passage de l'animation
        if frame < self._max_frames and len(self._history["t"]) == frame:
            self._record_step(frame * dt)

        # 4. Affiche les trajectoires enregistrées si demandé
        if self._trajectory_points is not None:
            self.plot_trajectory(ax, *self._trajectory_points)

        # 5. Affichage en temps réel des courbes cinématiques sur la 2e figure
        if self._kinematics_point is not None and self._kinematics_axes is not None:
            self.plot_kinematics(
                self._kinematics_axes,
                self._kinematics_point,
                composante=self._kinematics_composante,
            )

        self.draw(ax)

        return []

    def animate(
        self,
        ax: plt.Axes,
        dt: float = 0.05,
        frames: int = 200,
        repeat: bool = True,
        bloquage: bool = True,
        trajectories: Sequence[Point2D] | bool = True,
        kinematics_point: Point2D | None = None,
        kinematics_composante: Literal["x", "y", "norm"] = "norm",
    ) -> FuncAnimation:

        self.bloquage = bloquage
        self._max_frames = frames
        self._init_history()

        if trajectories is True:
            self._trajectory_points: tuple[Point2D, ...] | None = tuple(self.points_mobiles)
        elif trajectories:
            self._trajectory_points = tuple(trajectories)
        else:
            self._trajectory_points = None

        # Configuration de la seconde figure cinématique en direct
        self._kinematics_point = kinematics_point
        self._kinematics_composante = kinematics_composante
        if kinematics_point is not None:
            fig_kin, axes_kin = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
            self._kinematics_axes: np.ndarray | None = np.asarray(axes_kin)
            fig_kin.show()
        else:
            self._kinematics_axes = None

        longeur: list = []
        longeur.extend(seg.longeur for st in self.structures for seg in st.segments)
        longeur.extend(seg.longeur for seg in self.bati.bati.segments)
        longueur_max = max(longeur)

        list_x: list = []
        list_x.extend([p.x for st in self.structures for p in st.points])
        list_x.extend([p.x for p in self.bati.bati.points])
        min_x = np.min(list_x)
        max_x = np.max(list_x)
        
        list_y: list = []
        list_y.extend([p.y for st in self.structures for p in st.points])
        list_y.extend([p.y for p in self.bati.bati.points])
        min_y = np.min(list_y)
        max_y = np.max(list_y)

        xlim = (min_x - longueur_max, max_x + longueur_max)
        ylim = (min_y - longueur_max, max_y + longueur_max)

        return FuncAnimation(
            ax.get_figure(),
            self._step_animation,
            frames= frames,
            fargs= (ax, dt, xlim, ylim),
            interval = int(dt * 1000),
            repeat= repeat
        )

    def _extract_kinematics_series(
        self,
        point: Point2D,
        composante: Literal["x", "y", "norm"] = "norm",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        """Extrait (t, pos, vel, acc, suffixe) depuis self._history pour un point donné."""
        if len(self._history["t"]) == 0:
            raise RuntimeError("Aucune donnée enregistrée : lancez d'abord animate().")

        t = np.array(self._history["t"])
        if any(point is p for p in self.points_fixes):
            pos = np.tile(point.array, (len(t), 1))
            vel = np.zeros_like(pos)
            acc = np.zeros_like(pos)
        else:
            pid = id(point)
            pos = np.array(self._history["pos"][pid])
            vel = np.array(self._history["vel"][pid])
            acc = np.array(self._history["acc"][pid])

        if composante == "x":
            return t, pos[:, 0], vel[:, 0], acc[:, 0], "_x"
        elif composante == "y":
            return t, pos[:, 1], vel[:, 1], acc[:, 1], "_y"
        else:
            return (
                t,
                np.linalg.norm(pos, axis=1),
                np.linalg.norm(vel, axis=1),
                np.linalg.norm(acc, axis=1),
                "",
            )

    def plot_trajectory(
        self,
        ax: plt.Axes,
        *points: Point2D,
        color: str | None = None,
    ) -> plt.Axes:
        """Trace la trajectoire géométrique d'un ou plusieurs points enregistrés pendant animate()."""
        if len(self._history["t"]) == 0:
            raise RuntimeError("Aucune donnée enregistrée : lancez d'abord animate().")

        cibles = points if len(points) > 0 else tuple(self.points_mobiles)
        for pt in cibles:
            pid = id(pt)
            if pid in self._history["pos"] and len(self._history["pos"][pid]) > 1:
                traj = np.array(self._history["pos"][pid])
                ax.plot(
                    traj[:, 0],
                    traj[:, 1],
                    linestyle="--",
                    linewidth=1.3,
                    color=color,
                    label=f"Trajectoire {pt.name or 'P'}",
                )
        return ax

    def plot_kinematics(
        self,
        axes: Sequence[plt.Axes],
        point: Point2D,
        composante: Literal["x", "y", "norm"] = "norm",
    ) -> np.ndarray:
        """Met à jour les courbes position, vitesse et accélération sur `axes` (pendant animate)."""
        ax_arr = np.asarray(axes)
        if len(self._history["t"]) == 0:
            return ax_arr

        t, p_val, v_val, a_val, suffixe = self._extract_kinematics_series(point, composante)
        nom_pt = point.name or "P"

        for sub_ax in ax_arr:
            sub_ax.clear()
            sub_ax.grid(True, alpha=0.3)

        ax_arr[0].plot(t, p_val, color="royalblue", linewidth=1.8, label=f"Position ${nom_pt}{suffixe}(t)$")
        ax_arr[0].set_ylabel("Position")
        ax_arr[0].legend(loc="upper right")

        ax_arr[1].plot(t, v_val, color="darkorange", linewidth=1.8, label=f"Vitesse $v_{{{nom_pt}{suffixe}}}(t)$")
        ax_arr[1].set_ylabel("Vitesse")
        ax_arr[1].legend(loc="upper right")

        ax_arr[2].plot(t, a_val, color="crimson", linewidth=1.8, label=f"Accélération $a_{{{nom_pt}{suffixe}}}(t)$")
        ax_arr[2].set_ylabel("Accélération")
        ax_arr[2].set_xlabel("Temps [s]")
        ax_arr[2].legend(loc="upper right")

        fig = ax_arr[0].get_figure()
        fig.suptitle(f"Cinématique de {nom_pt} (composante : {composante})")
        fig.canvas.draw_idle()
        return ax_arr

    def show_trajectory(
        self,
        *points: Point2D,
        ax: plt.Axes | None = None,
        color: str | None = None,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Affiche les trajectoires complètes enregistrées après l'exécution de animate()."""
        if len(self._history["t"]) == 0:
            raise RuntimeError("Aucune donnée enregistrée : lancez d'abord animate().")

        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 7))
        else:
            fig = ax.get_figure()

        self.draw(ax)
        self.plot_trajectory(ax, *points, color=color)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend()
        return fig, ax

    def show_kinematics(
        self,
        point: Point2D,
        axes: Sequence[plt.Axes] | None = None,
        composante: Literal["x", "y", "norm"] = "norm",
    ) -> tuple[plt.Figure, np.ndarray]:
        """Affiche les courbes position, vitesse et accélération après l'exécution de animate()."""
        if len(self._history["t"]) == 0:
            raise RuntimeError("Aucune donnée enregistrée : lancez d'abord animate().")

        if axes is None:
            fig, ax_arr = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
        else:
            ax_arr = np.asarray(axes)
            fig = ax_arr[0].get_figure()

        self.plot_kinematics(ax_arr, point, composante=composante)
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

    def to_json(self, path: str | Path) -> None : 
        from .serialization import save_mechanism_json
        save_mechanism_json(self, path)

    @classmethod
    def from_json(cls, path: str | Path) -> Mechanism : 
        from .serialization import load_mechanism_json
        return load_mechanism_json(path)


if __name__ == "__main__":
    pass
