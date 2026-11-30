from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy import optimize
from collections.abc import Callable, Sequence
from pathlib import Path


from .geometry import Point2D, Structure2D, Segment2D, Bati2D, to_structure2d
from .joints import Liaison
from .motors import Motor
from .constants import Colors, Statut, TOLERANCE, RAYON_LAISON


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
        self.is_solved: bool = True
        self.bloquage: bool = True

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
                self.is_solved = True
                return True
        
        self._update_positions(X)
        self.is_solved = False
        return False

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
        for motor in self.motors:
            motor.update(dt)

        # 2. Résout la géométrie
        if not self.solve():
            # Si bloquage=False, on recule d'un pas et on inverse le sens des moteurs
            if not self.bloquage:
                for motor in self.motors:
                    motor.update(dt, blocked=True)
                self.solve()

        self.draw(ax)

        return []

    def animate(
        self,
        ax: plt.Axes,
        dt: float = 0.05,
        frames: int = 200,
        repeat: bool = True,
        bloquage: bool = True
    ) -> FuncAnimation:

        self.bloquage = bloquage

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

    def to_json(self, path: str | Path) -> None : 
        from .serialization import save_mechanism_json
        save_mechanism_json(self, path)

    @classmethod
    def from_json(cls, path: str | Path) -> Mechanism : 
        from .serialization import load_mechanism_json
        return load_mechanism_json(path)


if __name__ == "__main__":
    pass
