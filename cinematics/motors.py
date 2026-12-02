from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, cos, pi, sin
from typing import Any, ClassVar

from .geometry import Point2D, Segment2D


@dataclass(frozen=True)
class MotionLaw:
    """Représente une loi de mouvement q(t) et ses deux premières dérivées temporelles."""

    pos: Callable[[float], float]
    vel: Callable[[float], float] | None = None
    acc: Callable[[float], float] | None = None

    def __call__(self, t: float) -> float:
        return float(self.pos(t))

    def dq(self, t: float, eps: float = 1e-6) -> float:
        if self.vel is not None:
            return float(self.vel(t))
        return float((self.pos(t + eps) - self.pos(t - eps)) / (2.0 * eps))

    def d2q(self, t: float, eps: float = 1e-5) -> float:
        if self.acc is not None:
            return float(self.acc(t))
        if self.vel is not None:
            return float((self.vel(t + eps) - self.vel(t - eps)) / (2.0 * eps))
        return float(
            (self.pos(t + eps) - 2.0 * self.pos(t) + self.pos(t - eps)) / (eps**2)
        )

    @classmethod
    def from_input(
        cls,
        law: MotionLaw | Callable[[float], float] | None,
        q0: float,
        vitesse: float,
    ) -> MotionLaw:
        """Convertit une fonction utilisateur ou une vitesse constante en MotionLaw."""
        if isinstance(law, MotionLaw):
            return law
        if callable(law):
            return cls(pos=law)
        return cls.constant_speed(q0=q0, vitesse=vitesse)

    # --- Lois usuelles préconstruites ---

    @classmethod
    def constant_speed(cls, q0: float, vitesse: float) -> MotionLaw:
        """Mouvement uniforme : q(t) = q0 + vitesse * t."""
        return cls(
            pos=lambda t: q0 + vitesse * t,
            vel=lambda t: vitesse,
            acc=lambda t: 0.0,
        )

    @classmethod
    def sinusoidal(
        cls, q0: float, amplitude: float, frequence: float, phase: float = 0.0
    ) -> MotionLaw:
        """Mouvement harmonique : q(t) = q0 + A * sin(2*pi*f*t + phi)."""
        w = 2.0 * pi * frequence
        return cls(
            pos=lambda t: q0 + amplitude * sin(w * t + phase),
            vel=lambda t: amplitude * w * cos(w * t + phase),
            acc=lambda t: -amplitude * (w**2) * sin(w * t + phase),
        )

    @classmethod
    def polynomial_5(
        cls, q0: float, q1: float, duration: float, t_start: float = 0.0
    ) -> MotionLaw:
        """Trajectoire lisse (jerk nul aux extrémités) de q0 à q1 sur `duration` secondes."""
        dq = q1 - q0

        def s_and_derivs(t: float) -> tuple[float, float, float]:
            if t <= t_start:
                return 0.0, 0.0, 0.0
            if t >= t_start + duration:
                return 1.0, 0.0, 0.0
            u = (t - t_start) / duration
            s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            ds = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / duration
            d2s = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (duration**2)
            return s, ds, d2s

        return cls(
            pos=lambda t: q0 + dq * s_and_derivs(t)[0],
            vel=lambda t: dq * s_and_derivs(t)[1],
            acc=lambda t: dq * s_and_derivs(t)[2],
        )


class Motor(ABC):

    STATE_KEYS: ClassVar[list[str]]

    def __init__(
        self,
        vitesse: float = 1.0,
        val_min: float | None = None,
        val_max: float | None = None,
        law: MotionLaw | Callable[[float], float] | None = None,
    ) -> None:
        self.t: float = 0.0
        self.vitesse: float = vitesse
        self.acceleration: float = 0.0
        self.val_min = val_min
        self.val_max = val_max

        self.initial_value: float = 0.0
        self.initial_vitesse: float = vitesse
        self.target_value: float = 0.0
        self._prev_value: float = 0.0
        self._prev_vitesse: float = vitesse

        self._raw_law = law
        self.custom_law: MotionLaw | None = None

    def _finalize_init(self, q0: float) -> None:
        """Finalise l'état initial du moteur après calcul de la géométrie initiale q0."""
        self.initial_value = q0
        self.target_value = q0
        self._prev_value = q0

        if self._raw_law is not None:
            self.custom_law = MotionLaw.from_input(
                self._raw_law, q0=q0, vitesse=self.vitesse
            )
            self.target_value = self.custom_law(0.0)
            self.vitesse = self.custom_law.dq(0.0)
            self.acceleration = self.custom_law.d2q(0.0)
            self.initial_value = self.target_value
            self.initial_vitesse = self.vitesse

    def set_target(self, value: float) -> None:
        self.target_value = value

    def reverse(self) -> None:
        """Inverse le sens du moteur (mode vitesse constante)."""
        self.vitesse = -self.vitesse

    def _update_constant_speed(self, dt: float, blocked: bool = False) -> None:
        if blocked:
            # Restaure l'état avant le pas bloquant et inverse le sens d'origine
            self.target_value = self._prev_value
            self.vitesse = -self._prev_vitesse
            return

        # Sauvegarde l'état valide avant modification
        self._prev_value = self.target_value
        self._prev_vitesse = self.vitesse

        nouvelle_valeur = self.target_value + self.vitesse * dt

        # Inversion sur les limites définies (val_min / val_max)
        if self.val_max is not None and nouvelle_valeur >= self.val_max:
            nouvelle_valeur = self.val_max
            self.vitesse = -abs(self.vitesse)
        elif self.val_min is not None and nouvelle_valeur <= self.val_min:
            nouvelle_valeur = self.val_min
            self.vitesse = abs(self.vitesse)

        self.target_value = nouvelle_valeur
        self.acceleration = 0.0

    def reset(self) -> None:
        """Réinitialise le moteur à t = 0."""
        self.t = 0.0
        if self.custom_law is not None:
            self.target_value = self.custom_law(0.0)
            self.vitesse = self.custom_law.dq(0.0)
            self.acceleration = self.custom_law.d2q(0.0)
        else:
            self.target_value = self.initial_value
            self.vitesse = self.initial_vitesse
            self.acceleration = 0.0
        self._prev_value = self.target_value
        self._prev_vitesse = self.vitesse

    def update(self, dt: float, blocked: bool = False) -> None:
        if self.custom_law is not None:
            if blocked:
                # Revenir au pas précédent si la loi dépasse une butée géométrique
                self.t = max(0.0, self.t - dt)
            else:
                self.t += dt
            self.target_value = self.custom_law(self.t)
            self.vitesse = self.custom_law.dq(self.t)
            self.acceleration = self.custom_law.d2q(self.t)
        else:
            self._update_constant_speed(dt, blocked=blocked)

    @abstractmethod
    def equations(self) -> list[float]: ...

    @abstractmethod
    def dt_equations(self) -> list[float]: ...

    @abstractmethod
    def d2t_equations(self) -> list[float]: ...

    @abstractmethod
    def get_state(self) -> dict[str, Any]: ...


class MotorRotatif2D(Motor):

    STATE_KEYS: ClassVar[list[str]] = ["target_angle", "actual_angle", "vitesse"]

    def __init__(
        self,
        segment: Segment2D,
        angle_initial: float | None = None,  # [rad]
        vitesse_angulaire: float = pi / 4,  # [rad/s]
        angle_min: float | None = None,  # [rad]
        angle_max: float | None = None,  # [rad]
        law: MotionLaw | Callable[[float], float] | None = None,
    ) -> None:
        super().__init__(
            vitesse_angulaire, val_min=angle_min, val_max=angle_max, law=law
        )
        self.segment = segment

        if angle_initial is None:
            u = self.segment.vector_director
            q0 = atan2(u[1], u[0])
        else:
            q0 = angle_initial

        self._finalize_init(q0)

    @property
    def target_angle(self) -> float:
        return self.target_value

    def equations(self) -> list[float]:
        u = self.segment.vector_director
        actual_angle = atan2(u[1], u[0])
        d_theta = (actual_angle - self.target_angle + pi) % (2 * pi) - pi
        return [d_theta]

    def dt_equations(self) -> list[float]:
        return [-self.vitesse]

    def d2t_equations(self) -> list[float]:
        return [-self.acceleration]

    def get_state(self) -> dict[str, float]:
        u = self.segment.vector_director
        actual_angle = atan2(u[1], u[0])
        return {
            "target_angle": self.target_angle,
            "actual_angle": actual_angle,
            "vitesse": self.vitesse,
        }


class MotorLinear2D(Motor):

    STATE_KEYS: ClassVar[list[str]] = ["target_length", "actual_length", "vitesse"]

    def __init__(
        self,
        point1: Point2D,
        point2: Point2D,
        course_initial: float | None = None,
        vitesse_lineaire: float = 1.0,
        course_min: float | None = None,
        course_max: float | None = None,
        law: MotionLaw | Callable[[float], float] | None = None,
    ) -> None:
        super().__init__(
            vitesse_lineaire, val_min=course_min, val_max=course_max, law=law
        )
        self.point1 = point1
        self.point2 = point2

        q0 = (
            course_initial
            if course_initial is not None
            else point1.distance(point2)
        )
        self._finalize_init(q0)

    @property
    def target_length(self) -> float:
        return self.target_value

    def equations(self) -> list[float]:
        dx = self.point2.x - self.point1.x
        dy = self.point2.y - self.point1.y
        return [(dx**2 + dy**2) - self.target_length**2]

    def dt_equations(self) -> list[float]:
        # d/dt (-L(t)^2) = -2 * L(t) * dL/dt
        return [-2.0 * self.target_length * self.vitesse]

    def d2t_equations(self) -> list[float]:
        # d²/dt² (-L(t)^2) = -2 * ((dL/dt)^2 + L(t) * d²L/dt²)
        return [-2.0 * (self.vitesse**2 + self.target_length * self.acceleration)]

    def get_state(self) -> dict[str, float]:
        actual_length = self.point1.distance(self.point2)
        return {
            "target_length": self.target_length,
            "actual_length": actual_length,
            "vitesse": self.vitesse,
        }