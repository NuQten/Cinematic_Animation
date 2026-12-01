from abc import ABC, abstractmethod
from math import atan2, pi
from typing import Any, ClassVar

from .geometry import Point2D, Segment2D, Structure2D, det_2_vector2d, to_structure2d


class Motor(ABC):

    STATE_KEYS: ClassVar[list[str]]

    def __init__(
            self, 
            vitesse: float = 1.0,
            val_min: float | None = None,
            val_max: float | None = None,
    ) -> None:
        
        self.vitesse = vitesse
        self.val_min = val_min
        self.val_max = val_max
        self.target_value: float = 0.0
        self._prev_value: float = 0.0
        self._prev_vitesse: float = vitesse

    def set_target(self, value: float) -> None:
        self.target_value = value

    def reverse(self) -> None:
        """Inverse le sens du moteur."""
        self.vitesse = -self.vitesse
    
    def update(self, dt: float, blocked: bool = False) -> None:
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

    @abstractmethod
    def equations(self) -> list[float]: ...

    @abstractmethod
    def dt_equations(self) -> list[float]: ...
    
    @abstractmethod
    def d2t_equations(self) -> list[float]: ...

    @abstractmethod
    def get_state(self) -> dict[str, Any]: ...

class MotorRotatif2D(Motor): 

    STATE_KEYS: ClassVar[list[str]] = ['target_angle', 'actual_angle', 'vitesse']

    def __init__(
            self, 
            segment: Segment2D, 
            angle_initial: float | None = None,    # [rad]
            vitesse_angulaire: float = pi/4,       # [rad/s]
            angle_min: float | None = None,        # [rad]
            angle_max: float | None = None,        # [rad]
    ) -> None:

        super().__init__(vitesse_angulaire, val_min=angle_min, val_max=angle_max)
        self.segment = segment

        if angle_initial is None:
            u = self.segment.vector_director
            self.target_value = atan2(u[1], u[0])
        else:
            self.target_value = angle_initial

    @property
    def target_angle(self) -> float:
        return self.target_value

    def equations(self) -> list[float]:
        u = self.segment.vector_director
        actual_angle = atan2(u[1], u[0])

        d_theta = (actual_angle - self.target_angle + pi)%(2*pi) - pi

        return [d_theta]

    def dt_equations(self) -> list[float]:
        return[-self.vitesse]

    def d2t_equations(self) -> list[float]:
        return [0.0]

    def get_state(self) -> dict[str, float]:
        u = self.segment.vector_director
        actual_angle = atan2(u[1], u[0])
        return {
            'target_angle': self.target_angle,
            'actual_angle': actual_angle,
            'vitesse': self.vitesse
        }


class MotorLinear2D(Motor):

    STATE_KEYS: ClassVar[list[str]] = ['target_length', 'actual_length', 'vitesse']

    def __init__(
            self, 
            point1: Point2D, 
            point2: Point2D, 
            course_initial: float | None = None,
            vitesse_lineaire: float = 1.0,
            course_min: float | None = None,
            course_max: float | None = None,
    ) -> None:

        super().__init__(vitesse_lineaire, val_min=course_min, val_max=course_max)
        self.point1 = point1
        self.point2 = point2

        self.target_value = (
            course_initial if course_initial is not None else point1.distance(point2)
        )

    @property
    def target_length(self) -> float:
        return self.target_value


    def equations(self) -> list[float]:

        dx = self.point2.x - self.point1.x
        dy = self.point2.y - self.point1.y
        return [(dx**2 + dy**2) - self.target_length**2]

    def dt_equations(self) -> list[float]:
        return [-2.0 * self.target_length * self.vitesse]

    def d2t_equations(self) -> list[float]:
        return [-2.0 * self.vitesse**2]

    def get_state(self) -> dict[str, float]:
        actual_length = self.point1.distance(self.point2)
        return {
            'target_length': self.target_length,
            'actual_length': actual_length,
            'vitesse': self.vitesse
        }