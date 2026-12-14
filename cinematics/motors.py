# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/motors.py                               #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Wednesday, 09 December 2026 10:23:38 PM    #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 08:23:28 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""Time-dependent motion laws and 2D kinematic actuators (rotary and linear motors)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, cos, pi, sin
from typing import Any, ClassVar

from .constants import MotorName
from .geometry import Point2D, Segment2D


@dataclass(frozen=True)
class MotionLaw:
    """Analytical or numerically differentiated time-motion law `q(t)`.

    Attributes:
        pos (Callable[[float], float]): Position function `q(t)` [rad or m].
        vel (Callable[[float], float] | None): Optional analytical velocity `dq/dt` [rad/s or m/s].
        acc (Callable[[float], float] | None): Optional analytical acceleration `d2q/dt2` [rad/s^2 or m/s^2].
    """

    pos: Callable[[float], float]
    vel: Callable[[float], float] | None = None
    acc: Callable[[float], float] | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any] | None:
        """Return a JSON-serializable representation for built-in laws, or `None` for custom callables."""
        return dict(self.metadata) if self.metadata is not None else None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MotionLaw:
        """Reconstruct a built-in `MotionLaw` from its serialized dictionary.

        Args:
            data (dict[str, Any]): Serialized law dictionary produced by `to_dict()`.

        Returns:
            MotionLaw: Reconstructed motion law instance.

        Raises:
            ValueError: If `data["type"]` is not a supported built-in motion law.
        """
        law_type = data.get("type")
        if law_type == "constant_speed":
            return cls.constant_speed(q0=float(data["q0"]), velocity=float(data["velocity"]))
        if law_type == "sinusoidal":
            return cls.sinusoidal(
                q0=float(data["q0"]),
                amplitude=float(data["amplitude"]),
                frequency=float(data["frequency"]),
                phase=float(data.get("phase", 0.0)),
            )
        if law_type == "polynomial_5":
            return cls.polynomial_5(
                q0=float(data["q0"]),
                q1=float(data["q1"]),
                duration=float(data["duration"]),
                t_start=float(data.get("t_start", 0.0)),
            )
        raise ValueError(f"Unsupported MotionLaw type: '{law_type}'.")

    def __call__(self, t: float) -> float:
        """Evaluate position `q(t)` at time `t` [s]."""
        return float(self.pos(t))

    def dq(self, t: float, eps: float = 1e-6) -> float:
        """Evaluate first time derivative `dq/dt` at time `t` [s].

        Uses analytical `vel(t)` if provided, otherwise central finite differences.
        """
        if self.vel is not None:
            return float(self.vel(t))
        return float((self.pos(t + eps) - self.pos(t - eps)) / (2.0 * eps))

    def d2q(self, t: float, eps: float = 1e-5) -> float:
        """Evaluate second time derivative `d2q/dt2` at time `t` [s].

        Uses analytical `acc(t)` if provided, otherwise central finite differences
        on `vel` or `pos`.
        """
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
        velocity: float,
    ) -> MotionLaw:
        """Convert a user callable or constant velocity into a MotionLaw."""
        if isinstance(law, MotionLaw):
            return law
        if callable(law):
            return cls(pos=law)
        return cls.constant_speed(q0=q0, velocity=velocity)

    # --- Prebuilt standard motion laws ---

    @classmethod
    def constant_speed(cls, q0: float, velocity: float) -> MotionLaw:
        """Uniform motion: q(t) = q0 + velocity * t."""
        return cls(
            pos=lambda t: q0 + velocity * t,
            vel=lambda t: velocity,
            acc=lambda t: 0.0,
            metadata={
                "type": "constant_speed",
                "q0": float(q0),
                "velocity": float(velocity),
            },
        )

    @classmethod
    def sinusoidal(
        cls, q0: float, amplitude: float, frequency: float, phase: float = 0.0
    ) -> MotionLaw:
        """Harmonic motion: q(t) = q0 + A * sin(2*pi*f*t + phi)."""
        w = 2.0 * pi * frequency
        return cls(
            pos=lambda t: q0 + amplitude * sin(w * t + phase),
            vel=lambda t: amplitude * w * cos(w * t + phase),
            acc=lambda t: -amplitude * (w**2) * sin(w * t + phase),
            metadata={
                "type": "sinusoidal",
                "q0": float(q0),
                "amplitude": float(amplitude),
                "frequency": float(frequency),
                "phase": float(phase),
            },
        )

    @classmethod
    def polynomial_5(
        cls, q0: float, q1: float, duration: float, t_start: float = 0.0
    ) -> MotionLaw:
        """Smooth 5th-order polynomial trajectory (zero jerk at endpoints) from `q0` to `q1` over `duration` [s]."""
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
            metadata={
                "type": "polynomial_5",
                "q0": float(q0),
                "q1": float(q1),
                "duration": float(duration),
                "t_start": float(t_start),
            },
        )


class Motor(ABC):
    """Abstract base class for kinematic actuators driving a scalar coordinate `q(t)`.

    Attributes:
        STATE_KEYS (ClassVar[list[str]]): Keys returned by `get_state()`.
        t (float): Current simulation time [s].
        velocity (float): Current target velocity `dq/dt` [rad/s or m/s].
        acceleration (float): Current target acceleration `d2q/dt2` [rad/s^2 or m/s^2].
        val_min (float | None): Optional lower bound on `q` for constant-speed reversal.
        val_max (float | None): Optional upper bound on `q` for constant-speed reversal.
        target_value (float): Current target generalized coordinate `q(t)`.
        custom_law (MotionLaw | None): Optional user-supplied `MotionLaw`.
    """

    STATE_KEYS: ClassVar[list[str]]

    def __init__(
        self,
        velocity: float = 1.0,
        val_min: float | None = None,
        val_max: float | None = None,
        law: MotionLaw | Callable[[float], float] | None = None,
    ) -> None:
        self.t: float = 0.0
        self.velocity: float = velocity
        self.acceleration: float = 0.0
        self.val_min = val_min
        self.val_max = val_max

        self.initial_value: float = 0.0
        self.initial_velocity: float = velocity
        self.target_value: float = 0.0
        self._prev_value: float = 0.0
        self._prev_velocity: float = velocity

        self._raw_law = law
        self.custom_law: MotionLaw | None = None

    def _finalize_init(self, q0: float) -> None:
        """Finalize initial motor state after computing initial geometry q0."""
        self.initial_value = q0
        self.target_value = q0
        self._prev_value = q0

        if self._raw_law is not None:
            self.custom_law = MotionLaw.from_input(
                self._raw_law, q0=q0, velocity=self.velocity
            )
            self.target_value = self.custom_law(0.0)
            self.velocity = self.custom_law.dq(0.0)
            self.acceleration = self.custom_law.d2q(0.0)
            self.initial_value = self.target_value
            self.initial_velocity = self.velocity

    def set_target(self, value: float) -> None:
        self.target_value = value

    def reverse(self) -> None:
        """Reverse motor direction (constant-speed mode)."""
        self.velocity = -self.velocity

    def _update_constant_speed(self, dt: float, blocked: bool = False) -> None:
        if blocked:
            # Restore state prior to the blocking step and reverse original direction
            self.target_value = self._prev_value
            self.velocity = -self._prev_velocity
            return

        # Save valid state before advancing
        self._prev_value = self.target_value
        self._prev_velocity = self.velocity

        new_value = self.target_value + self.velocity * dt

        # Reverse at configured bounds (val_min / val_max)
        if self.val_max is not None and new_value >= self.val_max:
            new_value = self.val_max
            self.velocity = -abs(self.velocity)
        elif self.val_min is not None and new_value <= self.val_min:
            new_value = self.val_min
            self.velocity = abs(self.velocity)

        self.target_value = new_value
        self.acceleration = 0.0

    def reset(self) -> None:
        """Reset motor state to t = 0."""
        self.t = 0.0
        if self.custom_law is not None:
            self.target_value = self.custom_law(0.0)
            self.velocity = self.custom_law.dq(0.0)
            self.acceleration = self.custom_law.d2q(0.0)
        else:
            self.target_value = self.initial_value
            self.velocity = self.initial_velocity
            self.acceleration = 0.0
        self._prev_value = self.target_value
        self._prev_velocity = self.velocity

    def update(self, dt: float, blocked: bool = False) -> None:
        if self.custom_law is not None:
            if blocked:
                # Step back in time if the law hits a geometric limit
                self.t = max(0.0, self.t - dt)
            else:
                self.t += dt
            self.target_value = self.custom_law(self.t)
            self.velocity = self.custom_law.dq(self.t)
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


class RotaryMotor2D(Motor):
    """2D rotary actuator prescribing the absolute orientation angle of a `Segment2D`.

    Attributes:
        segment (Segment2D): Driven segment.
    """

    STATE_KEYS: ClassVar[list[str]] = ["target_angle", "actual_angle", "velocity"]

    def __init__(
        self,
        segment: Segment2D,
        initial_angle: float | None = None,  # [rad]
        angular_velocity: float = pi / 4,  # [rad/s]
        angle_min: float | None = None,  # [rad]
        angle_max: float | None = None,  # [rad]
        law: MotionLaw | Callable[[float], float] | None = None,
    ) -> None:
        super().__init__(
            angular_velocity, val_min=angle_min, val_max=angle_max, law=law
        )
        self.segment = segment

        if initial_angle is None:
            u = self.segment.direction_vector
            q0 = atan2(u[1], u[0])
        else:
            q0 = initial_angle

        self._finalize_init(q0)

    @property
    def target_angle(self) -> float:
        return self.target_value

    def equations(self) -> list[float]:
        u = self.segment.direction_vector
        actual_angle = atan2(u[1], u[0])
        d_theta = (actual_angle - self.target_angle + pi) % (2 * pi) - pi
        return [d_theta]

    def dt_equations(self) -> list[float]:
        return [-self.velocity]

    def d2t_equations(self) -> list[float]:
        return [-self.acceleration]

    def get_state(self) -> dict[str, float]:
        u = self.segment.direction_vector
        actual_angle = atan2(u[1], u[0])
        return {
            "target_angle": self.target_angle,
            "actual_angle": actual_angle,
            "velocity": self.velocity,
        }


class LinearMotor2D(Motor):
    """2D linear actuator prescribing the Euclidean distance between two `Point2D` instances.

    Attributes:
        point1 (Point2D): First endpoint.
        point2 (Point2D): Second endpoint.
    """

    STATE_KEYS: ClassVar[list[str]] = ["target_length", "actual_length", "velocity"]

    def __init__(
        self,
        point1: Point2D,
        point2: Point2D,
        initial_length: float | None = None,
        linear_velocity: float = 1.0,
        min_length: float | None = None,
        max_length: float | None = None,
        law: MotionLaw | Callable[[float], float] | None = None,
    ) -> None:
        super().__init__(
            linear_velocity, val_min=min_length, val_max=max_length, law=law
        )
        self.point1 = point1
        self.point2 = point2

        q0 = (
            initial_length
            if initial_length is not None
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
        return [-2.0 * self.target_length * self.velocity]

    def d2t_equations(self) -> list[float]:
        # d²/dt² (-L(t)^2) = -2 * ((dL/dt)^2 + L(t) * d²L/dt²)
        return [-2.0 * (self.velocity**2 + self.target_length * self.acceleration)]

    def get_state(self) -> dict[str, float]:
        actual_length = self.point1.distance(self.point2)
        return {
            "target_length": self.target_length,
            "actual_length": actual_length,
            "velocity": self.velocity,
        }


MOTOR: dict[str, Motor] = {
    MotorName.LINEAR: LinearMotor2D,
    MotorName.ROTARY: RotaryMotor2D
}