# ruff: noqa: CODE
# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/__init__.py                             #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Wednesday, 09 December 2026 10:11:44 PM    #
# Author: Unknown                                          #
# -------------------------------------------------------- #
# Last Modified: Wednesday, 09 December 2026 10:19:15 PM   #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""Public API for the 2D planar kinematics simulation package."""

from .constants import (
    TOLERANCE,
    Colors,
    SystemStatus,
)
from .errors import JunctionError
from .geometry import (
    Ground2D,
    Line2D,
    Point2D,
    Segment2D,
    Structure2D,
    cross_2d,
    to_structure2d,
)
from .joints import (
    FixedJoint2D,
    Joint,
    PinSlotJoint2D,
    PrismaticJoint2D,
    RevoluteJoint2D,
)
from .mechanism import Mechanism
from .motors import LinearMotor2D, MotionLaw, Motor, RotaryMotor2D

__all__ = [
    "TOLERANCE",
    "Colors",
    "FixedJoint2D",
    "Ground2D",
    "Joint",
    "JunctionError",
    "Line2D",
    "LinearMotor2D",
    "Mechanism",
    "MotionLaw",
    "Motor",
    "PinSlotJoint2D",
    "Point2D",
    "PrismaticJoint2D",
    "RevoluteJoint2D",
    "RotaryMotor2D",
    "Segment2D",
    "Structure2D",
    "SystemStatus",
    "cross_2d",
    "to_structure2d",
]