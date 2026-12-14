# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/serialization.py                        #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Wednesday, 09 December 2026 10:23:14 PM    #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Wednesday, 09 December 2026 10:23:30 PM   #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""JSON serialization and deserialization for `Mechanism` models."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from .constants import Colors
from .geometry import Ground2D, Point2D, Segment2D, Structure2D
from .joints import (
    FixedJoint2D,
    Joint,
    PinSlotJoint2D,
    PrismaticJoint2D,
    RevoluteJoint2D,
)
from .mechanism import Mechanism
from .motors import LinearMotor2D, MotionLaw, Motor, RotaryMotor2D


def mechanism_to_dict(mechanism: Mechanism) -> dict[str, Any]:
    """Serialize a `Mechanism` and its shared geometry into a JSON-compatible dictionary.

    Args:
        mechanism (Mechanism): Mechanism instance to serialize.

    Returns:
        dict[str, Any]: Dictionary containing points, segments, structures, ground,
            joints, motors, and solver settings.

    Raises:
        TypeError: If an unsupported joint or motor type is encountered.
    """

    # Track already-serialized objects to preserve shared references
    point_to_id: dict[int, str] = {}
    segment_to_id: dict[int, str] = {}
    structure_to_id: dict[int, str] = {}

    points_data: list[dict[str, Any]] = []
    segments_data: list[dict[str, Any]] = []
    structures_data: list[dict[str, Any]] = []

    def register_point(pt: Point2D) -> str:
        obj_id = id(pt)
        if obj_id not in point_to_id:
            pt_id = f"pt_{len(point_to_id)}"
            point_to_id[obj_id] = pt_id
            points_data.append(
                {
                    "id": pt_id,
                    "name": pt.name,
                    "x": float(pt.x),
                    "y": float(pt.y),
                }
            )

        return point_to_id[obj_id]

    def register_segment(seg: Segment2D) -> str:
        obj_id = id(seg)
        if obj_id not in segment_to_id:
            pt_1 = register_point(seg.point1)
            pt_2 = register_point(seg.point2)
            seg_id = f"seg_{len(segment_to_id)}"
            segment_to_id[obj_id] = seg_id
            segments_data.append(
                {
                    "id": seg_id,
                    "point1": pt_1,
                    "point2": pt_2,
                    "color": seg.color,
                }
            )

        return segment_to_id[obj_id]

    def register_structure(st: Structure2D) -> str:
        obj_id = id(st)
        if obj_id not in structure_to_id:
            seg_ids = [register_segment(seg) for seg in st.segments]
            st_id = f"st_{len(structure_to_id)}"
            structure_to_id[obj_id] = st_id
            structures_data.append(
                {
                    "id": st_id,
                    "name": st.name,
                    "segments": seg_ids,
                    "color": st.color,
                }
            )

        return structure_to_id[obj_id]

    # 1. Register ground and moving structures
    ground_st_id = register_structure(mechanism.ground.structure)
    for st in mechanism.structures:
        register_structure(st)

    # 2. Ground metadata
    ground_data: dict[str, Any] = {
        "structure": ground_st_id,
        "point": register_point(mechanism.ground.anchor_point),
        "orientation": getattr(mechanism.ground, "orientation", "x"),
        "invert": getattr(mechanism.ground, "invert", False),
        "color": getattr(mechanism.ground, "color", Colors.BLACK),
    }

    # 3. Joints metadata
    joints_data: list[dict[str, Any]] = []
    for joint in mechanism.joints:
        if isinstance(joint, (RevoluteJoint2D, FixedJoint2D)):
            joints_data.append(
                {
                    "type": joint.__class__.__name__,
                    "structure1": register_structure(joint.structure1),
                    "structure2": register_structure(joint.structure2),
                    "point1": register_point(joint.point1),
                    "point2": register_point(joint.point2),
                }
            )
        elif isinstance(joint, (PrismaticJoint2D, PinSlotJoint2D)):
            joints_data.append(
                {
                    "type": joint.__class__.__name__,
                    "rail_structure": register_structure(joint.rail_structure),
                    "moving_structure": register_structure(joint.moving_structure),
                    "guide_segment": register_segment(joint.guide_segment),
                    "sliding_point": register_point(joint.sliding_point),
                }
            )
        else:
            raise TypeError(f"{joint.__class__.__name__} is not a supported joint")

    # 4. Motors metadata
    motors_data: list[dict[str, Any]] = []
    for motor in mechanism.motors:
        law_data: dict[str, Any] | None = None
        if motor.custom_law is not None:
            law_data = motor.custom_law.to_dict()
            if law_data is None:
                warnings.warn(
                    f"{motor.__class__.__name__} uses a non-serializable custom MotionLaw; "
                    "omitting 'law' from serialized output.",
                    UserWarning,
                    stacklevel=2,
                )

        if isinstance(motor, RotaryMotor2D):
            entry: dict[str, Any] = {
                "type": motor.__class__.__name__,
                "segment": register_segment(motor.segment),
                "initial_angle": motor.target_angle,
                "angular_velocity": motor.velocity,
                "angle_min": motor.val_min,
                "angle_max": motor.val_max,
            }
            if law_data is not None:
                entry["law"] = law_data
            motors_data.append(entry)
        elif isinstance(motor, LinearMotor2D):
            entry = {
                "type": motor.__class__.__name__,
                "point1": register_point(motor.point1),
                "point2": register_point(motor.point2),
                "initial_length": motor.target_length,
                "linear_velocity": motor.velocity,
                "min_length": motor.val_min,
                "max_length": motor.val_max,
            }
            if law_data is not None:
                entry["law"] = law_data
            motors_data.append(entry)
        else:
            raise TypeError(f"{motor.__class__.__name__} is not a supported motor")

    return {
        "name": mechanism.name,
        "points": points_data,
        "segments": segments_data,
        "structures": structures_data,
        "ground": ground_data,
        "joints": joints_data,
        "motors": motors_data,
        "joint_radius": mechanism.joint_radius,
        "tolerance": mechanism.tolerance,
        "distance_unit": mechanism.distance_unit,
    }


def mechanism_from_dict(data: dict[str, Any]) -> Mechanism:
    """Reconstruct a `Mechanism` from a dictionary (supports English and legacy French keys).

    Args:
        data (dict[str, Any]): Serialized mechanism dictionary.

    Returns:
        Mechanism: Reconstructed mechanism instance.

    Raises:
        TypeError: If an unknown joint or motor type is specified.
    """

    # 1. Points
    points_by_id: dict[str, Point2D] = {}
    for pt in data["points"]:
        pt_id = pt["id"]
        points_by_id[pt_id] = Point2D(pt["x"], pt["y"], name=pt["name"])

    # 2. Segments
    segments_by_id: dict[str, Segment2D] = {}
    for seg in data["segments"]:
        seg_id = seg["id"]
        segments_by_id[seg_id] = Segment2D(
            points_by_id[seg["point1"]],
            points_by_id[seg["point2"]],
            color=seg["color"],
        )

    # 3. Structures
    structures_by_id: dict[str, Structure2D] = {}
    for st in data["structures"]:
        st_id = st["id"]
        segment_list = [segments_by_id[seg_id] for seg_id in st["segments"]]
        structures_by_id[st_id] = Structure2D(
            *segment_list,
            name=st["name"],
            color=st["color"],
        )

    # 4. Ground (supports both English and legacy French keys)
    ground_info = data["ground"] if "ground" in data else data["bati"]
    ground_st_id = ground_info.get("structure") or ground_info["bati"]
    ground = Ground2D(
        structures_by_id[ground_st_id],
        points_by_id[ground_info["point"]],
        orientation=ground_info["orientation"],
        invert=ground_info.get("invert", ground_info.get("inverser", False)),
        color=ground_info["color"],
    )

    # 5. Moving structures
    structures = [
        st for st_id, st in structures_by_id.items() if st_id != ground_st_id
    ]

    # 6. Joints (supports both English and legacy French class names / keys)
    joints: list[Joint] = []
    raw_joints = data.get("joints", data.get("liaisons", []))
    for joint in raw_joints:
        j_type = joint["type"]
        if j_type in ("FixedJoint2D", "LiaisonEncastrement2D"):
            joints.append(
                FixedJoint2D(
                    structures_by_id[joint["structure1"]],
                    structures_by_id[joint["structure2"]],
                    points_by_id[joint["point1"]],
                    points_by_id[joint["point2"]],
                )
            )
        elif j_type in ("RevoluteJoint2D", "LiaisonPivot2D"):
            joints.append(
                RevoluteJoint2D(
                    structures_by_id[joint["structure1"]],
                    structures_by_id[joint["structure2"]],
                    points_by_id[joint["point1"]],
                    points_by_id[joint["point2"]],
                )
            )
        elif j_type in ("PrismaticJoint2D", "LiaisonGlissiere2D"):
            joints.append(
                PrismaticJoint2D(
                    structures_by_id[joint.get("rail_structure", joint.get("structure_rail"))],
                    structures_by_id[joint.get("moving_structure", joint.get("structure_mobile"))],
                    segments_by_id[joint.get("guide_segment", joint.get("segment_directeur"))],
                    points_by_id[joint.get("sliding_point", joint.get("point_coulissant"))],
                )
            )
        elif j_type in ("PinSlotJoint2D", "LiaisonPivotGlissant2D"):
            joints.append(
                PinSlotJoint2D(
                    structures_by_id[joint.get("rail_structure", joint.get("structure_rail"))],
                    structures_by_id[joint.get("moving_structure", joint.get("structure_mobile"))],
                    segments_by_id[joint.get("guide_segment", joint.get("segment_directeur"))],
                    points_by_id[joint.get("sliding_point", joint.get("point_coulissant"))],
                )
            )
        else:
            raise TypeError(f"{j_type} is not a supported joint")

    # 7. Motors (supports both English and legacy French class names / keys)
    motors: list[Motor] = []
    raw_motors = data.get("motors", data.get("moteurs", []))
    for motor in raw_motors:
        m_type = motor["type"]
        raw_law = motor.get("law")
        law = MotionLaw.from_dict(raw_law) if raw_law is not None else None
        if m_type in ("LinearMotor2D", "MotorLinear2D"):
            motors.append(
                LinearMotor2D(
                    points_by_id[motor["point1"]],
                    points_by_id[motor["point2"]],
                    initial_length=motor.get("initial_length", motor.get("course_initial")),
                    linear_velocity=motor.get("linear_velocity", motor.get("vitesse_lineaire")),
                    min_length=motor.get("min_length", motor.get("course_min")),
                    max_length=motor.get("max_length", motor.get("course_max")),
                    law=law,
                )
            )
        elif m_type in ("RotaryMotor2D", "MotorRotatif2D"):
            motors.append(
                RotaryMotor2D(
                    segments_by_id[motor["segment"]],
                    initial_angle=motor.get("initial_angle", motor.get("angle_initial")),
                    angular_velocity=motor.get("angular_velocity", motor.get("vitesse_angulaire")),
                    angle_min=motor["angle_min"],
                    angle_max=motor["angle_max"],
                    law=law,
                )
            )
        else:
            raise TypeError(f"{m_type} is not a supported motor")

    mechanism = Mechanism(
        ground=ground,
        structures=structures,
        joints=joints,
        motors=motors,
        name=data["name"],
        joint_radius=data.get("joint_radius", data.get("rayon_liaison")),
        tolerance=data["tolerance"],
        distance_unit=data.get("distance_unit"),
    )

    return mechanism


def save_mechanism_json(mechanism: Mechanism, path: str | Path) -> None:
    """Write a serialized `Mechanism` to a JSON file.

    Args:
        mechanism (Mechanism): Mechanism instance to save.
        path (str | Path): Destination JSON file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mechanism_to_dict(mechanism), f, indent=4, ensure_ascii=False)


def load_mechanism_json(path: str | Path) -> Mechanism:
    """Load a `Mechanism` from a JSON file.

    Args:
        path (str | Path): Source JSON file path.

    Returns:
        Mechanism: Reconstructed mechanism instance.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return mechanism_from_dict(data)

