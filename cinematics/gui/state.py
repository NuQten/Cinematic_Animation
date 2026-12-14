# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/gui/state.py                            #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Thursday, 10 December 2026 11:36:59 AM     #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 06:14:14 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

from __future__ import annotations

from typing import get_args

from ..constants import (
    DISTANCE_UNIT,
    DISTANCE_UNIT_VALUE,
    JOINT_RADIUS,
    TOLERANCE,
    Colors,
    JointName,
    MotorName,
)
from ..geometry import Ground2D, Point2D, Segment2D, Structure2D
from ..joints import (
    JOINT,
    Joint,
)
from ..mechanism import Mechanism
from ..motors import MOTOR, Motor


class EditorState: 

    def __init__(
            self, 
            name: str = 'Mechanism', 
            joint_radius: float = JOINT_RADIUS, 
            tolerance: float = TOLERANCE, 
            distance_unit: DISTANCE_UNIT_VALUE = DISTANCE_UNIT):

        self.name = name 

        # Mechanism state
        self.points: list[Point2D] = []
        self.initial_coords: dict[Point2D, tuple[float, float]] = {}
        self.segments: list[Segment2D] = []
        self.structures: list[Structure2D] = []
        self.ground: Ground2D | None = None
        self.joints: list[Joint] = []
        self.motors: list[Motor] = []

        self.points_name: set[str] = set()
        self.structures_name: set[str] = set()

        self.mecanism: Mechanism | None = None

        # Paremeters
        self.joints_radius: float = joint_radius
        self.tolerance: float = tolerance
        self.distance_unit: DISTANCE_UNIT_VALUE = distance_unit

    ### Add / Del Mechanism structure ###
    def add_point(self, x:float, y:float, name: str | None = None) -> Point2D:
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            raise TypeError("Coordinates 'x' and 'y' must be int or float.")

        if name is not None and not isinstance(name, str):
            raise TypeError("Point 'name' must be a string or None.")
        if name in self.points_name:
            raise ValueError(f"Point '{name}' already exists.")

        if not name:
            idx = len(self.points) + 1
            while f"P_{idx}" in self.points_name:
                idx += 1
            name = f"P_{idx}"

        pt =  Point2D(x, y, name= name)
        self.points.append(pt)
        self.points_name.add(name)
        self.initial_coords[pt] = (float(pt.x), float(pt.y))

        return pt

    def del_point(self, pt: Point2D) -> None: 
        if not isinstance(pt, Point2D):
            raise TypeError("Expected a Point2D instance.")

        use_in = [s.name for s in self.segments if s.point1 is pt or s.point2 is pt]
        if use_in:
            raise ValueError(
                f"Point '{pt.name}' is still used by segment(s): {', '.join(use_in)}."
            )

        self.points.remove(pt)
        self.points_name.remove(pt.name)
        self.initial_coords.pop(pt)

    def add_segment(self, pt1: Point2D, pt2: Point2D, color: Colors = Colors.BLACK) -> Segment2D:
        if not isinstance(pt1, Point2D) or not isinstance(pt2, Point2D):
            raise TypeError("Both 'pt1' and 'pt2' must be Point2D instances.")

        if color not in Colors:
            raise ValueError(f"Invalid color '{color}': expected a Colors member.")

        seg = Segment2D(pt1, pt2, color=color)
        self.segments.append(seg)

        return seg

    def del_segment(self, seg: Segment2D) -> None:
        if not isinstance(seg, Segment2D):
            raise TypeError("Expected a Segment2D instance.")

        use_in = [st.name for st in self.structures if seg in st.segments]
        if use_in:
            raise ValueError(
                f"Segment '{seg.name}' is still used by structure(s): {', '.join(use_in)}."
            )

        self.segments.remove(seg) 
    
    def add_structure(self, *segs, name: str | None = None, color: Colors = Colors.BLACK) -> Structure2D:
        if not segs:
            raise ValueError("A structure must contain at least one Segment2D.")
        if not all(isinstance(seg, Segment2D) for seg in segs):
            raise TypeError("All structure elements must be Segment2D instances.")

        if name is not None and not isinstance(name, str):
            raise TypeError("Structure 'name' must be a string or None.")
        if name in self.structures_name:
            raise ValueError(f"Structure '{name}' already exists.")

        if color not in Colors:
            raise ValueError(f"Invalid color '{color}': expected a Colors member.")

        if not name:
            idx = len(self.structures) + 1
            while f"Structure_{idx}" in self.structures_name:
                idx += 1
            name = f"Structure_{idx}"

        st = Structure2D(*segs, name= name, color= color)
        self.structures.append(st)
        self.structures_name.add(st.name)

        return st

    def del_structure(self, st: Structure2D) -> None: 
        if not isinstance(st, Structure2D):
            raise TypeError("Expected a Structure2D instance.")

        use_in = [jt for jt in self.joints if jt.structure1 == st or jt.structure2 == st]
        for jt in use_in : 
            self.del_joint(jt)

        if self.ground is not None :  # noqa: SIM102
            if self.ground.structure is st : 
                self.ground = None

        self.structures.remove(st)
        self.structures_name.remove(st.name)
    
    def add_joint(self, jt_type: str, *arg) -> Joint:

        if jt_type in {JointName.REVOLUTE, JointName.FIXED}:
            st1 = arg[0]
            st2 = arg[1]
            pt1 = arg[2]
            if len(arg) > 3 : 
                pt2 = arg[3]
                jt =  JOINT[jt_type](st1, st2, pt1, pt2)
            else : 
                jt = JOINT[jt_type](st1, st2, pt1)

        elif jt_type in {JointName.PRISMATIC, JointName.PIN_SLOT}:
            rail_st = arg[0]
            mv_st = arg[1]
            guide_seg = arg[2]
            sliding_pt = arg[3]

            jt = JOINT[jt_type](rail_st, mv_st, guide_seg, sliding_pt)

        else:
            raise ValueError(f"Unsupported joint type '{jt_type}'.")

        self.joints.append(jt)
        return jt

    def del_joint(self, jt: Joint) -> None:
        if jt in self.joints:
            self.joints.remove(jt)
        else:
            raise ValueError("Joint not found in editor state.")
    
    def add_motor(self, mt_type, *args, **kwargs) -> Motor:
        if mt_type == MotorName.ROTARY :
            sg = args[0]
            mt = MOTOR[mt_type](sg, **kwargs)
        elif mt_type == MotorName.LINEAR : 
            pt1 = args[0]
            pt2 = args[1]
            mt = MOTOR[mt_type](pt1, pt2, **kwargs)
        else:
            raise ValueError(f"Unsupported motor type '{mt_type}'.")

        self.motors.append(mt)
        return mt

    def del_motor(self, mt: Motor) -> None:
        if mt in self.motors:
            self.motors.remove(mt)
        else:
            raise ValueError("Motor not found in editor state.")

    ### Set parameters ###
    def set_ground(
            self, 
            st: Structure2D,
            pt: Point2D | None = None,
            orientation: str | float = 'x',
            invert: bool = False
    ) -> Ground2D:
        if not isinstance(st, Structure2D):
            raise TypeError("Expected a Structure2D instance for ground.")
        if st not in self.structures:
            raise ValueError(f"Structure '{st.name}' is not registered in editor state.")
        self.ground = Ground2D(st, point=pt, orientation=orientation, invert=invert)
        return self.ground

    def set_joints_radius(self, joints_radius: float) -> None:
        if isinstance(joints_radius, (int, float)):
            self.joints_radius = float(joints_radius)
        else:
            raise TypeError("'joints_radius' must be int or float.")

    def set_tolerance(self, tolerance: float) -> None:
        if isinstance(tolerance, (int, float)):
            self.tolerance = float(tolerance)
        else:
            raise TypeError("'tolerance' must be int or float.")

    def set_distance_unit(self, distance_unit: DISTANCE_UNIT_VALUE) -> None:
        if distance_unit in get_args(DISTANCE_UNIT_VALUE):
            self.distance_unit = distance_unit
        else:
            valid = ", ".join(get_args(DISTANCE_UNIT_VALUE))
            raise ValueError(
                f"Invalid distance unit '{distance_unit}': expected one of ({valid})."
            )


    ### Mechanism constructors ###
    def mobility_label(self) -> str:
        """Return the mechanism mobility status (`ISOSTATIC`, `HYPERSTATIC`, `HYPOSTATIC`, `INCOMPLETE`, or `INVALID`)."""
        if self.ground is None or not self.joints:
            return "INCOMPLETE"
        moving_st = [st for st in self.structures if st is not self.ground.structure]
        if not moving_st:
            return "INCOMPLETE"
        try:
            mech = self.build_mechanism()
            return mech.state.value.upper()
        except Exception:
            return "INVALID"

    def build_mechanism(self) -> Mechanism:
        if self.ground is None:
            raise ValueError("Cannot build mechanism: ground is not set.")
        if not self.joints:
            raise ValueError("Cannot build mechanism: at least one joint is required.")

        self.reset_mechanism()
        moving_st = [st for st in self.structures if st is not self.ground.structure]
        if not moving_st:
            raise ValueError("Cannot build mechanism: at least one moving structure is required.")
        
        meca = Mechanism(
            self.ground, 
            moving_st,
            self.joints,
            motors= self.motors,
            name= self.name,
            joint_radius= self.joints_radius,
            tolerance= self.tolerance,
        ) 

        self.mecanism = meca
        return meca

    def reset_mechanism(self) -> None:
        for pt in self.points:
            pt.x, pt.y = self.initial_coords[pt]  

    def clear_mechanism(self) -> None:
        
        self.points: list[Point2D] = []
        self.initial_coords: dict[Point2D, tuple[float, float]] = {}
        self.segments: list[Segment2D] = []
        self.structures: list[Structure2D] = []
        self.ground: Ground2D | None = None
        self.joints: list[Joint] = []
        self.motors: list[Motor] = []

        self.points_name: set[str] = set()
        self.structures_name: set[str] = set()

        self.mecanism: Mechanism | None = None

    def load_mechanism(self, mechanism: Mechanism) -> None:
        """Populate the editor state from an existing `Mechanism` instance."""
        self.clear_mechanism()
        self.name = mechanism.name
        self.joints_radius = mechanism.joint_radius
        self.tolerance = mechanism.tolerance
        self.distance_unit = mechanism.distance_unit

        seen_points: set[Point2D] = set()
        seen_segments: set[Segment2D] = set()

        for st in (mechanism.ground.structure, *mechanism.structures):
            if st not in self.structures:
                self.structures.append(st)
                self.structures_name.add(st.name)
            for seg in st.segments:
                if seg not in seen_segments:
                    seen_segments.add(seg)
                    self.segments.append(seg)
                for pt in (seg.point1, seg.point2):
                    if pt not in seen_points:
                        seen_points.add(pt)
                        self.points.append(pt)
                        self.points_name.add(pt.name)
                        self.initial_coords[pt] = (float(pt.x), float(pt.y))

        self.ground = mechanism.ground
        self.joints = list(mechanism.joints)
        self.motors = list(mechanism.motors)
        self.mecanism = mechanism



