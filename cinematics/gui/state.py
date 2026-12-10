# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/gui/state.py                            #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Thursday, 10 December 2026 11:36:59 AM     #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Thursday, 10 December 2026 02:21:25 PM    #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

from __future__ import annotations

from ..constants import JOINT_RADIUS, Colors
from ..geometry import Ground2D, Point2D, Segment2D, Structure2D
from ..joints import Joint
from ..mechanism import Mechanism
from ..motors import Motor


class EditorState: 

    def __init__(self, name: str = 'Mechanism', joint_radius: float = JOINT_RADIUS):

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
        self.segments_name: set[str] = set()
        self.structures_name: set[str] = set()
        self.joints_name: set[str] = set()
        self.motors_name: set[str] = set()

        # Paremeters
        self.joints_radius: float = joint_radius

    ### Add / Del Mechanism structure ###
    def add_point(self, x:float, y:float, name: str | None) -> Point2D:
        if not isinstance(x, float) or not isinstance(y, float): 
            raise TypeError("")
        
        if name is not None and not isinstance(name, str):
            raise TypeError("")

        name = name or f"P_{len(self.points) + 1}"
        if name in self.points_name:
            raise ValueError("")

        pt =  Point2D(x, y, name= name)
        self.points.append(pt)
        self.points_name.add(name)
        self.initial_coords[pt] = (pt.x, pt.y)

        return pt

    def del_point(self, pt: Point2D) -> None: 
        if pt in self.points : 
            self.points.remove(pt)
            self.points_name.remove(pt.name)
            self.initial_coords.pop(pt)
        else :
            raise ValueError("")

    def add_segment(): ...

    def del_segment(): ...
    
    def add_structure(): ...

    def del_structure(): ...
    
    def add_joint(): ...

    def del_joint(): ...
    
    def add_motor(): ...

    def del_motor(): ...

    ### Set parameters ###
    def set_ground(): ...

    def set_joints_radius(): ... 

    ### Mechanism constructors ###
    def build_mechanism(): ...

    def reset_mechanism(): ... 

    def clear_mechanism(): ...

    def load_mechanism(): ... 



