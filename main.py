# -*- coding: utf-8 -*-
# ======================================================== #
# File: main.py                                            #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Wednesday, 09 December 2026 10:36:11 PM    #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 10:11:57 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

"""Example scripts demonstrating mechanism construction, animation, and CSV export."""

from math import pi, radians
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cinematics.constants import Colors
from cinematics.geometry import Ground2D, Point2D, Segment2D, Structure2D
from cinematics.joints import (
    PinSlotJoint2D,
    RevoluteJoint2D,
)
from cinematics.mechanism import Mechanism
from cinematics.motors import MotionLaw, RotaryMotor2D

FILE = Path(__file__).absolute()
DIR = FILE.parent
PATH_DATA = DIR / "data"
PATH_MECHANISM = PATH_DATA / "mechanism"
PATH_CSV_EXPORT = PATH_DATA / "export"

PATH_STEPHEN_III = DIR / "cinematics" / "data" / "stephenIII.json"
PATH_CRANK_SLIDER = DIR / "cinematics" / "data" / "crank_slider.json"



def example_crank_slider(save: bool = False) -> None:
    # 1. Define points (geometrically consistent initial configuration)
    O = Point2D(0.0, 0.0, name="O")  # Fixed crank pivot
    A = Point2D(0.0, 2.0, name="A")  # Crank pin / connecting rod head
    B = Point2D(4.0, 0.0, name="B")  # Slider center

    # Point defining the horizontal rail (ground)
    R = Point2D(8.0, 0.0, name="R2")

    # 2. Create rigid bodies (Structures)
    ground_rail = Structure2D(
        Segment2D(O, R, color=Colors.BLACK), name="Ground", color=Colors.BLACK
    )
    crank = Structure2D(
        Segment2D(O, A, color=Colors.ROYALBLUE), name="Crank", color=Colors.ROYALBLUE
    )
    connecting_rod = Structure2D(
        Segment2D(A, B, color=Colors.CRIMSON), name="ConnectingRod", color=Colors.CRIMSON
    )

    # 3. Define ground anchor
    ground = Ground2D(ground_rail, R, orientation="x")

    # 4. Define joints
    joints = [
        RevoluteJoint2D(ground, crank, point1=O),
        RevoluteJoint2D(crank, connecting_rod, point1=A),
        PinSlotJoint2D(
            ground_rail, connecting_rod, ground_rail.segments[0], sliding_point=B
        ),
    ]

    # 5. Define motors
    motors = [RotaryMotor2D(crank.segments[0], angular_velocity=pi / 2)]

    # 6. Build and animate mechanism
    mechanism = Mechanism(
        ground=ground,
        structures=[crank, connecting_rod],
        joints=joints,
        motors=motors,
        name="crank_slider",
        joint_radius=0.2,
    )

    if save:
        path = PATH_MECHANISM / f"{mechanism.name}.json"
        mechanism.to_json(path)

    _, ax = plt.subplots(figsize=(7, 7))

    anim = mechanism.animate(ax)

    plt.show()


def example_stephenson_iii(
    save: bool = False, stop_on_block: bool = True, interval: bool = False
) -> None:
    # 1. Define points (geometrically consistent initial configuration)
    O2 = Point2D(0, 0, name="O2")  # Fixed crank pivot
    O4 = Point2D(90, 0, name="O4")  # Fixed rocker pivot
    O6 = Point2D(120, 0, name="O6")  # Fixed slider rail origin
    G6 = Point2D(320, 150, name="G6")  # Fixed slider rail guide point
    A = Point2D(0, 30, name="A")  # Crank tip
    B = Point2D(120, 40, name="B")  # Lower vertex of intermediate link
    C = Point2D(50, 120, name="C")  # Upper vertex of intermediate link
    D = Point2D(160, 30, name="D")  # Slider center

    # 2. Create rigid bodies (Structures)
    S1 = Structure2D(Segment2D(O2, A), name="S1", color=Colors.BLUE)
    S2 = Structure2D(Segment2D(A, B), name="S2", color=Colors.GREEN)
    S3 = Structure2D(
        Segment2D(O4, B), Segment2D(B, C), Segment2D(O4, C), name="S3", color=Colors.RED
    )
    S4 = Structure2D(Segment2D(C, D), name="S4", color=Colors.PURPLE)

    # 3. Define ground
    rail = Segment2D(O6, G6)
    ground = Ground2D(
        Structure2D(
            Segment2D(O2, O4), Segment2D(O4, O6), rail, name="ground", color=Colors.BLACK
        ),
        O4,
        orientation="y",
    )

    # 4. Define joints
    joints = [
        RevoluteJoint2D(ground, S1, point1=O2),
        RevoluteJoint2D(ground, S3, point1=O4),
        RevoluteJoint2D(S1, S2, point1=A),
        RevoluteJoint2D(S2, S3, point1=B),
        RevoluteJoint2D(S3, S4, point1=C),
        PinSlotJoint2D(ground, S4, rail, D),
    ]

    # 5. Define motors
    motors = [
        RotaryMotor2D(
            S1.segments[0],
            angular_velocity=-pi / 4,
            angle_max=radians(99) if interval else None,
            angle_min=radians(43) if interval else None,
        )
    ]

    # 6. Build and animate mechanism
    mechanism = Mechanism(
        ground=ground,
        structures=[S1, S2, S3, S4],
        joints=joints,
        motors=motors,
        name="stephenIII",
        joint_radius=5,
    )

    if save:
        path = PATH_MECHANISM / f"{mechanism.name}.json"
        mechanism.to_json(path)

    _, ax = plt.subplots(figsize=(7, 7))

    anim = mechanism.animate(ax, stop_on_block=stop_on_block)

    plt.show()


def animate_from_json(path: str | Path, stop_on_block: bool = True) -> None:

    path = Path(path)
    mechanism = Mechanism.from_json(path)

    _, ax = plt.subplots(figsize=(7, 7))

    anim = mechanism.animate(ax, stop_on_block=stop_on_block)

    plt.show()


def example_show_kinematics_trajectory() -> None:

    mechanism = Mechanism.from_json(PATH_STEPHEN_III)

    _, ax = plt.subplots(figsize=(7, 7))
    # Display trajectories of C and D live during animation while recording data
    anim = mechanism.animate(
        ax,
        dt=0.05,
        frames=200,
        stop_on_block=False,
        show_trajectories=[mechanism.point_from_name["C"], mechanism.point_from_name["D"]],
        show_kinematics=[mechanism.point_from_name["C"], mechanism.point_from_name["D"]],
        kinematics_value="pa",
        kinematics_component="norm",
    )
    plt.show()

    # After closing the animation, display full summary plots for C and D
    mechanism.show_trajectory(mechanism.point_from_name["C"], mechanism.point_from_name["D"])
    mechanism.show_kinematics(mechanism.point_from_name["C"], component="x")
    plt.show()


def example_export_csv() -> None:

    mechanism = Mechanism.from_json(PATH_STEPHEN_III)

    path1 = PATH_CSV_EXPORT / "stephenson_cinematique_test.csv"
    path2 = PATH_CSV_EXPORT / "coulisseau_D_test.csv"

    mechanism.simulate()
    # 1. Export all moving points to CSV
    mechanism.simulate_to_csv(path1)

    # 2. Or export only a subset of points (e.g. C and D) with comma delimiter
    mechanism.simulate_to_csv(
        path2,
        points=[mechanism.point_from_name["C"], mechanism.point_from_name["D"]],
        joints=False,
        motors=False,
        value_kinematics="all",
        value_component="all",
        delimiter=",",
    )


def example_with_simulate() -> None:

    mechanism = Mechanism.from_json(PATH_STEPHEN_III)

    mechanism.simulate(dt=0.05, frames=200, stop_on_block=False)

    _, ax = plt.subplots(figsize=(7, 7))
    anim = mechanism.animate(ax, show_trajectories=True)
    plt.show()


def example_with_label_vector() -> None:

    mechanism = Mechanism.from_json(PATH_STEPHEN_III)
    C = mechanism.point_from_name["C"]
    D = mechanism.point_from_name["D"]

    _, ax = plt.subplots(figsize=(8, 8))

    anim = mechanism.animate(
        ax,
        stop_on_block=False,
        show_trajectories=[C, D],
        show_labels=True,
        show_vectors=[C, D],
        vectors_component="all",
        vectors_value="a",
    )
    plt.show()


def example_show_one_frame() -> None:

    mechanism = Mechanism.from_json(PATH_STEPHEN_III)
    C = mechanism.point_from_name["C"]
    D = mechanism.point_from_name["D"]

    # 1. Initial display before simulation
    mechanism.draw(show_labels=True)
    plt.show()

    # 2. Simulate then draw a specific frame (e.g. frame 60 or -1 for last)
    mechanism.simulate(dt=0.05, frames=200, stop_on_block=False)
    ax = mechanism.draw(
        frame=60,
        show_labels=[C, D, mechanism.structures_by_name["S3"]],
        show_trajectories=[C, D],
        show_vectors=[C, D],
        vectors_value="all",
        vectors_component=["x", "y", "norm"],
    )
    plt.show()


def example_motors() -> None:

    mechanism = Mechanism.from_json(PATH_CRANK_SLIDER)
    crank = mechanism.structures_by_name["Manivelle"].segments[0]

    # 1. Built-in sinusoidal law (+/-45 deg oscillation around 0 at 0.5 Hz)
    m1 = RotaryMotor2D(
        crank,
        angular_velocity=0.0,
        law=MotionLaw.sinusoidal(q0=0.0, amplitude=np.pi / 4, frequency=0.5),
    )
    mechanism.motors = [m1]
    _, ax = plt.subplots(figsize=(7, 7))
    anim = mechanism.animate(ax)
    plt.show()

    # 2. 5th-order polynomial law (smooth motion from 0 to 2*pi in 3 seconds)
    m2 = RotaryMotor2D(
        crank,
        law=MotionLaw.polynomial_5(q0=0, q1=2 * pi, duration=3),
    )
    mechanism.motors = [m2]

    _, ax = plt.subplots(figsize=(7, 7))
    anim = mechanism.animate(ax, force_simulate=True)
    plt.show()

    # 3. Arbitrary user function (derivatives computed via finite differences)
    m3 = RotaryMotor2D(
        crank,
        law=lambda t: 0.5 * t**2 + 0.2 * np.sin(3 * t),
    )
    mechanism.motors = [m3]

    _, ax = plt.subplots(figsize=(7, 7))
    anim = mechanism.animate(ax, force_simulate=True)
    plt.show()


if __name__ == "__main__":

    # example_crank_slider(save=False)
    # example_stephenson_iii(save=False, stop_on_block=True, interval=True)
    # animate_from_json(PATH_STEPHEN_III, stop_on_block=True)
    # animate_from_json(PATH_CRANK_SLIDER, stop_on_block=True)
    # example_show_kinematics_trajectory()
    # example_export_csv()
    # example_with_simulate()
    # example_with_label_vector()
    # example_show_one_frame()
    example_motors()
    
