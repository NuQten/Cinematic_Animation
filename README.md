<!-- ======================================================== --
  -- File: README.md                                          --
  -- Project: Cinematic_Animation                             --
  -- Encoding: utf-8                                          --
  -- File Created: Monday, 14 December 2026 10:01:01 PM       --
  -- Author: Quentin CONANEC (quentin.conanec@gmail.com)      --
  -- -------------------------------------------------------- --
  -- Last Modified: Monday, 14 December 2026 10:11:56 PM      --
  -- Modified By: Quentin CONANEC (quentin.conanec@gmail.com) --
  -- -------------------------------------------------------- --
  -- Copyright: None                                          --
  -- ======================================================== -->

# Cinematics — 2D Planar Kinematics Simulator & GUI

A Python library and interactive Tkinter desktop application for building, solving, animating, and analyzing 2D planar multibody mechanisms.

## Features

- **Geometric primitives**: `Point2D`, `Line2D`, `Segment2D`, `Structure2D`, `Ground2D`.
- **Kinematic joints**: `RevoluteJoint2D`, `PrismaticJoint2D`, `PinSlotJoint2D`, `FixedJoint2D`.
- **Actuators & motion laws**: `RotaryMotor2D`, `LinearMotor2D`, and `MotionLaw` (`constant_speed`, `sinusoidal`, `polynomial_5`, or custom callables).
- **Numerical solver**: Nonlinear position solver (Levenberg-Marquardt via `scipy.optimize.least_squares`) plus exact first- and second-order kinematics (velocities and accelerations).
- **JSON & CSV I/O**: Save/load full mechanisms (`Mechanism.to_json` / `Mechanism.from_json`) and export kinematic time series to CSV (`Mechanism.simulate_to_csv`).
- **Interactive GUI (`cinematics.gui`)**: Build mechanisms tab-by-tab, inspect mobility (`ISOSTATIC` / `HYPOSTATIC` / `HYPERSTATIC`), animate with Play/Pause/Scrub, overlay velocity/acceleration vectors, and view kinematic graphs.

## Requirements

- Python **3.11+** (with Tkinter included in standard Python installers)

## Installation

### From a cloned GitHub repository

```bash
git clone <your-repo-url>
cd Cinematic_Animation
pip install .
```

### Directly from GitHub (without cloning)

```bash
pip install git+<your-repo-url>.git
```

## Quick Start

### Launch the Desktop GUI

After installation:

```bash
cinematics-gui
```

Or via Python module execution:

```bash
python -m cinematics.gui
```

### Use from Python

```python
from math import pi
import matplotlib.pyplot as plt
from cinematics import (
    Ground2D,
    Mechanism,
    PinSlotJoint2D,
    Point2D,
    RevoluteJoint2D,
    RotaryMotor2D,
    Segment2D,
    Structure2D,
)

O = Point2D(0.0, 0.0, name="O")
A = Point2D(0.0, 2.0, name="A")
B = Point2D(4.0, 0.0, name="B")
R = Point2D(8.0, 0.0, name="R")

ground_rail = Structure2D(Segment2D(O, R), name="Ground")
crank = Structure2D(Segment2D(O, A), name="Crank")
rod = Structure2D(Segment2D(A, B), name="Rod")
ground = Ground2D(ground_rail, R, orientation="x")

mech = Mechanism(
    ground=ground,
    structures=[crank, rod],
    joints=[
        RevoluteJoint2D(ground, crank, point1=O),
        RevoluteJoint2D(crank, rod, point1=A),
        PinSlotJoint2D(ground_rail, rod, ground_rail.segments[0], sliding_point=B),
    ],
    motors=[RotaryMotor2D(crank.segments[0], angular_velocity=pi / 4)],
    name="crank_slider",
)

_, ax = plt.subplots(figsize=(7, 7))
anim = mech.animate(ax, show_trajectories=True, show_labels=True)
plt.show()
```

### Load a JSON Mechanism

```python
from cinematics import Mechanism

mech = Mechanism.from_json("cinematics/data/crank_slider.json")
mech.simulate(dt=0.05, frames=200)
mech.show_kinematics(mech.point_from_name["B"])
```

## Examples

- **Python scripts**: See [`main.py`](main.py) for complete, runnable examples covering:
  - Building mechanisms from scratch (`example_crank_slider`, `example_stephenson_iii`)
  - Loading and animating JSON models (`animate_from_json`)
  - Plotting trajectories, labels, velocity/acceleration vectors, and kinematic curves (`example_show_kinematics_trajectory`, `example_with_label_vector`, `example_show_one_frame`)
  - Custom actuator profiles with `MotionLaw` (`example_motors`)
  - Exporting simulation results to CSV (`example_export_csv`)
- **Bundled JSON mechanisms** (`cinematics/data/` — also directly accessible in the GUI via **File → Load Example**):
  - `cinematics/data/crank_slider.json` — Crank-slider mechanism
  - `cinematics/data/stephenIII.json` — Stephenson III six-bar linkage
