# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/gui/viewport.py                         #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Thursday, 10 December 2026 10:25:04 PM     #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Monday, 14 December 2026 04:22:36 PM      #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #

import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..constants import DISTANCE_UNIT_VALUE
from ..mechanism import Mechanism
from .state import EditorState


class MechanismViewport(ttk.Frame):

    def __init__(self, master: tk.Misc):
        super().__init__(master)

        # Figure matplotlib
        self.figure = Figure(figsize=(7, 6), dpi=100)
        self.ax = self.figure.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(
            self.canvas, 
            self, 
            pack_toolbar=False)

        self.toolbar.update()
        self.toolbar.pack(side=tk.TOP, fill=tk.BOTH, expand= True)

    def _configure_axes(self, title: str, distance_unit: DISTANCE_UNIT_VALUE) -> None:
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.grid(True, linestyle="--", alpha=0.4)
        self.ax.set_xlabel(f"X [{distance_unit}]")
        self.ax.set_ylabel(f"Y [{distance_unit}]")
        self.ax.set_title(title)


    def draw_editor(self, state: EditorState) -> None: 
        self.ax.clear() 
        for sg in state.segments: sg.draw(self.ax, color=sg.color)
        for st in state.structures: st.draw(self.ax, color=st.color)
        if state.ground is not None : state.ground.draw(self.ax)
        for jt in state.joints: jt.draw(self.ax, state.joints_radius)
        for pt in state.points: 
            self.ax.plot(pt.x, pt.y, "o", markersize = 5, zorder = 6)
            self.ax.annotate(pt.name, (pt.x, pt.y), textcoords="offset points", xytext=(6, 6))

        self._configure_axes(state.name, state.distance_unit)
        self.canvas.draw_idle()


    def draw_frame(self, mechanism: Mechanism, frame_idx: int) -> None:
        
        self.ax.clear()
        mechanism.draw(self.ax, frame=frame_idx, show_labels=True, show_trajectories=True)
        self._configure_axes(mechanism.name, mechanism.distance_unit)
        self.canvas.draw_idle()


