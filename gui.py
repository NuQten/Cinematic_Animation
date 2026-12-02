"""Standalone entry point launching the `MechanismGUI` desktop application."""

import tkinter as tk
from cinematics.gui import MechanismGUI

root = tk.Tk()
app = MechanismGUI(root)
root.mainloop()