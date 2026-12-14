# -*- coding: utf-8 -*-
# ======================================================== #
# File: cinematics/errors.py                               #
# Project: Cinematic_Animation                             #
# Encoding: utf-8                                          #
# File Created: Wednesday, 09 December 2026 10:22:58 PM    #
# Author: Quentin CONANEC (quentin.conanec@gmail.com)      #
# -------------------------------------------------------- #
# Last Modified: Wednesday, 09 December 2026 10:22:58 PM   #
# Modified By: Quentin CONANEC (quentin.conanec@gmail.com) #
# -------------------------------------------------------- #
# Copyright: None                                          #
# ======================================================== #


"""Custom exception types for kinematic assembly and constraint errors."""


class JunctionError(Exception):
    """Raised when a joint or ground anchor violates topological or geometric requirements."""
