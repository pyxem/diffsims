# -*- coding: utf-8 -*-
# Copyright 2017-2025 The diffsims developers
#
# This file is part of diffsims.
#
# diffsims is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# diffsims is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with diffsims.  If not, see <http://www.gnu.org/licenses/>.

"""Internal compatibility helpers for ``diffpy.structure`` API changes.

``diffpy.structure`` 3.4.0 deprecated several camelCase methods and functions
in favor of snake_case equivalents (scheduled for removal in 4.0.0), while
older Python environments install ``diffpy.structure < 3.4.0``. These helpers
use the new API when available and fall back to the legacy names otherwise.
"""

try:
    from diffpy.structure.spacegroups import get_space_group
except ImportError:  # pragma: no cover - diffpy.structure < 3.4.0
    from diffpy.structure.spacegroups import GetSpaceGroup as get_space_group

try:
    from diffpy.structure.symmetryutilities import expand_position
except ImportError:  # pragma: no cover - diffpy.structure < 3.4.0
    from diffpy.structure.symmetryutilities import expandPosition as expand_position


def set_lattice_parameters(lattice, **kwargs):
    """Set parameters on a ``diffpy.structure.Lattice`` instance.

    Uses :meth:`diffpy.structure.Lattice.set_latt_parms` when available
    (``diffpy.structure >= 3.4.0``) and falls back to ``setLatPar`` otherwise.
    """
    setter = getattr(lattice, "set_latt_parms", None)
    if setter is not None:
        return setter(**kwargs)
    return lattice.setLatPar(**kwargs)


def get_cell_parameters(lattice):
    """Return ``(a, b, c, alpha, beta, gamma)`` from a ``Lattice`` instance.

    Uses :meth:`diffpy.structure.Lattice.cell_parms` when available
    (``diffpy.structure >= 3.4.0``) and falls back to ``abcABG`` otherwise.
    """
    getter = getattr(lattice, "cell_parms", None)
    if getter is not None:
        return getter()
    return lattice.abcABG()


__all__ = [
    "expand_position",
    "get_cell_parameters",
    "get_space_group",
    "set_lattice_parameters",
]
