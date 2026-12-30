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

from pathlib import Path
import warnings

import diffsims
from diffpy.structure import Lattice
import numpy as np
from orix.quaternion import Rotation

from diffsims.crystallography._diffracting_vector import DiffractingVector
from diffsims.utils._diffpy_compat import (
    expand_position,
    get_cell_parameters,
    get_space_group,
    set_lattice_parameters,
)

_DIFFSIMS_ROOT = Path(diffsims.__file__).resolve().parent


def _assert_no_diffsims_diffpy_deprecations(recorded_warnings):
    diffpy_deprecations = [
        w
        for w in recorded_warnings
        if issubclass(w.category, DeprecationWarning)
        and "diffpy.structure" in str(w.message)
        and Path(w.filename).resolve().is_relative_to(_DIFFSIMS_ROOT)
    ]
    assert diffpy_deprecations == []


class TestDiffpyCompat:
    def test_set_and_get_lattice_parameters_modern(self):
        lattice = Lattice(2.8665, 2.8665, 2.8665, 90, 90, 90)
        rot_matrix = Rotation.from_euler([90, 45, 0], degrees=True).to_matrix()[0]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            set_lattice_parameters(lattice, a=3.5, c=4.2, baserot=rot_matrix)
            params = get_cell_parameters(lattice)

        _assert_no_diffsims_diffpy_deprecations(caught)
        assert np.allclose(params, (3.5, 2.8665, 4.2, 90, 90, 90))
        assert np.allclose(lattice.baserot, rot_matrix)

    def test_set_and_get_lattice_parameters_legacy_fallback(self):
        class LegacyLattice:
            def __init__(self):
                self.received_kwargs = None

            def setLatPar(self, **kwargs):
                self.received_kwargs = kwargs
                return "legacy-set"

            def abcABG(self):
                return (1.0, 2.0, 3.0, 90.0, 90.0, 120.0)

        legacy = LegacyLattice()
        result = set_lattice_parameters(legacy, a=2.5, baserot=np.eye(3))
        assert result == "legacy-set"
        assert legacy.received_kwargs["a"] == 2.5
        assert np.allclose(legacy.received_kwargs["baserot"], np.eye(3))
        assert get_cell_parameters(legacy) == (1.0, 2.0, 3.0, 90.0, 90.0, 120.0)

    def test_expand_position_and_get_space_group_no_deprecation(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            sg = get_space_group(229)
            positions, _, multiplicity = expand_position(spacegroup=sg, xyz=[0, 0, 0])

        _assert_no_diffsims_diffpy_deprecations(caught)
        assert sg.number == 229
        assert multiplicity == 2
        assert np.allclose(sorted(positions, key=tuple), [[0, 0, 0], [0.5, 0.5, 0.5]])

    def test_rotate_with_basis_no_diffpy_deprecation(self, ferrite_phase):
        dv = DiffractingVector(ferrite_phase, hkl=[[1, 1, 0], [2, 0, 0]])
        rot = Rotation.from_euler([90, 90, 0], degrees=True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            rotated = dv.rotate_with_basis(rot)

        _assert_no_diffsims_diffpy_deprecations(caught)
        assert np.allclose(rotated.hkl, dv.hkl)
        assert np.allclose(
            rotated.phase.structure.lattice.baserot,
            rot.to_matrix().squeeze(),
        )
