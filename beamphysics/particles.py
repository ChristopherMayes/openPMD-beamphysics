from __future__ import annotations

import os
import pathlib
import warnings
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import numpy as np
from h5py import File, Group

from . import statistics
from .interfaces import bmad
from .interfaces.astra import write_astra
from .interfaces.elegant import write_elegant
from .interfaces.genesis import (
    genesis2_beam_data,
    genesis4_par_to_data,
    write_genesis2_beam_file,
    write_genesis4_beam,
    write_genesis4_distribution,
)
from .interfaces.gpt import write_gpt
from .interfaces.litrack import write_litrack
from .interfaces.lucretia import write_lucretia
from .interfaces.opal import write_opal
from .interfaces.simion import write_simion
from .plot import density_plot, marginal_plot, slice_plot, wakefield_plot
from .readers import (
    OPTIONAL_PARTICLE_KEYS,
    _only_iteration_only_species_group,
    component_from_alias,
    load_bunch_data,
    load_species_data,
)
from .species import charge_of, mass_of
from .statistics import (
    KeyExpression,
    StatisticKey,
    StatisticOperator,
    TwissParameter,
    matched_particles,
    norm_emit_calc,
    normalize_key,
    normalized_particle_coordinate,
    particle_amplitude,
    particle_twiss_dispersion,
    resample_particles,
    slice_statistics,
)
from .tools import find_stacklevel
from .units import c_light, parse_bunching_str, pg_units, pmd_unit
from .utils import get_rotation_matrix
from .wakefields import TaylorWakefield, WakefieldBase
from .writers import pmd_init, write_pmd_bunch

__all__ = [
    "load_bunch_data",  # Re-exported for backwards compatibility
]

# -----------------------------------------
# Classes


# Legacy keys that are statistics of an array
_LEGACY_KEYS = {"higher_order_energy_spread": "sigma_higher_order_energy"}

# Per-particle arrays stored as integers; everything else is float.
INT_ARRAY_KEYS = frozenset(
    {"id", "status", "ix_branch", "ix_ele", "location", "charge_state"}
)


class ParticleGroup:
    """
    Particle Group class

    Initialized on an openPMD beamphysics particle group:

    - **h5**: open h5 handle, or `str` / `pathlib.Path` that is a filename
    - **data**: raw data

    The required bunch data is stored in `.data`:

    | Key              | Type       | Unit | Description                                                |
    | ---------------- | ---------- | ---- | ---------------------------------------------------------- |
    | `x`, `y`, `z`    | `np.array` | m    | Positions                                                  |
    | `px`, `py`, `pz` | `np.array` | eV/c | Momenta                                                    |
    | `t`              | `np.array` | s    | Time                                                       |
    | `status`         | `np.array` | 1    | 1 for alive; see `beamphysics.status.ParticleStatus`       |
    | `weight`         | `np.array` | C    | Macro-charge weight, used for all statistical calculations |
    | `species`        | `str`      |      | Species name, e.g. `'electron'`                            |

    Optional per-particle data, carried when present. The names follow the
    Bmad `coord_struct` fields. Accessing an absent key raises
    `AttributeError`; check with `'s' in P`.

    | Key                          | openPMD record               | Type  | Unit | Description                                 |
    | ---------------------------- | ---------------------------- | ----- | ---- | ------------------------------------------- |
    | `id`                         | `id`                         | int   | 1    | Unique particle identifier                  |
    | `s`                          | `sPosition`                  | float | m    | Longitudinal lattice position               |
    | `ix_branch`                  | `branchIndex`                | int   | 1    | Lattice branch index                        |
    | `ix_ele`                     | `elementIndex`               | int   | 1    | Lattice element index                       |
    | `location`                   | `locationInElement`          | int   | 1    | -1 upstream end, 0 inside, 1 downstream end |
    | `p0c`                        | `totalMomentumOffset`        | float | eV   | Reference momentum times $c$                |
    | `spin_x`, `spin_y`, `spin_z` | `spin/x`, `spin/y`, `spin/z` | float | hbar | Spin components                             |
    | `charge_state`               | `chargeState`                | int   | 1    | Integer charge of an atom or molecule       |

    Derived per-particle data are computed as attributes:

    | Attribute                                     | Unit    | Description                                              |
    | --------------------------------------------- | ------- | -------------------------------------------------------- |
    | `gamma`, `beta`, `beta_x`, `beta_y`, `beta_z` | 1       | Relativistic factors                                     |
    | `r`, `theta`                                  | m, rad  | Cylindrical coordinates                                  |
    | `pr`, `ptheta`                                | eV/c    | Momenta in the radial and angular directions             |
    | `Lz`                                          | m*eV/c  | Angular momentum about the z axis                        |
    | `energy`                                      | eV      | Total energy                                             |
    | `kinetic_energy`                              | eV      | Total energy minus $mc^2$                                |
    | `higher_order_energy`                         | eV      | Total energy with a quadratic fit in z or t subtracted   |
    | `p`                                           | eV/c    | Total momentum                                           |
    | `mass`                                        | eV      | Rest mass                                                |
    | `xp`, `yp`                                    | rad     | Slopes $x' = dx/dz = p_x/p_z$ and $y' = dy/dz = p_y/p_z$ |
    | `x_bar`, `px_bar`, `y_bar`, `py_bar`          | sqrt(m) | Normalized transverse coordinates                        |
    | `Jx`, `Jy`                                    | m       | Amplitudes, `Jx = (x_bar^2 + px_bar^2)/2`                |
    | `p0`                                          | eV/c    | Reference momentum, equal in value to `p0c`              |
    | `dp`                                          | eV/c    | Momentum deviation $p - p_0$                             |
    | `px_over_p0`, `py_over_p0`                    | 1       | $p_x/p_0$ and $p_y/p_0$, also keys `px/p0` and `py/p0`   |
    | `dp_over_p0`                                  | 1       | $(p - p_0)/p_0$, also key `dp/p0`                        |

    `p0`, `dp` and the ratios to `p0` require the optional `p0c` record.

    The normalization of `x_bar` and friends is computed from the covariance
    matrix, with momenta normalized by the mass so that `<Jx> = norm_emit_x`
    and similarly for `y`. See functions in `.statistics` for more advanced usage.

    Statistics of any of these are calculated with:

    - `.min(X)`
    - `.max(X)`
    - `.ptp(X)`
    - `.avg(X)`
    - `.std(X)`
    - `.cov(X, Y, ...)`
    - `.histogramdd(X, Y, ..., bins=10, range=None)`

    with a string `X` as the name of any of the properties above.

    Useful beam physics quantities are given as attributes:

    | Attribute                    | Unit | Description                                   |
    | ---------------------------- | ---- | --------------------------------------------- |
    | `charge`                     | C    | Sum of `weight`; setting it rescales `weight` |
    | `norm_emit_x`, `norm_emit_y` | m    | Normalized emittances                         |
    | `norm_emit_4d`               | m^2  | Normalized 4D emittance                       |
    | `higher_order_energy_spread` | eV   | Standard deviation of `higher_order_energy`   |
    | `average_current`            | A    | Charge divided by the bunch duration          |

    Twiss parameters, including dispersion, for the $x$ or $y$ plane:

    - `.twiss(plane='x', fraction=1, p0c=None)`

    For convenience, `plane='xy'` will calculate twiss for both planes.

    Twiss matched particles, using a simple linear transformation:

    - `.twiss_match(beta=None, alpha=None, plane='x', p0c=None, inplace=False)`

    The weight is required and must sum to > 0.

    All attributes can be accessed with brackets, `P[key]`, and these
    additional keys compute statistics:

    | Key                | Equivalent                     |
    | ------------------ | ------------------------------ |
    | `min_prop`         | `.min('prop')`                 |
    | `max_prop`         | `.max('prop')`                 |
    | `ptp_prop`         | `.ptp('prop')`                 |
    | `mean_prop`        | `.avg('prop')`                 |
    | `sigma_prop`       | `.std('prop')`                 |
    | `cov_prop1__prop2` | `.cov('prop1', 'prop2')[0, 1]` |

    Keys can also be products and quotients of keys, numbers and the speed
    of light `c`, such as `z/c`, `-1*z/c`, `x*px/p0` and `x/sigma_x`. Factors
    after `*` go in the numerator and factors after `/` in the denominator,
    so `px/p0*x` and `px*x/p0` are both $(p_x x)/p_0$, and `x/y/z` is
    $x/(y z)$. A statistic prefix applies to the whole rest of the key, so
    `sigma_x/mean_x` is the standard deviation of `x/mean_x`. Parentheses,
    addition, subtraction and powers are not supported.

    Units for all attributes can be accessed by:

    - `.units(key)`

    Particles are often stored at the same time (i.e. from a t-based code),
    or with the same z position (i.e. from an s-based code).
    Routines:

    - `drift_to_z(z0)`
    - `drift_to_t(t0)`

    help to convert these. If no argument is given, particles will be drifted to the mean.
    Related properties are:

    - `.in_t_coordinates` returns `True` if all particles have the same $t$ coordinate
    - `.in_z_coordinates` returns `True` if all particles have the same $z$ coordinate

    Convenient plotting is provided with:

    - `.plot(...)`
    - `.slice_plot(...)`

    Use `help(ParticleGroup.plot)`, etc. for usage.

    Parameters
    ----------
    h5 : str, pathlib.Path, h5py.File, or h5py.Group, optional
        Source of particle data. Can be a filename (str or Path) to an
        HDF5 file, or an open ``h5py.File`` or ``h5py.Group`` handle. A
        plain dict passed here is taken as `data`. Mutually exclusive with
        `data`.
    data : dict, optional
        Raw particle data as a dict with keys `'x'`, `'px'`, `'y'`, `'py'`,
        `'z'`, `'pz'`, `'t'`, `'status'`, `'weight'`, and `'species'`. The
        optional keys listed above are kept when present. Mutually exclusive
        with `h5`.

    Raises
    ------
    NotImplementedError
        If both `h5` and `data` are provided.
    """

    def __init__(self, h5=None, data=None):
        if isinstance(h5, dict) and data is None:
            # A data dict passed positionally
            h5, data = None, h5

        if h5 is not None and data is not None:
            # TODO:
            # Allow merging or changing some array with extra data
            raise NotImplementedError("Cannot init on both h5 and data")

        if h5 is not None:
            with _only_iteration_only_species_group(h5, warn=True) as group:
                data = load_species_data(group)
        else:
            # Fill out data. Exclude species.
            data = full_data(data)
            species = list(set(data["species"]))

            # Allow for empty data (len=0). Otherwise, check species.
            if len(species) >= 1:
                assert len(species) == 1, f"mixed species are not allowed: {species}"
                data["species"] = species[0]

        self._settable_array_keys = [
            "x",
            "px",
            "y",
            "py",
            "z",
            "pz",
            "t",
            "status",
            "weight",
        ]
        # Optional data
        for k in OPTIONAL_PARTICLE_KEYS:
            if k in data:
                self._settable_array_keys.append(k)

        self._settable_scalar_keys = ["species"]
        self._settable_keys = self._settable_array_keys + self._settable_scalar_keys
        # Internal data. Only allow settable keys

        def fix_dtype(key: str, arr: np.ndarray) -> np.ndarray:
            if key in self._settable_scalar_keys:
                return arr  # passthrough
            if key in INT_ARRAY_KEYS:
                return _round_to_int_array(arr)
            return np.asarray(arr, dtype=float)

        self._data = {key: fix_dtype(key, data[key]) for key in self._settable_keys}

    # -------------------------------------------------
    # Access to intrinsic coordinates
    @property
    def x(self):
        """
        x coordinate in [m]
        """
        return self._data["x"]

    @x.setter
    def x(self, val):
        self._data["x"] = full_array(len(self), val)

    @property
    def y(self):
        """
        y coordinate in [m]
        """
        return self._data["y"]

    @y.setter
    def y(self, val):
        self._data["y"] = full_array(len(self), val)

    @property
    def z(self):
        """
        z coordinate in [m]
        """
        return self._data["z"]

    @z.setter
    def z(self, val):
        self._data["z"] = full_array(len(self), val)

    @property
    def px(self):
        """
        px coordinate in [eV/c]
        """
        return self._data["px"]

    @px.setter
    def px(self, val):
        self._data["px"] = full_array(len(self), val)

    @property
    def py(self):
        """
        py coordinate in [eV/c]
        """
        return self._data["py"]

    @py.setter
    def py(self, val):
        self._data["py"] = full_array(len(self), val)

    @property
    def pz(self):
        """
        pz coordinate in [eV/c]
        """
        return self._data["pz"]

    @pz.setter
    def pz(self, val):
        self._data["pz"] = full_array(len(self), val)

    @property
    def t(self):
        """
        t coordinate in [s]
        """
        return self._data["t"]

    @t.setter
    def t(self, val):
        self._data["t"] = full_array(len(self), val)

    @property
    def status(self):
        """
        status coordinate in [1]
        """
        return self._data["status"]

    @status.setter
    def status(self, val):
        self._data["status"] = full_array(len(self), val, dtype=int)

    @property
    def weight(self):
        """
        weight coordinate in [C]
        """
        return self._data["weight"]

    @weight.setter
    def weight(self, val):
        self._data["weight"] = full_array(len(self), val)

    @property
    def id(self):
        """
        id integer
        """
        if "id" not in self._data:
            self.assign_id()

        return self._data["id"]

    @id.setter
    def id(self, val):
        if "id" not in self._settable_array_keys:
            self._settable_array_keys.append("id")
        self._data["id"] = full_array(len(self), val, dtype=int)

    @property
    def s(self):
        """
        Longitudinal position in the curvilinear lattice coordinate system (m).

        Optional; the openPMD `sPosition` record, Bmad `s`. Not updated by
        `drift_to_z` or `drift_to_t`.
        """
        return self._optional_array("s")

    @s.setter
    def s(self, val):
        self._set_optional_array("s", val)

    @property
    def ix_branch(self):
        """
        Index of the lattice branch the particle is in.

        Optional; the openPMD `branchIndex` record, Bmad `ix_branch`.
        """
        return self._optional_array("ix_branch")

    @ix_branch.setter
    def ix_branch(self, val):
        self._set_optional_array("ix_branch", val)

    @property
    def ix_ele(self):
        """
        Index of the lattice element the particle is in.

        Optional; the openPMD `elementIndex` record, Bmad `ix_ele`.
        """
        return self._optional_array("ix_ele")

    @ix_ele.setter
    def ix_ele(self, val):
        self._set_optional_array("ix_ele", val)

    @property
    def location(self):
        """
        Position relative to the hard edges of the lattice element.

        -1 is the upstream end outside the fringe, 0 inside the element, and 1
        the downstream end; see `beamphysics.status.LocationInElement`.
        Optional; the openPMD `locationInElement` record, Bmad `location`.
        """
        return self._optional_array("location")

    @location.setter
    def location(self, val):
        self._set_optional_array("location", val)

    @property
    def p0c(self):
        """
        Reference momentum times the speed of light (eV).

        Optional; the openPMD `totalMomentumOffset` record, Bmad `p0c`.
        """
        return self._optional_array("p0c")

    @p0c.setter
    def p0c(self, val):
        self._set_optional_array("p0c", val)

    @property
    def p0(self):
        """
        Reference momentum (eV/c).

        Equal in value to `p0c`, which is in energy units (eV). Requires `p0c`.
        """
        return self.p0c

    @property
    def dp(self):
        """
        Momentum deviation from the reference momentum, $p - p_0$ (eV/c).

        Requires `p0c`.
        """
        return self.p - self.p0

    @property
    def px_over_p0(self):
        """
        x momentum relative to the reference momentum, $p_x/p_0$ (dimensionless).

        The Bmad `px` phase space coordinate. Also available as `P['px/p0']`.
        Requires `p0c`.
        """
        return self.px / self.p0

    @property
    def py_over_p0(self):
        """
        y momentum relative to the reference momentum, $p_y/p_0$ (dimensionless).

        The Bmad `py` phase space coordinate. Also available as `P['py/p0']`.
        Requires `p0c`.
        """
        return self.py / self.p0

    @property
    def dp_over_p0(self):
        """
        Relative momentum deviation, $\\delta = (p - p_0)/p_0$ (dimensionless).

        The Bmad `pz` phase space coordinate. Also available as `P['dp/p0']`.
        Requires `p0c`.
        """
        return self.dp / self.p0

    @property
    def spin_x(self):
        """
        Spin x component (hbar).

        Optional; the openPMD `spin/x` record, Bmad `spin(1)`.
        """
        return self._optional_array("spin_x")

    @spin_x.setter
    def spin_x(self, val):
        self._set_optional_array("spin_x", val)

    @property
    def spin_y(self):
        """
        Spin y component (hbar).

        Optional; the openPMD `spin/y` record, Bmad `spin(2)`.
        """
        return self._optional_array("spin_y")

    @spin_y.setter
    def spin_y(self, val):
        self._set_optional_array("spin_y", val)

    @property
    def spin_z(self):
        """
        Spin z component (hbar).

        Optional; the openPMD `spin/z` record, Bmad `spin(3)`.
        """
        return self._optional_array("spin_z")

    @spin_z.setter
    def spin_z(self, val):
        self._set_optional_array("spin_z", val)

    @property
    def charge_state(self):
        """
        Integer charge of an atom or molecule.

        Optional; the openPMD `chargeState` record. Not needed for fundamental
        particles, whose charge follows from `species`.
        """
        return self._optional_array("charge_state")

    @charge_state.setter
    def charge_state(self, val):
        self._set_optional_array("charge_state", val)

    def _optional_array(self, key: str) -> np.ndarray:
        try:
            return self._data[key]
        except KeyError:
            raise AttributeError(
                f"ParticleGroup has no {key!r} data (optional openPMD record "
                f"{component_from_alias[key]!r})"
            ) from None

    def _set_optional_array(self, key: str, val) -> None:
        dtype = int if key in INT_ARRAY_KEYS else float
        full_array_val = full_array(len(self), val, dtype=dtype)
        if key not in self._settable_array_keys:
            self._settable_array_keys.append(key)
        self._data[key] = full_array_val

    @property
    def species(self):
        """
        species string
        """
        return self._data["species"]

    @species.setter
    def species(self, val):
        self._data["species"] = val

    @property
    def data(self):
        """
        Internal data dict
        """
        return self._data

    # -------------------------------------------------
    # Derived data

    def assign_id(self):
        """
        Assign unique integer IDs to all particles.

        Sets ``self.id`` to integers from 1 to ``n_particle``.
        """
        if "id" not in self._settable_array_keys:
            self._settable_array_keys.append("id")
        self.id = default_id(self["n_particle"])

    @property
    def n_particle(self):
        """Total number of particles. Same as len"""
        return len(self)

    @property
    def n_alive(self):
        """Number of alive particles, defined by status == 1"""
        return len(np.where(self.status == 1)[0])

    @property
    def n_dead(self):
        """Number of dead particles, defined by status != 1"""
        return self.n_particle - self.n_alive

    def units(self, key: str) -> pmd_unit:
        """
        Get the unit information (`pmd_unit`) for a given key.

        Parameters
        ----------
        key : str
            Any valid particle key name.

        Returns
        -------
        pmd_unit
        """
        return pg_units(key)

    @property
    def mass(self):
        """Rest mass in eV"""
        return mass_of(self.species)

    @property
    def species_charge(self):
        """Species charge in C"""
        return charge_of(self.species)

    @property
    def charge(self):
        """Total charge in C"""
        return np.sum(self.weight)

    @charge.setter
    def charge(self, val):
        """Rescale weight array so that it sum to this value"""
        assert val > 0, "charge must be >0. This is used to weight the particles."
        self.weight *= val / self.charge

    # Relativistic properties
    @property
    def p(self):
        """Total momemtum in eV/c"""
        return np.sqrt(self.px**2 + self.py**2 + self.pz**2)

    @property
    def energy(self):
        """Total energy in eV"""
        return np.sqrt(self.px**2 + self.py**2 + self.pz**2 + self.mass**2)

    @property
    def kinetic_energy(self):
        """Kinetic energy in eV"""
        return self.energy - self.mass

    # Slopes. Note that these are relative to pz
    @property
    def xp(self):
        """x slope px/pz (dimensionless)"""
        return self.px / self.pz

    @property
    def yp(self):
        """y slope py/pz (dimensionless)"""
        return self.py / self.pz

    @property
    def higher_order_energy(self):
        """
        Fits a quadratic (order=2) to the Energy vs. time, and returns the energy with this subtracted.
        """
        return self.higher_order_energy_calc(order=2)

    @property
    def higher_order_energy_spread(self):
        """
        Legacy syntax to compute the standard deviation of higher_order_energy.
        """
        return self.std("higher_order_energy")

    def higher_order_energy_calc(self, order=2):
        """
        Fits a polynomial with order `order` to the Energy vs. time, and returns the energy with this subtracted.
        """
        # order=2
        if self.std("z") < 1e-12:
            # must be at a screen. Use t
            t = self.t
        else:
            # All particles at the same time. Use z to calc t
            t = self.z / c_light
        energy = self.energy

        best_fit = np.polynomial.Polynomial.fit(t, energy, order)(t)
        return energy - best_fit

    # Polar coordinates. Note that these are centered at x=0, y=0, and not an averge center.
    @property
    def r(self):
        """Radius in the xy plane: r = sqrt(x^2 + y^2) in m"""
        return np.hypot(self.x, self.y)

    @property
    def theta(self):
        """Angle in xy plane: theta = arctan2(y, x) in radians"""
        return np.arctan2(self.y, self.x)

    @property
    def pr(self):
        """
        Momentum in the radial direction in eV/c
        r_hat = cos(theta) xhat + sin(theta) yhat
        pr = p dot r_hat
        """
        theta = self.theta
        return self.px * np.cos(theta) + self.py * np.sin(theta)

    @property
    def ptheta(self):
        """
        Momentum in the polar theta direction.
        theta_hat = -sin(theta) xhat + cos(theta) yhat
        ptheta = p dot theta_hat
        Note that Lz = r*ptheta
        """
        theta = self.theta
        return -self.px * np.sin(theta) + self.py * np.cos(theta)

    @property
    def Lz(self):
        """
        Angular momentum around the z axis in m*eV/c
        Lz = x * py - y * px
        """
        return self.x * self.py - self.y * self.px

    # Relativistic quantities
    @property
    def gamma(self):
        """Relativistic gamma"""
        return self.energy / self.mass

    @gamma.setter
    def gamma(self, val):
        beta_x = self.beta_x
        beta_y = self.beta_y
        beta_z = self.beta_z
        beta = self.beta
        gamma_new = full_array(len(self), val)
        energy_new = gamma_new * self.mass
        beta_new = np.sqrt(gamma_new**2 - 1) / gamma_new
        self._data["px"] = energy_new * beta_new * beta_x / beta
        self._data["py"] = energy_new * beta_new * beta_y / beta
        self._data["pz"] = energy_new * beta_new * beta_z / beta

    @property
    def beta(self):
        """Relativistic beta"""
        return self.p / self.energy

    @property
    def beta_x(self):
        """Relativistic beta, x component"""
        return self.px / self.energy

    @beta_x.setter
    def beta_x(self, val):
        self._data["px"] = full_array(len(self), val) * self.energy

    @property
    def beta_y(self):
        """Relativistic beta, y component"""
        return self.py / self.energy

    @beta_y.setter
    def beta_y(self, val):
        self._data["py"] = full_array(len(self), val) * self.energy

    @property
    def beta_z(self):
        """Relativistic beta, z component"""
        return self.pz / self.energy

    @beta_z.setter
    def beta_z(self, val):
        self._data["pz"] = full_array(len(self), val) * self.energy

    # Normalized coordinates for x and y
    @property
    def x_bar(self):
        """Normalized x in units of sqrt(m)"""
        return normalized_particle_coordinate(self, "x")

    @property
    def px_bar(self):
        """Normalized px in units of sqrt(m)"""
        return normalized_particle_coordinate(self, "px")

    @property
    def Jx(self):
        """Normalized amplitude J in the x-px plane"""
        return particle_amplitude(self, "x")

    @property
    def y_bar(self):
        """Normalized y in units of sqrt(m)"""
        return normalized_particle_coordinate(self, "y")

    @property
    def py_bar(self):
        """Normalized py in units of sqrt(m)"""
        return normalized_particle_coordinate(self, "py")

    @property
    def Jy(self):
        """Normalized amplitude J in the y-py plane"""
        return particle_amplitude(self, "y")

    def delta(self, key: str):
        """
        Return an attribute array relative to its weighted mean.

        Parameters
        ----------
        key : str
            Any valid particle property name.

        Returns
        -------
        numpy.ndarray
            Array of ``self[key] - self.avg(key)``.
        """
        return self[key] - self.avg(key)

    # Statistical property functions

    def min(self, key: str):
        """
        Return the minimum value of a particle property.

        Parameters
        ----------
        key : str
            Any valid particle property name.

        Returns
        -------
        float
            Minimum value.
        """
        return np.min(self[key])

    def max(self, key: str):
        """
        Return the maximum value of a particle property.

        Parameters
        ----------
        key : str
            Any valid particle property name.

        Returns
        -------
        float
            Maximum value.
        """
        return np.max(self[key])

    def ptp(self, key: str):
        """
        Return the peak-to-peak (max - min) range of a particle property.

        Parameters
        ----------
        key : str
            Any valid particle property name.

        Returns
        -------
        float
            Peak-to-peak value.
        """
        return np.ptp(self[key])

    def avg(self, key: str):
        """
        Return the weighted average of a particle property.

        Parameters
        ----------
        key : str
            Any valid particle property name.

        Returns
        -------
        float
            Weighted average using ``self.weight`` as weights.
        """
        dat = self[key]  # equivalent to self.key for accessing properties above
        if np.isscalar(dat):
            return dat
        return np.average(dat, weights=self.weight)

    def std(self, key: str):
        """
        Return the weighted standard deviation of a particle property.

        Parameters
        ----------
        key : str
            Any valid particle property name.

        Returns
        -------
        float
            Weighted standard deviation using ``self.weight`` as weights.
        """
        dat = self[key]
        if np.isscalar(dat):
            return 0
        avg_dat = self.avg(key)
        return np.sqrt(np.average((dat - avg_dat) ** 2, weights=self.weight))

    def cov(self, *keys):
        """
        Covariance matrix from any properties

        Example:
        P = ParticleGroup(h5)
        P.cov('x', 'px', 'y', 'py')

        """
        dats = np.array([self[key] for key in keys])
        return np.cov(dats, aweights=self.weight)

    def histogramdd(self, *keys, bins=10, range=None):
        """
        Wrapper for numpy.histogramdd, but accepts property names as keys.

        Computes the multidimensional histogram of keys. Internally uses weights.

        Example:
            P.histogramdd('x', 'y', bins=50)
        Returns:
            np.array with shape 50x50, edge list

        """
        H, edges = np.histogramdd(
            np.array([self[k] for k in list(keys)]).T,
            weights=self.weight,
            bins=bins,
            range=range,
        )

        return H, edges

    # Beam statistics
    @property
    def norm_emit_x(self):
        """Normalized emittance in the x plane"""
        return norm_emit_calc(self, planes=["x"])

    @property
    def norm_emit_y(self):
        """Normalized emittance in the y plane"""
        return norm_emit_calc(self, planes=["y"])

    @property
    def norm_emit_4d(self):
        """Normalized emittance in the xy planes (4D)"""
        return norm_emit_calc(self, planes=["x", "y"])

    def twiss(self, plane="x", fraction=1, p0c=None):
        """
        Returns Twiss and Dispersion dict.

        plane can be:

        `'x'`, `'y'`, or `'xy'`

        Optionally a fraction of the particles, based on amplitiude, can be specified.
        """
        d = {}
        for p in plane:
            d.update(
                particle_twiss_dispersion(self, plane=p, fraction=fraction, p0c=p0c)
            )
        return d

    def twiss_match(self, beta=None, alpha=None, plane="x", p0c=None, inplace=False):
        """
        Returns a ParticleGroup with requested Twiss parameters.

        See: statistics.matched_particles
        """

        return matched_particles(
            self, beta=beta, alpha=alpha, plane=plane, p0c=p0c, inplace=inplace
        )

    @property
    def in_z_coordinates(self):
        """
        Returns True if all particles have the same z coordinate
        """
        # Check that z are all the same
        return len(np.unique(self.z)) == 1

    @property
    def in_t_coordinates(self):
        """
        Returns True if all particles have the same t coordinate
        """
        # Check that t are all the same
        return len(np.unique(self.t)) == 1

    @property
    def average_current(self):
        """
        Simple average `current = charge / dt` in [A], with `dt =  (max_t - min_t)`
        If particles are in $t$ coordinates, will try `dt = (max_z - min_z) / (c_light * beta_z)`
        """
        dt = np.ptp(self.t)  # ptp 'peak to peak' is max - min
        if dt == 0:
            # must be in t coordinates. Calc with
            dt = np.ptp(self.z) / (self.avg("beta_z") * c_light)
        return self.charge / dt

    def bunching(self, wavelength):
        r"""
        Calculate the normalized bunching parameter, which is the magnitude of the
        complex sum of weighted exponentials at a given point.

        The formula for bunching is given by:

        $$
        B(z, \lambda) = \frac{\left|\sum w_i e^{i k z_i}\right|}{\sum w_i}
        $$

        where:
        - \( z \) is the position array,
        - \( \lambda \) is the wavelength,
        - \( k = \frac{2\pi}{\lambda} \) is the wave number,
        - \( w_i \) are the weights.

        Parameters
        ----------
        wavelength : float
            Wavelength of the wave.


        Returns
        -------
        complex
            The normalized bunching parameter.

        Raises
        ------
        ValueError
            If `wavelength` is not a positive number.
        """

        if self.in_z_coordinates:
            # Approximate z
            z = self.t * self.avg("beta_z") * c_light
        else:
            z = self.z

        return statistics.bunching(z, wavelength, weight=self.weight)

    def info(self, key: str):
        """
        Return information about a specific statistics key.

        Parameters
        ----------
        key : str

        Returns
        -------
        dict
            Information on the specific statistics item, including the following keys:
            label, mathlabel, units, description, formula, reference,
            reference_url, category, dtype, and shape
        """
        from .standards.statistics import get_all_statistics_by_key

        return get_all_statistics_by_key()[key]

    def statistics(self, *keys: str, skip_errors: bool = False) -> dict[str, Any]:
        """
        Compute many statistics at once.

        Equivalent to `{key: self[key] for key in keys}`, but each array
        named by a `mean_`, `sigma_`, `min_`, `max_`, `ptp_`, `delta_` or
        `cov_` key is computed only once, the weighted means, standard
        deviations and covariances of all of them come from a single stacked
        array, and `twiss_` keys share one `twiss` calculation per plane.

        This is much faster than looking keys up one at a time when there
        are many keys, or when the arrays are expensive to compute (e.g.
        `higher_order_energy`, `x_bar`, `Jx`).

        Keys that cannot be computed this way fall back to `self[key]`.

        Parameters
        ----------
        *keys : str
            Statistic keys, as accepted by `self[key]`. Defaults to every
            scalar statistic of the standard. See
            `beamphysics.standards.statistics.scalar_statistic_keys`.
        skip_errors : bool, default=False
            Leave out keys that raise, rather than raising.

        Returns
        -------
        dict of str to Any
            Values by key, in `keys` order.
        """
        if not keys:
            from .standards.statistics import scalar_statistic_keys

            keys = scalar_statistic_keys()

        def try_split(key: str) -> StatisticKey | None:
            # Malformed keys raise from the `self[key]` fallback instead,
            # subject to `skip_errors`
            try:
                return StatisticKey.from_string(_LEGACY_KEYS.get(key, key))
            except ValueError:
                return None

        parsed = {key: try_split(key) for key in keys}
        names = dict.fromkeys(
            name for split in parsed.values() if split for name in split.names
        )

        n_particle = len(self)
        arrays: dict[str, np.ndarray] = {}
        for name in names:
            try:
                values = self[name]
            except Exception:
                pass
            else:
                if np.shape(values) == (n_particle,):
                    arrays[name] = np.asarray(values)

        weights = np.asarray(self.weight, dtype=float)
        bulk: dict[str, Any] = {}
        if arrays and n_particle and np.sum(weights):
            row = {name: i for i, name in enumerate(arrays)}
            data = np.array(list(arrays.values()), dtype=float)
            # The same formulas as `avg`, `std` and `cov`
            mean = np.average(data, axis=1, weights=weights)
            sigma = np.sqrt(
                np.average((data - mean[:, None]) ** 2, axis=1, weights=weights)
            )
            cov_names = {
                name
                for split in parsed.values()
                if split and split.op is StatisticOperator.COV
                for name in split.names
                if name in arrays
            }
            if cov_names:
                cov_row = {name: i for i, name in enumerate(cov_names)}
                cov = np.atleast_2d(
                    np.cov(data[[row[name] for name in cov_names]], aweights=weights)
                )
            ops = {
                StatisticOperator.MEAN: lambda a: mean[row[a]],
                StatisticOperator.SIGMA: lambda a: sigma[row[a]],
                StatisticOperator.DELTA: lambda a: arrays[a] - mean[row[a]],
                StatisticOperator.MIN: lambda a: np.min(arrays[a]),
                StatisticOperator.MAX: lambda a: np.max(arrays[a]),
                StatisticOperator.PTP: lambda a: np.ptp(arrays[a]),
                StatisticOperator.COV: lambda a, b: cov[cov_row[a], cov_row[b]],
            }
            bulk = {
                key: ops[split.op](*split.names)
                for key, split in parsed.items()
                if split and all(name in arrays for name in split.names)
            }

        twiss_plane_to_params: dict[str, list[TwissParameter]] = {}
        for key in parsed:
            res = TwissParameter.parse(key)
            if res is not None:
                twiss_param, plane = res
                twiss_plane_to_params.setdefault(plane, []).append(twiss_param)

        for plane, twiss_params in twiss_plane_to_params.items():
            try:
                result = self.twiss(plane)
            except Exception:
                if not skip_errors:
                    raise
            else:
                for param in twiss_params:
                    bulk[param.key(plane)] = result[f"{param.value}_{plane}"]

        stats: dict[str, Any] = {}
        for key in parsed:
            if key in bulk:
                stats[key] = bulk[key]
                continue
            try:
                stats[key] = self[key]
            except Exception:
                if not skip_errors:
                    raise
        return stats

    def __getitem__(self, key: str):
        """
        Returns a property or statistical quantity that can be computed:

        - `P['x']` returns the x array
        - `P['sigmx_x']` returns the std(x) scalar
        - `P['norm_emit_x']` returns the norm_emit_x scalar
        - `P['x*px/p0']` returns the x * px / p0 array

        Parts can also be given. Example: `P[0:10]` returns a new ParticleGroup with the first 10 elements.
        """

        # Allow for non-string operations:
        if not isinstance(key, str):
            return particle_parts(self, key)
        key = normalize_key(key)

        split = StatisticKey.from_string(key)
        if split is not None:
            op, names = split
            if op is StatisticOperator.COV:
                return self.cov(*names)[0, 1]
            operator = {
                StatisticOperator.MEAN: self.avg,
                StatisticOperator.SIGMA: self.std,
                StatisticOperator.MIN: self.min,
                StatisticOperator.MAX: self.max,
                StatisticOperator.PTP: self.ptp,
                StatisticOperator.DELTA: self.delta,
            }[op]
            return operator(names[0])

        expression = KeyExpression.from_string(key)
        if expression is not None:
            return self._evaluate_expression(key, expression)

        if key.startswith("twiss_"):
            twiss_key = key[6:]
            plane = twiss_key[-1]
            if plane not in {"x", "y"}:
                raise KeyError(
                    f"Invalid twiss key: {key} ({twiss_key}). Must end in plane 'x' or 'y'."
                )
            return self.twiss(plane)[twiss_key]

        if key == "bunching":
            raise ValueError(
                "'bunching' is not a valid key on its own. There should be a suffix to indicate "
                "wavelength, such as: 'bunching_1.23e-4', 'bunching_1.23e-4_nm', or 'bunching_phase_1.23e-4'"
            )

        if "bunching" in key:
            wavelength = parse_bunching_str(key)
            bunching = self.bunching(wavelength)  # complex

            # abs or arg (angle):
            if "phase_" in key:
                return np.angle(bunching)
            return np.abs(bunching)

        return getattr(self, key)

    def _evaluate_expression(self, key: str, expression: KeyExpression):
        def resolve(name):
            if name == "c":
                return c_light
            value = self[name]
            if not np.issubdtype(np.asarray(value).dtype, np.number):
                raise TypeError(
                    f"Operand {name!r} of key expression {key!r} is not numeric"
                )
            return value

        return expression.value(resolve)

    def where(self, x):
        """
        Filter particles by a boolean condition.

        Parameters
        ----------
        x : array_like of bool
            Boolean mask or condition array. Particles where `x` is True
            are selected.

        Returns
        -------
        ParticleGroup
            A new ParticleGroup containing only the selected particles.
        """
        return self[np.where(x)]

    # TODO: should the user be allowed to do this?
    # def __setitem__(self, key, value):
    #    assert key in self._settable_keyes, 'Error: you cannot set:'+str(key)
    #
    #    if key in self._settable_array_keys:
    #        assert len(value) == self.n_particle
    #        self.__dict__[key] = value
    #    elif key ==
    #        print()

    # Simple 'tracking'
    def drift(self, delta_t):
        """
        Drift all particles for a given time interval.

        Updates x, y, z, and t in-place using each particle's velocity.

        Parameters
        ----------
        delta_t : float or numpy.ndarray
            Time interval in seconds. Can be a scalar (same for all particles)
            or an array with one value per particle.
        """
        self.x = self.x + self.beta_x * c_light * delta_t
        self.y = self.y + self.beta_y * c_light * delta_t
        self.z = self.z + self.beta_z * c_light * delta_t
        self.t = self.t + delta_t

    def drift_to_z(self, z=None):
        """
        Drift all particles to the same z position.

        Each particle is drifted by the time needed to reach `z` given
        its longitudinal velocity. After drifting, all z values are set
        exactly to `z`.

        Parameters
        ----------
        z : float, optional
            Target z position in meters. If None, particles are drifted
            to the mean z.
        """
        if z is None:
            z = self.avg("z")
        dt = (z - self.z) / (self.beta_z * c_light)
        self.drift(dt)
        # Fix z to be exactly this value
        self.z = np.full(self.n_particle, z)

    def drift_to_t(self, t=None):
        """
        Drifts all particles to the same t.

        If no t is given, particles will be drifted to the average t
        """
        if t is None:
            t = self.avg("t")
        dt = t - self.t
        self.drift(dt)
        # Fix t to be exactly this value
        self.t = np.full(self.n_particle, t)

    # -------
    # dict methods

    # Do not do this, it breaks deepcopy
    # def __dict__(self):
    #    return self.data

    def to_bmad(self, p0c=None, tref=None):
        r"""
        Convert to Bmad phase space coordinates.

        | Bmad | openPMD-beamphysics             |
        | ---- | ------------------------------- |
        | `x`  | $x$                             |
        | `px` | $p_x/p_0$                       |
        | `y`  | $y$                             |
        | `py` | $p_y/p_0$                       |
        | `z`  | $-\beta c (t - t_\mathrm{ref})$ |
        | `pz` | $p/p_0 - 1$                     |
        | `t`  | $t$                             |

        where $p_0 = p_0c/c$ is the reference momentum.

        Optional records present on this group are included: `s`,
        `ix_branch`, `ix_ele`, `spin_x`, `spin_y`, `spin_z` as they are,
        `location` converted to the Bmad integers, and `id` as `ix_user`.

        Parameters
        ----------
        p0c : float or numpy.ndarray, optional
            Reference momentum times the speed of light (in eV), scalar or
            per particle. Default is None, which uses `self.p0c` when present
            and otherwise self['mean_p'].
        tref : float, optional
            Reference time (in seconds).
            Default is None, which uses self['mean_t'].

        Returns
        -------
        dict
            A dictionary containing Bmad phase space coordinates.
        """
        return bmad.particlegroup_to_bmad(self, p0c=p0c, tref=tref)

    @classmethod
    def from_bmad(cls, bmad_dict):
        """
        Convert Bmad particle data to a ParticleGroup.

        This reverses the conversion done by to_bmad, mapping
        Bmad phase space coordinates back to a ParticleGroup data format.

        Parameters
        ----------
        bmad_dict : dict
            A dictionary containing Bmad phase space coordinates
            with keys:
            'x', 'px', 'y', 'py', 'z', 'pz',
            'charge', 'species', 'p0c', 'tref', 'state'
            and optionally 's', 'ix_branch', 'ix_ele', 'location',
            'spin_x', 'spin_y', 'spin_z', 'ix_user'. A per-particle
            'p0c' array is kept as the `p0c` record.

        Returns
        -------
        ParticleGroup
        """
        data = bmad.bmad_to_particlegroup_data(bmad_dict)
        return cls(data=data)

    @classmethod
    def from_hdf5(
        cls,
        h5: str | pathlib.Path | File | Group,
        include_time_offset: bool = True,
    ) -> ParticleGroup:
        """
        Load the only species of the only iteration of an openPMD file or group.

        Parameters
        ----------
        h5 : str, pathlib.Path, h5py.File, or h5py.Group
            Filename of an openPMD file, or an open handle. A handle carrying
            the openPMD attributes is resolved to its single iteration; one
            that does not is taken to be the particle group itself.
        include_time_offset : bool, optional
            Add the "timeOffset" record to `t`. When False, `t` holds the bare
            "time" record. The position and momentum offsets are always
            included. Default is True.

        Returns
        -------
        ParticleGroup
        """
        with _only_iteration_only_species_group(h5) as group:
            data = load_species_data(group, include_time_offset=include_time_offset)
        return cls(data=data)

    @classmethod
    def from_genesis4(
        cls,
        h5: str | pathlib.Path | File,
        smear: bool = False,
        wrap: bool = False,
        z0: float = 0.0,
        slices: list[int] | None = None,
        equal_weights: bool = False,
        cutoff: float = 0.0,
        n_particle: int | None = None,
        rng: int | np.random.Generator | None = None,
    ) -> ParticleGroup:
        """
        Create a ParticleGroup from a Genesis4 `.par` HDF5 file.

        This method loads slice-based macroparticle data from a Genesis 4 `.par`
        file, reconstructs the 6D phase space distribution, and returns it as a
        ParticleGroup. Supports optional smearing and resampling.

        Parameters
        ----------
        h5 : str, pathlib.Path, or h5py.File
            Path to a Genesis 4 `.par` HDF5 file, or an open h5py file handle.

        smear : bool, default=False
            Genesis4 often samples the beam by skipping slices
            in a step called 'sample'.
            This will smear out the theta coordinate over these slices,
            preserving the modulus.

        slices : list of int, optional
            Specific slice indices to include. If None, all available slices are used.

        wrap: bool, default = False
            If true, the z position within a slice will be modulo the slice length.

        z0 : float, default=0.0
            Initial z-position for slice index 1, in meters.

        equal_weights : bool, default=False
            If True, particles are resampled within each slice so that all output
            particles have equal charge weights. Only existing particles are used
            (the beam is never upsampled), so the output count is generally
            smaller. Useful for simulations that require uniform macroparticles.
            Mutually exclusive with `n_particle`.

        cutoff : float, default=0.0
            Minimum per-particle weight in Coulombs. By default (0.0) nothing is
            dropped for being sub-physical; pass a positive value (e.g. the
            elementary charge ~1.6e-19) to discard slices whose macroparticles
            would carry less than a single electron. Zero-current and non-finite
            slices are always removed. Ignored for one4one beams, where each
            macroparticle is a single electron of weight exactly the elementary
            charge.

        n_particle : int, optional
            Subsample the beam to exactly this many particles as it is read,
            retaining the per-slice weights (rescaled once so the total charge
            is conserved exactly) and thinning each slice in proportion to its
            particle count so the charge profile is preserved. Only the
            selected particles are read from the file — huge (e.g. one4one)
            files are downsampled immediately, without ever loading the full
            beam. Values >= the number of particles in the file are a no-op.
            Use `genesis4_parfile_n_particle` to find the file's total count.
            Mutually exclusive with `equal_weights`.

        rng : numpy.random.Generator or seed, optional
            Random number generator or seed used for smearing and resampling.
            If None, a new default RNG is created.

        Returns
        -------
        ParticleGroup
            A ParticleGroup instance constructed from the `.par` file.
        """
        data = genesis4_par_to_data(
            h5=h5,
            smear=smear,
            wrap=wrap,
            z0=z0,
            slices=slices,
            equal_weights=equal_weights,
            cutoff=cutoff,
            n_particle=n_particle,
            rng=rng,
        )
        return cls(data=data)

    # -------
    # Writers

    def write_astra(self, filePath, verbose=False, probe=False):
        """
        Write Astra style particles.

        For now, the species must be electrons.

        If probe, the six standard probe particles will be written.
        """
        write_astra(self, filePath, verbose=verbose, probe=probe)

    def write_bmad(self, filePath, p0c=None, t_ref=0, verbose=False):
        """
        Write particle data in Bmad format.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        p0c : float, optional
            Reference momentum in eV/c. If None, the average pz is used.
        t_ref : float, optional
            Reference time in seconds. Default is 0.
        verbose : bool, optional
            If True, print information during writing. Default is False.

        Spin, `ix_ele` and `location` columns are written when the group
        carries those records.
        """
        bmad.write_bmad(self, filePath, p0c=p0c, t_ref=t_ref, verbose=verbose)

    def write_elegant(self, filePath, verbose=False):
        """
        Write particle data in Elegant SDDS format.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        """
        write_elegant(self, filePath, verbose=verbose)

    def write_genesis2_beam_file(self, filePath, n_slice=None, verbose=False):
        """
        Write particle data as a Genesis 1.3 v2 beam file.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        n_slice : int, optional
            Number of slices. If None, a default is determined automatically.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        """
        # Get beam columns
        beam_columns = genesis2_beam_data(self, n_slice=n_slice)
        # Actually write the file
        write_genesis2_beam_file(filePath, beam_columns, verbose=verbose)

    def write_genesis4_beam(
        self, filePath, n_slice=None, return_input_str=False, verbose=False
    ):
        """
        Write particle data as a Genesis 1.3 v4 beam file.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        n_slice : int, optional
            Number of slices. If None, a default is determined automatically.
        return_input_str : bool, optional
            Defaults to False.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        """
        return write_genesis4_beam(
            self,
            filePath,
            n_slice=n_slice,
            return_input_str=return_input_str,
            verbose=verbose,
        )

    def write_genesis4_distribution(self, filePath, verbose=False):
        """
        Write particle data as a Genesis 1.3 v4 distribution HDF5 file.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        """
        write_genesis4_distribution(self, filePath, verbose=verbose)

    def write_gpt(self, filePath, asci2gdf_bin=None, verbose=False):
        """
        Write particle data in GPT (General Particle Tracer) format.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        asci2gdf_bin : str, optional
            Path to the ``asci2gdf`` binary for GDF conversion. If None,
            an ASCII file is written.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        """
        write_gpt(self, filePath, asci2gdf_bin=asci2gdf_bin, verbose=verbose)

    def write_impact(
        self,
        filePath,
        cathode_kinetic_energy_ref=None,
        include_header=True,
        verbose=False,
        n_columns=6,
    ):
        """
        Write particle data in Impact-T format.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        cathode_kinetic_energy_ref : float, optional
            Reference kinetic energy at the cathode in eV, used to convert t
            to z for cathode emission. If None, particles must have the same
            time and are started in free space.
        include_header : bool, optional
            If True, include the Impact-T header line. Default is True.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        n_columns : int, optional
            6 for `Flagdist=16`. 9 adds charge/mass, charge per macroparticle
            and id, for `Flagdist=166`. Default is 6.

        Returns
        -------
        dict
            Settings for the Impact-T header, including `Np` and `Flagdist`.
        """
        from .interfaces.impact import write_impact

        return write_impact(
            self,
            filePath,
            cathode_kinetic_energy_ref=cathode_kinetic_energy_ref,
            include_header=include_header,
            verbose=verbose,
            n_columns=n_columns,
        )

    def write_litrack(self, filePath, p0c=None, verbose=False):
        """
        Write particle data in LiTrack format.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        p0c : float, optional
            Reference momentum in eV/c. If None, the average pz is used.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        """
        return write_litrack(self, outfile=filePath, p0c=p0c, verbose=verbose)

    def write_lucretia(
        self, filePath, ele_name="BEGINNING", t_ref=0, stop_ix=None, verbose=False
    ):
        """
        Write particle data in Lucretia format.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        ele_name : str, optional
            Element name for the Lucretia beam. Default is ``'BEGINNING'``.
        t_ref : float, optional
            Reference time in seconds. Default is 0.
        stop_ix : int, optional
            Stop index for the Lucretia beam structure.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        """
        return write_lucretia(
            self, filePath, ele_name=ele_name, t_ref=t_ref, stop_ix=stop_ix
        )

    def write_simion(self, filePath, color=0, flip_z_to_x=True, verbose=False):
        """
        Write particle data in SIMION format.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        color : int, optional
            SIMION color index for particles. Default is 0.
        flip_z_to_x : bool, optional
            If True, swap z and x axes for SIMION's coordinate convention.
            Default is True.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        """
        return write_simion(
            self, filePath, verbose=verbose, color=color, flip_z_to_x=flip_z_to_x
        )

    def write_opal(self, filePath, verbose=False, dist_type="emitted"):
        """
        Write particle data in OPAL (Object Oriented Parallel Accelerator Library) format.

        Parameters
        ----------
        filePath : str or pathlib.Path
            Output file path.
        verbose : bool, optional
            If True, print information during writing. Default is False.
        dist_type : str, optional
            Distribution type, either ``'emitted'`` or ``'injected'``.
            Default is ``'emitted'``.
        """
        return write_opal(self, filePath, verbose=verbose, dist_type=dist_type)

    # openPMD
    def write(self, h5, name=None, t_offset=0.0) -> None:
        """
        Write particle data to an HDF5 file or group in openPMD format.

        Parameters
        ----------
        h5 : str or pathlib.Path or h5py.File or h5py.Group
            Target for writing:
            - str or pathlib.Path: path to a new HDF5 file to be created (opened in mode "w").
              Environment variables in path strings are expanded (via
              os.path.expandvars) before file creation.
            - h5py.File: an already opened file handle; a new "particles" group is created.
            - h5py.Group: an existing group; assumed to be an appropriate location to write data.
                This is for advanced users who know what they are doing.
                Any other object is treated as a group-like handle compatible with `write_pmd_bunch`.
        name : str, optional
            Name for the subgroup/bunch written inside the "particles" group (or provided group).
            If None, `write_pmd_bunch` will write directly to the "particles" group.
        t_offset : float or numpy.ndarray, optional
            Time offset, scalar or per-particle, written as the openPMD "timeOffset"
            record. Omitted when zero. Default is 0.0.

        Returns
        -------
        None

        Examples
        --------
        Write to a new file:
        >>> P.write("beam.h5")

        Write to an already opened file:
        >>> import h5py
        >>> with h5py.File("beam.h5", "w") as f:
        ...     P.write(f)

        Write into an existing group and name the bunch:
        >>> import h5py
        >>> with h5py.File("beam.h5", "w") as f:
        ...     grp = f["particles"]
        ...     particles.write(grp, name="bunch1")
        """
        if isinstance(h5, (str, pathlib.Path)):
            fname = os.path.expandvars(h5)
            g = File(fname, "w")
            pmd_init(g, basePath="/", particlesPath="particles")
            g = g.create_group("particles")
        elif isinstance(h5, File):
            pmd_init(h5, basePath="/", particlesPath="particles")
            g = h5.create_group("particles")
        else:
            g = h5

        write_pmd_bunch(g, self, name=name, t_offset=t_offset)

    # Plotting
    # --------
    def plot(
        self,
        key1="x",
        key2=None,
        bins=None,
        *,
        xlim=None,
        ylim=None,
        return_figure=False,
        tex=True,
        nice=True,
        ellipse=False,
        **kwargs,
    ):
        """
        1d or 2d density plot.

        If one key is given, this will plot the density of that key.
        Example:
            .plot('x')

        If two keys arg given, this will plot a 2d marginal plot.
        Example:
            .plot('x', 'px')


        Parameters
        ----------
        key1 : str, default = 't'
            Key to bin on the x-axis

        key2 : str, default = None
            Key to bin on the y-axis.

        bins : int, default = None
           Number of bins. If None, this will use a heuristic: bins = sqrt(n_particle/4)

        xlim : tuple, default = None
            Manual setting of the x-axis limits. Note that these are in raw, unscaled units.

        ylim : tuple, default = None
            Manual setting of the y-axis limits. Note that these are in raw, unscaled units.

        tex : bool, default = True
            Use TEX for labels

        nice : bool, default = True
            Scale to nice units

        ellipse : bool, default = True
            If True, plot an ellipse representing the
            2x2 sigma matrix

        return_figure : bool, default = False
            If true, return a matplotlib.figure.Figure object

        **kwargs
            Any additional kwargs to send to the the plot in: plt.subplots(**kwargs)


        Returns
        -------
        None or fig: matplotlib.figure.Figure
            This only returns a figure object if return_figure=T, otherwise returns None

        """

        if not key2:
            fig = density_plot(
                self, key=key1, bins=bins, xlim=xlim, tex=tex, nice=nice, **kwargs
            )
        else:
            fig = marginal_plot(
                self,
                key1=key1,
                key2=key2,
                bins=bins,
                xlim=xlim,
                ylim=ylim,
                tex=tex,
                nice=nice,
                ellipse=ellipse,
                **kwargs,
            )

        if return_figure:
            return fig

    def slice_statistics(self, *keys, n_slice=100, slice_key=None):
        """
        Compute slice statistics along the bunch.

        Parameters
        ----------
        *keys : str
            Statistical quantities to compute per slice (e.g., ``'sigma_x'``,
            ``'norm_emit_x'``, ``'mean_energy'``).
        n_slice : int, optional
            Number of slices. Default is 100.
        slice_key : str, optional
            Key to slice on. If None, defaults to ``'z'`` when particles are in
            t-coordinates, or ``'t'`` otherwise.

        Returns
        -------
        dict
            Dictionary of slice statistics arrays, including a
            ``'current'`` or ``'density'`` key computed from charge
            per slice.
        """

        if slice_key is None:
            if self.in_t_coordinates:
                slice_key = "z"

            else:
                slice_key = "t"

        if slice_key in ("t", "delta_t"):
            density_name = "current"
        else:
            density_name = "density"

        keys = set(keys)
        keys.add("mean_" + slice_key)
        keys.add("ptp_" + slice_key)
        keys.add("charge")
        slice_dat = slice_statistics(
            self, n_slice=n_slice, slice_key=slice_key, keys=keys
        )

        slice_dat[density_name] = slice_dat["charge"] / slice_dat["ptp_" + slice_key]

        return slice_dat

    def slice_plot(
        self,
        *keys,
        n_slice=100,
        slice_key=None,
        tex=True,
        nice=True,
        return_figure=False,
        xlim=None,
        ylim=None,
        **kwargs,
    ):
        """
        Plot slice statistics along the bunch.

        Parameters
        ----------
        *keys : str
            Keys to plot slice statistics for (e.g., ``'sigma_x'``, ``'norm_emit_x'``).
        n_slice : int, optional
            Number of slices. Default is 100.
        slice_key : str, optional
            Key to slice on. If None, defaults to ``'z'`` for t-coordinates or
            ``'t'`` for z-coordinates.
        tex : bool, optional
            Use TeX for axis labels. Default is True.
        nice : bool, optional
            Scale to nice units. Default is True.
        return_figure : bool, optional
            If True, return the matplotlib Figure. Default is False.
        xlim : tuple of float, optional
            Manual x-axis limits in raw units.
        ylim : tuple of float, optional
            Manual y-axis limits in raw units.
        **kwargs
            Additional keyword arguments passed to ``plt.subplots``.

        Returns
        -------
        None or matplotlib.figure.Figure
            Returns a Figure only if ``return_figure=True``.
        """
        fig = slice_plot(
            self,
            *keys,
            n_slice=n_slice,
            slice_key=slice_key,
            tex=tex,
            nice=nice,
            xlim=xlim,
            ylim=ylim,
            **kwargs,
        )

        if return_figure:
            return fig

    def apply_wakefield(
        self,
        wakefield: WakefieldBase | TaylorWakefield,
        length: float | None = None,
        inplace: bool = False,
        include_self_kick: bool = True,
        **kwargs,
    ):
        """
        Apply wakefield momentum kicks to this ParticleGroup.

        Supports two kinds of wakefield objects:

        - Longitudinal wakefields (`WakefieldBase` subclasses) providing
          `particle_kicks(z, weight)` in [eV/m]. These require `length`,
          and only `pz` is changed.
        - 3D Taylor-expanded wakefields (`TaylorWakefield`) providing
          `particle_kicks_3d(x, y, z, weight)` in [eV/c] for the whole
          structure (the structure length is baked into the wake table).
          These forbid `length`, and `px`, `py`, and `pz` are changed.

        Parameters
        ----------
        wakefield : WakefieldBase or TaylorWakefield
            The wakefield to apply.
        length : float, optional
            Length over which the wakefield acts [m]. Required for
            longitudinal (1D) wakefields; must be None for 3D Taylor
            wakefields.
        inplace : bool, optional
            If True, modifies in place. If False, returns a modified copy.
            Default is False.
        include_self_kick : bool, optional
            Whether to include the self-kick term. Default is True.
            For 3D Taylor wakefields the half self-term is always
            included, and False raises a ValueError.
        **kwargs
            Extra arguments passed to `particle_kicks_3d` for 3D
            wakefields (e.g. `n_points`, `filter_order`, `factor`).
            Not accepted for 1D wakefields.

        Returns
        -------
        ParticleGroup or None
            Modified ParticleGroup if inplace=False, otherwise None.

        Examples
        --------
        ::

            from beamphysics.wakefields import ResistiveWallWakefield
            wake = ResistiveWallWakefield.from_material("copper-slac-pub-10707", radius=2.5e-3)
            P_after = P.apply_wakefield(wake, length=10.0)

            from beamphysics.wakefields import TaylorWakefield
            wake3d = TaylorWakefield.from_file("wake_table.dat")
            P_after = P.apply_wakefield(wake3d)
        """
        if not inplace:
            P = self.copy()
        else:
            P = self

        # Extract z positions
        if P.in_t_coordinates:
            z = np.asarray(P.z)
        else:
            z = -c_light * np.asarray(P.t)

        weight = np.asarray(P.weight)

        if hasattr(wakefield, "particle_kicks_3d"):
            if length is not None:
                raise ValueError(
                    "length must be None for 3D Taylor wakefields: "
                    "the structure length is included in the wake table"
                )
            if not include_self_kick:
                raise ValueError(
                    "include_self_kick=False is not supported for 3D Taylor "
                    "wakefields: the half self-term is always included"
                )
            dpx, dpy, dpz = wakefield.particle_kicks_3d(P.x, P.y, z, weight, **kwargs)
            P.px += dpx
            P.py += dpy
            P.pz += dpz
        else:
            if length is None:
                raise ValueError("length is required for longitudinal wakefields")
            if kwargs:
                raise TypeError(
                    f"Unexpected keyword arguments for a longitudinal "
                    f"wakefield: {sorted(kwargs)}"
                )
            kicks = wakefield.particle_kicks(
                z, weight, include_self_kick=include_self_kick
            )
            P.pz += kicks * length

        if not inplace:
            return P

    def wakefield_plot(
        self,
        wake: WakefieldBase,
        key=None,
        nice=True,
        ax=None,
        xlim=None,
        ylim=None,
        tex=True,
        bins=None,
        **kwargs,
    ):
        """
        Plot per-particle wakefield kicks overlaid with the bunch density.

        This function overlays the computed wakefield kicks (in eV/m) as a scatter plot on
        the primary y-axis, and the corresponding particle density as a histogram on a
        secondary y-axis. The independent variable is chosen automatically based on the
        coordinate system or specified explicitly with `key`.

        Parameters
        ----------
        wake : WakefieldBase
            A wakefield object providing the `particle_kicks(z, weight)` method,
            returning longitudinal wakefield kicks in eV/m.

        key : str, optional
            Key to use as the independent variable. If None, defaults to 'delta_z/c' or 'delta_t'
            depending on `particle_group.in_t_coordinates`.

        nice : bool, default=True
            If True, applies unit-aware scaling using SI prefixes (e.g., mm, ns).

        ax : matplotlib.axes.Axes, optional
            An existing Axes to plot into. If None, a new figure and axes are created.

        xlim : tuple of float, optional
            Limits to apply to the x-axis, in native units.

        ylim : tuple of float, optional
            Limits to apply to the y-axis (wakefield kick), in native units.

        tex : bool, default=True
            Whether to use TeX-style math formatting for labels.

        bins : int or str, optional
            Number of bins to use for the density histogram.

        kwargs : dict
            Additional keyword arguments passed to `plt.subplots()` if a new axis is created.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The matplotlib figure containing the plot.
        """

        wakefield_plot(
            self,
            wake,
            key=key,
            nice=nice,
            ax=ax,
            xlim=xlim,
            ylim=ylim,
            tex=tex,
            bins=bins,
            **kwargs,
        )

    # New constructors
    def split(self, n_chunks=100, key="z"):
        """
        Split the particle group into even chunks sorted by a key.

        Parameters
        ----------
        n_chunks : int, optional
            Number of chunks to split into. Default is 100.
        key : str, optional
            Particle attribute to sort by before splitting. Default is ``'z'``.

        Returns
        -------
        list of ParticleGroup
            A list of ParticleGroup objects, one per chunk.
        """
        return split_particles(self, n_chunks=n_chunks, key=key)

    def fractional_split(self, fractions: float | list, key: str):
        """
        Split particles based on a given array key and a list of specified fractions or a single fraction.

        Parameters
        ----------
        fractions : float or list of float
            A fraction or a list of fractions used for splitting the particles. All values must be between 0 and 1 (exclusive).

        key : str
            The attribute of particles to be used for sorting and splitting (e.g., 'z' for longitudinal position).

        Returns
        -------
        particle_groups : list of ParticleGroup
            A list of ParticleGroup objects, each representing a subset of particles based on the specified fractions.

        Description
        -----------
        This function splits the given group of particles into multiple subsets based on the provided attribute (e.g., position).
        The splits are determined such that each specified fraction of the total particle weights is separated.
        The function first sorts the particles by the specified key, computes the cumulative sum of weights,
        and determines the split values. It then returns a list of ParticleGroup objects representing the split subsets.

        """

        # Ensure fractions is a list
        if isinstance(fractions, (float, int)):
            fractions = [fractions]

        # Validate fraction values
        if any(f <= 0 or f >= 1 for f in fractions):
            raise ValueError("All fraction values must be between 0 and 1 (exclusive)")

        # Sort particles by the specified key
        ixs = np.argsort(self[key])
        sorted_particles = self[ixs]

        # Sorted weights
        ws = sorted_particles.weight
        total_weight = np.sum(ws)
        cw = np.cumsum(ws) / total_weight

        # Use vectorized searchsorted to determine split indices
        fractions = np.array(fractions)
        split_indices = np.searchsorted(cw, fractions, side="right")

        # Create ParticleGroup subsets for each split
        particle_groups = []
        previous_index = 0
        for isplit in split_indices:
            particle_groups.append(sorted_particles[previous_index:isplit])
            previous_index = isplit

        # Add the remaining particles to the last group
        if previous_index < len(sorted_particles):
            particle_groups.append(sorted_particles[previous_index:])

        return particle_groups

    def copy(self):
        """
        Return a deep copy of this ParticleGroup.

        Returns
        -------
        ParticleGroup
            An independent copy with no shared data.
        """
        return deepcopy(self)

    def resample(self, n=0, equal_weights=False):
        """
        Resample particles randomly.

        If n equals self.n_particle or n=0,
        particle indices will be scrambled.

        Otherwise if weights are equal, a random subset of particles will be selected.

        Otherwise if weights are not equal, particles will be sampled according
        to their weight using
        [scipy.stats.rv_discrete](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_discrete.html).
        Note that this latter method can result in duplicate particles,
        and can be very slow for a large number of particles.

        Parameters
        ----------
        n : int, default=0
            Number to resample.
            If n=0, this will use all particles.

        equal_weights : bool, default=False
            If True, will ensure that all particles have equal weights.

        Returns
        -------
        ParticleGroup
        """
        data = resample_particles(self, n, equal_weights=equal_weights)
        return ParticleGroup(data=data)

    # Internal sorting
    def _sort(self, key: str):
        """
        Sort all internal arrays in-place by a particle property.

        Parameters
        ----------
        key : str
            Particle property to sort by (e.g., ``'z'``, ``'t'``).
        """
        ixlist = np.argsort(self[key])
        for k in self._settable_array_keys:
            self._data[k] = self[k][ixlist]

    # Operator overloading
    def __add__(self, other):
        """
        Overloads the + operator to join particle groups.
        Simply calls join_particle_groups
        """
        return join_particle_groups(self, other)

    def __contains__(self, item):
        """Checks internal data"""
        return True if item in self._data else False

    def __eq__(self, other):
        """Check equality of species and internal data"""
        if isinstance(other, ParticleGroup):
            if self.species != other.species:
                return False
            keys = ["x", "px", "y", "py", "z", "pz", "t", "status", "weight"]
            for key in keys:
                if not np.allclose(self[key], other[key]):
                    return False

            for key in OPTIONAL_PARTICLE_KEYS:
                if key == "id":
                    continue
                if (key in self._data) != (key in other._data):
                    return False
                if key not in self._data:
                    continue
                if key in INT_ARRAY_KEYS:
                    if not np.array_equal(self._data[key], other._data[key]):
                        return False
                elif not np.allclose(self._data[key], other._data[key]):
                    return False

            # Compare ids without triggering assign_id as a side effect. If only
            # one operand has explicit ids, compare them against the default ids
            # (1..n) that assign_id would otherwise produce for the other.
            self_has_id = "id" in self._data
            other_has_id = "id" in other._data
            if self_has_id or other_has_id:
                self_id = self._data["id"] if self_has_id else default_id(len(self))
                other_id = other._data["id"] if other_has_id else default_id(len(other))
                return np.array_equal(self_id, other_id)
            return True

        return NotImplemented

    def __len__(self):
        """Return the number of particles."""
        return len(self[self._settable_array_keys[0]])

    def __str__(self):
        """Return a human-readable summary string."""
        s = f"ParticleGroup with {self.n_particle} particles with total charge {self.charge} C"
        return s

    def __repr__(self):
        """Return a detailed string representation with memory location."""
        memloc = hex(id(self))
        return f"<ParticleGroup with {self.n_particle} particles at {memloc}>"

    # Transformations
    # ---------------
    def linear_point_transform(
        self, mat3: np.ndarray | Sequence[Sequence[float]]
    ) -> None:
        """
        Applies a linear transformation to the particle's spatial coordinates and
        their conjugate momenta.

        The spatial coordinates (x, y, z) are transformed using:
            [x', y', z'] = mat3 @ [x, y, z]

        The conjugate momenta (px, py, pz) are transformed using:
            [px', py', pz'] = inv(mat3.T) @ [px, py, pz]

        Parameters
        ----------
        mat3 : array-like of shape (3, 3)
            A 3x3 transformation matrix. Must be convertible to a NumPy array.
            Coordinates must be ordered as (x, y, z).

        Raises
        ------
        ValueError
            If `mat3` is not a 3x3 matrix.
        LinAlgError
            If the transformation matrix is singular (i.e., not invertible).

        Notes
        -----
        This method modifies the object in-place.
        """
        mat3 = np.asarray(mat3, dtype=float)
        if mat3.shape != (3, 3):
            raise ValueError("mat3 must be a 3x3 matrix.")

        # Grab original coordinates
        x, y, z = self.x, self.y, self.z
        px, py, pz = self.px, self.py, self.pz

        # Transform spatial coordinates: [x', y', z'] = mat3 @ [x, y, z]
        self.x = mat3[0, 0] * x + mat3[0, 1] * y + mat3[0, 2] * z
        self.y = mat3[1, 0] * x + mat3[1, 1] * y + mat3[1, 2] * z
        self.z = mat3[2, 0] * x + mat3[2, 1] * y + mat3[2, 2] * z

        # Transform momenta using inverse-transpose: [px', py', pz'] = inv(mat3.T) @ [px, py, pz]
        # Calculate inverse-transpose matrix elements
        inv_mat3_T = np.linalg.inv(mat3.T)
        self.px = inv_mat3_T[0, 0] * px + inv_mat3_T[0, 1] * py + inv_mat3_T[0, 2] * pz
        self.py = inv_mat3_T[1, 0] * px + inv_mat3_T[1, 1] * py + inv_mat3_T[1, 2] * pz
        self.pz = inv_mat3_T[2, 0] * px + inv_mat3_T[2, 1] * py + inv_mat3_T[2, 2] * pz

    def rotate(
        self,
        *,
        x_rot: float = 0.0,
        y_rot: float = 0.0,
        z_rot: float = 0.0,
        order: str = "zxy",
        xc: float = 0.0,
        yc: float = 0.0,
        zc: float = 0.0,
    ) -> None:
        """
        Rotate the beam inplace by the specified angles first around the z axis, then the x axis, finally around the y axis.

        Parameters
        ----------
        x_rot : float, optional
            Rotation around the x axis, radians
        y_rot : float, optional
            Rotation around the y axis, radians
        z_rot : float, optional
            Rotation around the z axis, radians
        order : str
            A 3-character string specifying the rotation order (e.g., 'zxy', 'zyx').
            Each character must be one of 'x', 'y', or 'z'.
        xc : float
            Center of rotation, x coordinate. Default to zero
        yc : float
            Center of rotation, y coordinate. Default to zero
        zc : float
            Center of rotation, z coordinate. Default to zero

        Notes
        -----
        This method modifies the object in-place.
        """
        # Special case transformations
        if (x_rot == 0.0) and (y_rot == 0.0):
            return self.rotate_z(z_rot, xc=xc, yc=yc)
        if (x_rot == 0.0) and (z_rot == 0.0):
            return self.rotate_y(y_rot, xc=xc, zc=zc)
        if (z_rot == 0.0) and (y_rot == 0.0):
            return self.rotate_x(x_rot, yc=yc, zc=zc)

        # Shift beam
        self.x = self.x - xc
        self.y = self.y - yc
        self.z = self.z - zc

        # Perform rotation
        self.linear_point_transform(
            get_rotation_matrix(x_rot=x_rot, y_rot=y_rot, z_rot=z_rot, order=order)
        )

        # Shift back
        self.x = self.x + xc
        self.y = self.y + yc
        self.z = self.z + zc

    def rotate_x(
        self,
        theta: float,
        yc: float = 0.0,
        zc: float = 0.0,
    ) -> None:
        """
        Rotate the object about the x-axis by angle `theta` (radians).
        Affects y–z coordinates and py–pz momenta.

        Parameters
        ----------
        theta : float
            Angle of rotation, radians
        yc : float
            Center of rotation, y coordinate. Default to zero
        zc : float
            Center of rotation, z coordinate. Default to zero
        """
        # Shift beam
        self.y = self.y - yc
        self.z = self.z - zc

        c = np.cos(theta)
        s = np.sin(theta)

        y, z = self.y, self.z
        py, pz = self.py, self.pz

        self.y = c * y - s * z
        self.z = s * y + c * z

        self.py = c * py - s * pz
        self.pz = s * py + c * pz

        # Shift back
        self.y = self.y + yc
        self.z = self.z + zc

    def rotate_y(
        self,
        theta: float,
        xc: float = 0.0,
        zc: float = 0.0,
    ) -> None:
        """
        Rotate the object about the y-axis by angle `theta` (radians).
        Affects z–x coordinates and pz–px momenta.

        Parameters
        ----------
        theta : float
            Angle of rotation, radians
        xc : float
            Center of rotation, x coordinate. Default to zero
        zc : float
            Center of rotation, z coordinate. Default to zero
        """
        # Shift beam
        self.x = self.x - xc
        self.z = self.z - zc

        c = np.cos(theta)
        s = np.sin(theta)

        z, x = self.z, self.x
        pz, px = self.pz, self.px

        self.z = c * z - s * x
        self.x = s * z + c * x

        self.pz = c * pz - s * px
        self.px = s * pz + c * px

        # Shift beam
        self.x = self.x + xc
        self.z = self.z + zc

    def rotate_z(
        self,
        theta: float,
        xc: float = 0.0,
        yc: float = 0.0,
    ) -> None:
        """
        Rotate the object about the z-axis by angle `theta` (radians).
        Affects x–y coordinates and px–py momenta.

        Parameters
        ----------
        theta : float
            Angle of rotation, radians
        xc : float
            Center of rotation, x coordinate. Default to zero
        yc : float
            Center of rotation, y coordinate. Default to zero
        """
        # Shift beam
        self.x = self.x - xc
        self.y = self.y - yc

        c = np.cos(theta)
        s = np.sin(theta)

        x, y = self.x, self.y
        px, py = self.px, self.py

        self.x = c * x - s * y
        self.y = s * x + c * y

        self.px = c * px - s * py
        self.py = s * px + c * py

        # Shift beam
        self.x = self.x + xc
        self.y = self.y + yc


# -----------------------------------------
# helper functions for ParticleGroup class


def single_particle(
    x=0.0,
    px=0.0,
    y=0.0,
    py=0.0,
    z=0.0,
    pz=0.0,
    t=0.0,
    weight=1.0,
    status=1,
    species="electron",
):
    """
    Convenience function to make ParticleGroup with a single particle.

    Only the required keys are set; optional records such as `s` or `ix_ele`
    are not.

    Units:
        x, y, z: m
        px, py, pz: eV/c
        t: s
        weight: C
        status=1 => live particle

    """
    data = dict(
        x=x,
        px=px,
        y=y,
        py=py,
        z=z,
        pz=pz,
        t=t,
        weight=weight,
        status=status,
        species=species,
    )
    return ParticleGroup(data=data)


def centroid(particle_group: ParticleGroup) -> ParticleGroup:
    """
    Convenience function to return a single particle representing
    the average of all coordinates. Only considers live particles.

    Only the required keys are set; optional records such as `s` or `ix_ele`
    are not carried over.
    """
    good = particle_group.status == 1
    pg = particle_group[good]
    data = {key: pg.avg(key) for key in ["x", "px", "y", "py", "z", "pz", "t"]}
    data["species"] = pg.species
    data["weight"] = pg.charge
    data["status"] = 1
    return ParticleGroup(data=data)


def default_id(n):
    """
    Return the default particle ids: integers from 1 to ``n``.

    Parameters
    ----------
    n : int
        Number of particles.

    Returns
    -------
    numpy.ndarray
        Array ``[1, 2, ..., n]``.
    """
    return np.arange(1, n + 1)


def _round_to_int_array(val):
    """
    Coerce `val` into a `np.ndarray` with `dtype` int by way of rounding (if necessary).
    """
    if not isinstance(val, np.ndarray):
        val = np.asarray(val)

    if np.issubdtype(val.dtype, int):
        return val

    return np.asarray(np.round(val), dtype=int)


def full_array(n, val, dtype=None):
    """
    Casts a value into a full array of length n.

    Special handling for `int` dtype rounds floating point values first, if
    provided.
    """

    if dtype is not None and np.issubdtype(dtype, np.integer):
        val = np.round(val)

    if np.isscalar(val):
        return np.full(n, val, dtype=dtype)
    n_here = len(val)

    if n_here == 1:
        return np.full(n, val[0], dtype=dtype)
    elif n_here != n:
        raise ValueError(f"Length mismatch: len(val)={n_here}, but requested n={n}")
    # Cast to array
    return np.array(val, dtype=dtype)


def full_data(data, exclude=None):
    """
    Expands keyed data into np arrays, assuring that the lengths of all items are the same.

    Allows for some keys to be scalars or length 1, and fills them out with np.full.


    """

    full_data = {}
    scalars = {}
    for k, v in data.items():
        if np.isscalar(v):
            scalars[k] = v
        elif len(v) == 1:
            scalars[k] = v[0]
        else:
            # must be array
            full_data[k] = np.array(v)

    # Check for single particle
    if len(full_data) == 0:
        return {k: np.array([v]) for k, v in scalars.items()}

    # Array data should all have the same length
    nlist = [len(v) for _, v in full_data.items()]
    assert (
        len(set(nlist)) == 1
    ), f"arrays must have the same length. Found len: { {k: len(v) for k, v in full_data.items()} }"

    for k, v in scalars.items():
        full_data[k] = np.full(nlist[0], v)

    return full_data


def split_particles(particle_group, n_chunks=100, key="z"):
    """
    Splits a particle group into even chunks. Returns a list of particle groups.

    Useful for creating slice statistics.

    """

    # Sorting
    zlist = particle_group[key]
    iz = np.argsort(zlist)

    # Split particles into chunks
    plist = []
    for chunk in np.array_split(iz, n_chunks):
        # Prepare data
        data = {}
        for k in particle_group._settable_array_keys:
            data[k] = getattr(particle_group, k)[chunk]
        # These should be scalars
        data["species"] = particle_group.species

        # New object
        p = ParticleGroup(data=data)
        plist.append(p)

    return plist


def particle_parts(particle_group, x):
    """
    Gets parts of a ParticleGroup object. Returns a new ParticleGroup
    """
    data = {}
    for k in particle_group._settable_array_keys:
        data[k] = particle_group[k][x]

    for k in particle_group._settable_scalar_keys:
        data[k] = particle_group[k]

    return ParticleGroup(data=data)


def join_particle_groups(*particle_groups: ParticleGroup):
    """
    Join particle groups.

    This simply concatenates the internal particle arrays.

    Species must be the same
    """
    species = [pg["species"] for pg in particle_groups]
    # return species

    species0 = species[0]
    assert all(spe == species0 for spe in species), "species must be the same to join"

    # Optional records are kept only when every group carries them. `id` is
    # excepted: its getter assigns default ids to a group without them.
    keys = {key for pg in particle_groups for key in pg._settable_array_keys}
    dropped = [
        key
        for key in keys
        if key != "id" and any(key not in pg._data for pg in particle_groups)
    ]
    if dropped:
        warnings.warn(
            f"Dropping optional keys not present in every group: {dropped}",
            stacklevel=find_stacklevel(),
        )
    data = {}
    for key in keys:
        if key not in dropped:
            data[key] = np.hstack([pg[key] for pg in particle_groups])

    data["species"] = species0
    data["n_particle"] = np.sum([pg["n_particle"] for pg in particle_groups])

    return ParticleGroup(data=data)
