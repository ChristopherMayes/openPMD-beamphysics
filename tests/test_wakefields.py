"""
Tests for wakefield tabulation and IMPACT-Z interoperability.

The reference table `data/rfdata41.in` holds the first 10 rows of the IMPACT-Z
distribution file `examples/Example3/rfdata41.in`
(https://github.com/impact-lbl/IMPACT-Z, commit
18a3fc1d8ae3ef94ae4ce094b8681450410760b2). The rows are unmodified, so the fixture
exercises the Fortran-formatted columns that IMPACT-Z actually writes; only the
length was reduced, since the remaining rows add no coverage.
"""

import os
import pathlib

import numpy as np
import pytest

from beamphysics.interfaces.impact import (
    IMPACT_T_MAX_WAKEFIELD_ROWS,
    IMPACT_Z_MAX_WAKEFIELD_ROWS,
    create_impact_t_wakefield_data,
    create_impact_z_wakefield_rfdata,
    parse_impact_t_wakefield,
    parse_impact_z_wakefield,
    write_impact_t_wakefield,
    write_impact_z_wakefield,
)
from beamphysics.units import c_light
from beamphysics.wakefields import (
    ImpedanceWakefield,
    Pseudomode,
    PseudomodeWakefield,
    ResistiveWallPseudomode,
    ResistiveWallWakefield,
    TabularWakefield,
    WakefieldBase,
)
from beamphysics.wakefields.base import SAMPLES_PER_WAVELENGTH
from beamphysics.wakefields.tabular import BMAD_MAX_AUTOMATIC_ROWS

test_data = pathlib.Path(__file__).resolve().parent / "data"

MATERIAL = "copper-slac-pub-10707"
RADIUS = 2.5e-3


def test_custom_wake_causality():
    def causal_wake(position):
        assert np.all(position <= 0)
        return np.exp(position)

    model = ImpedanceWakefield(lambda k: 1 / (c_light * (1 - 1j * k)), causal_wake)
    assert model.wake(1.0) == 0.0
    assert type(model.wake(-1.0)) is float
    assert model.wake(0.0) == 1.0
    np.testing.assert_allclose(model.wake([-1.0, 0.0, 1.0]), [np.exp(-1), 1, 0])


@pytest.mark.parametrize("representation", ["pseudomode", "tabular", "impedance"])
def test_exponential_wake_signs(representation):
    scale = 1e-6
    amplitude = 100 * c_light / scale
    if representation == "pseudomode":
        mode = Pseudomode(A=amplitude, d=1 / scale, k=0, phi=np.pi / 2)
        model = PseudomodeWakefield([mode])
    elif representation == "tabular":
        grid = np.linspace(-25 * scale, 0, 10001)
        model = TabularWakefield(grid, amplitude * np.exp(grid / scale))
    else:
        model = ImpedanceWakefield(lambda k: 100 / (1 - 1j * k * scale))

    assert model.impedance(1 / scale) == pytest.approx(50 + 50j, rel=2e-6)
    charge = np.array([0.0, 1e-12, 0.0])
    potential = model.convolve_density(charge / scale, scale, include_self_kick=False)
    assert potential[0] > 0
    assert potential[2] == pytest.approx(0.0)
    positions = np.array([-scale, 0.0, scale])
    kicks = model.particle_kicks(positions, charge, include_self_kick=False)
    assert kicks[0] < 0
    assert kicks[2] == pytest.approx(0.0)


@pytest.fixture(scope="module")
def impedance_model() -> ResistiveWallWakefield:
    """Impedance-based resistive wall model for a copper pipe."""
    return ResistiveWallWakefield.from_material(MATERIAL, radius=RADIUS)


@pytest.fixture(scope="module")
def pseudomode_model() -> ResistiveWallPseudomode:
    """Pseudomode resistive wall model for the same copper pipe."""
    return ResistiveWallPseudomode.from_material(MATERIAL, radius=RADIUS)


@pytest.fixture(scope="module")
def uniform_table(pseudomode_model) -> TabularWakefield:
    """Small uniform table of the pseudomode model, ending at z = 0."""
    return pseudomode_model.to_tabular(zmax=1e-4, n=64)


@pytest.fixture(scope="module")
def pseudomode_table(pseudomode_model) -> TabularWakefield:
    """Pseudomode model tabulated at its default range and density."""
    return pseudomode_model.to_tabular()


# -----------------------------------------------------------------------------
# TabularWakefield.from_wakefield
# -----------------------------------------------------------------------------


def test_from_wakefield_reproduces_samples(pseudomode_model):
    """The table must agree with the source model exactly at the sample points."""
    zmax = 100 * pseudomode_model.s0
    table = TabularWakefield.from_wakefield(pseudomode_model, zmax=zmax, n=500)

    z = table.z_data
    assert z[0] == pytest.approx(-zmax)
    assert z[-1] == pytest.approx(0.0, abs=1e-18)
    assert np.all(np.diff(z) > 0)

    np.testing.assert_allclose(table.wake(z), pseudomode_model.wake(z), rtol=1e-12)


def test_from_wakefield_interpolates_between_samples(pseudomode_model):
    """Between the sample points the table must hold to interpolation accuracy."""
    zmax = 100 * pseudomode_model.s0
    table = TabularWakefield.from_wakefield(pseudomode_model, zmax=zmax, n=2000)

    # Offset from the sample points to exercise the cubic interpolant.
    z = -np.linspace(0.01 * zmax, 0.99 * zmax, 977)
    error = np.abs(table.wake(z) - pseudomode_model.wake(z))

    assert error.max() < 1e-6 * pseudomode_model.W0


def test_from_wakefield_avoids_transform_wraparound():
    """
    A wide range must not alias the tail of an impedance-based model.

    The array branch of ImpedanceWakefield.wake inverts the impedance on a finite
    grid. A trailing distance beyond that grid would wrap around and return the wake
    near the source particle instead of the decayed tail.
    """
    wakefield = ResistiveWallWakefield.from_material(
        "aluminum-alloy-6061-t6-20C", radius=10e-3
    )
    table = wakefield.to_tabular()

    assert np.abs(table.W_data[:100]).max() < 0.01 * wakefield.W0


def test_from_wakefield_avoids_the_mirrored_transform_tail(impedance_model):
    """
    A range just inside one transform period must not alias either.

    The cosine transform is even, so the second half of its period mirrors the first.
    """
    period = 2 * np.pi * (4096 - 1) / impedance_model.k_max
    zmax = 0.999 * period
    table = TabularWakefield.from_wakefield(impedance_model, zmax=zmax, n=2000)

    reference = impedance_model.wake(table.z_data, n_fft=1 << 16)
    error = np.abs(table.W_data - reference)

    assert error.max() < 1e-4 * impedance_model.W0


@pytest.mark.parametrize("zmax", [0.0, -1e-3])
def test_from_wakefield_rejects_nonpositive_zmax(pseudomode_model, zmax):
    with pytest.raises(ValueError, match="positive trailing distance"):
        TabularWakefield.from_wakefield(pseudomode_model, zmax=zmax)


def test_from_wakefield_rejects_too_few_points(pseudomode_model):
    with pytest.raises(ValueError, match="at least 4 points"):
        TabularWakefield.from_wakefield(pseudomode_model, zmax=1e-3, n=3)


# -----------------------------------------------------------------------------
# ResistiveWallWakefieldBase.to_tabular
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("geometry", ["round", "flat"])
@pytest.mark.parametrize(
    "cls", [ResistiveWallWakefield, ResistiveWallPseudomode], ids=lambda c: c.__name__
)
def test_to_tabular_agrees_with_parent_model(cls, geometry):
    """Both resistive wall models must tabulate to their own wake."""
    wakefield = cls.from_material(MATERIAL, radius=RADIUS, geometry=geometry)
    table = wakefield.to_tabular()

    zmax = -table.z_data[0]
    assert zmax == pytest.approx(wakefield.default_zmax)

    z = -np.linspace(0.01 * zmax, 0.99 * zmax, 401)
    error = np.abs(table.wake(z) - wakefield.wake(z))

    assert error.max() < 1e-4 * wakefield.W0


@pytest.mark.parametrize(
    "cls", [ResistiveWallWakefield, ResistiveWallPseudomode], ids=lambda c: c.__name__
)
def test_to_tabular_default_range_covers_the_decay(cls):
    """The default range must extend to where the wake has decayed."""
    wakefield = cls.from_material(MATERIAL, radius=RADIUS)
    table = wakefield.to_tabular()

    # Residual amplitude over the outermost tenth of the tabulated range.
    tail = table.W_data[: len(table.W_data) // 10]

    assert np.abs(tail).max() < 0.01 * wakefield.W0


def test_to_tabular_honors_explicit_range(pseudomode_model):
    table = pseudomode_model.to_tabular(zmax=1e-4, n=64)

    assert len(table.z_data) == 64
    assert table.z_data[0] == pytest.approx(-1e-4)


# -----------------------------------------------------------------------------
# default_zmax
# -----------------------------------------------------------------------------


def test_pseudomode_decay_length_is_the_slowest_mode():
    """The envelope of the sum decays no faster than its most weakly damped mode."""
    model = PseudomodeWakefield(
        [
            Pseudomode(A=1e15, d=1e4, k=1e5, phi=np.pi / 2),
            Pseudomode(A=5e14, d=2e4, k=2e5, phi=np.pi / 4),
        ]
    )

    assert model.decay_length == pytest.approx(1e-4)
    assert model.default_zmax == pytest.approx(1e-3)


def test_pseudomode_decay_length_rejects_an_undamped_mode():
    """An undamped mode has no finite range, so no default can be offered."""
    model = PseudomodeWakefield([Pseudomode(A=1e15, d=0.0, k=1e5, phi=0.0)])

    with pytest.raises(ValueError, match="positive decay rate"):
        model.decay_length


def test_pseudomode_default_zmax_leaves_a_negligible_tail(pseudomode_model):
    """Ten decay lengths leave exp(-10) of the envelope, about 5e-05 of W0."""
    zmax = pseudomode_model.default_zmax

    assert zmax == pytest.approx(10 / pseudomode_model.modes[0].d)
    assert abs(pseudomode_model.wake(-zmax)) < 1e-4 * pseudomode_model.W0


def test_impedance_model_default_zmax_is_a_multiple_of_s0(impedance_model):
    """The impedance model has no closed-form envelope, so the range follows s0."""
    assert impedance_model.default_zmax == pytest.approx(100 * impedance_model.s0)


def test_impedance_model_default_zmax_leaves_a_small_tail(impedance_model):
    """The |z|^(-3/2) tail of a round pipe is about 1e-04 of W0 at 100 * s0."""
    zmax = impedance_model.default_zmax
    z = -np.linspace(zmax, 2 * zmax, 101)
    W = impedance_model.wake(z, n_fft=1 << 17)

    assert np.abs(W).max() < 1.5e-4 * impedance_model.W0


def test_tabular_default_zmax_is_its_own_range(uniform_table):
    """A table can only be resampled over the range it covers."""
    assert uniform_table.default_zmax == pytest.approx(1e-4)


def test_default_zmax_is_not_offered_without_a_natural_range():
    """A model with no decay length must ask for zmax explicitly."""

    class _Featureless(WakefieldBase):
        def wake(self, z):
            return np.zeros_like(np.atleast_1d(z), dtype=float)

        def impedance(self, k):
            return np.zeros_like(np.atleast_1d(k), dtype=complex)

    with pytest.raises(NotImplementedError, match="Pass zmax explicitly"):
        TabularWakefield.from_wakefield(_Featureless())


# -----------------------------------------------------------------------------
# default_n_samples
# -----------------------------------------------------------------------------


def test_pseudomode_min_wavelength_is_the_fastest_mode():
    """The shortest period among the modes sets the sampling requirement."""
    model = PseudomodeWakefield(
        [
            Pseudomode(A=1e15, d=1e4, k=1e5, phi=np.pi / 2),
            Pseudomode(A=5e14, d=2e4, k=4e5, phi=np.pi / 4),
        ]
    )

    assert model.min_wavelength == pytest.approx(2 * np.pi / 4e5)


def test_pseudomode_min_wavelength_falls_back_to_the_decay_length():
    """A purely damped mode has no period, so its decay sets the scale."""
    model = PseudomodeWakefield([Pseudomode(A=1e15, d=1e4, k=0.0, phi=np.pi / 2)])

    assert model.min_wavelength == pytest.approx(1e-4)


def test_pseudomode_min_wavelength_follows_the_fastest_decay():
    """The most strongly damped mode sets the sampling, while the weakest sets the range."""
    model = PseudomodeWakefield(
        [
            Pseudomode(A=1e15, d=1e3, k=0.0, phi=np.pi / 2),
            Pseudomode(A=1e15, d=1e7, k=0.0, phi=np.pi / 2),
        ]
    )

    assert model.min_wavelength == pytest.approx(1e-7)
    assert model.decay_length == pytest.approx(1e-3)

    table = TabularWakefield.from_wakefield(model, zmax=1e-5)
    z = -np.geomspace(1e-9, 1e-5, 101)
    error = np.abs(table.wake(z) - model.wake(z))

    assert error.max() < 1e-4 * 1e15


def test_default_n_samples_is_at_least_four(impedance_model, uniform_table):
    """A range shorter than one sampling interval must still give a usable table."""
    assert impedance_model.default_n_samples(1e-7) == 4

    rfdata = create_impact_z_wakefield_rfdata(impedance_model, zmax=1e-7)
    assert rfdata.shape == (4, 4)

    assert uniform_table.default_n_samples(1e-7) == 4


def test_impedance_model_min_wavelength_follows_the_round_pipe_form(impedance_model):
    """The DC wake of a round pipe oscillates as cos(sqrt(3) z / s0)."""
    expected = 2 * np.pi * impedance_model.s0 / np.sqrt(3)

    assert impedance_model.min_wavelength == pytest.approx(expected)


def test_default_n_samples_scales_with_the_range(pseudomode_model):
    """Sampling density is fixed, so the count is proportional to the range."""
    zmax = pseudomode_model.default_zmax
    n = pseudomode_model.default_n_samples(zmax)

    assert n == pytest.approx(
        pseudomode_model.default_n_samples(2 * zmax) / 2, rel=0.01
    )
    assert n - 1 == pytest.approx(
        SAMPLES_PER_WAVELENGTH * zmax / pseudomode_model.min_wavelength, rel=0.01
    )


@pytest.mark.parametrize(
    "model_class", [ResistiveWallPseudomode, ResistiveWallWakefield]
)
def test_default_n_samples_resolves_the_wake_for_a_linear_consumer(model_class):
    """IMPACT-Z (from 2.7.9) interpolates the table linearly, so test that estimate."""
    model = model_class.from_material(MATERIAL, radius=RADIUS)
    zmax = model.default_zmax
    n = model.default_n_samples(zmax)

    coarse = TabularWakefield.from_wakefield(model, zmax=zmax, n=n)
    fine = TabularWakefield.from_wakefield(model, zmax=zmax, n=2 * n - 1)

    # Midpoints of the coarse grid, where linear interpolation is least accurate.
    z = fine.z_data[1::2]
    linear = np.interp(z, coarse.z_data, coarse.W_data)

    assert np.abs(linear - fine.W_data[1::2]).max() < 1e-3 * model.W0


def test_tabular_default_n_samples_preserves_its_own_spacing(uniform_table):
    """Resampling a table more finely than its data recovers only the interpolant."""
    assert uniform_table.default_n_samples(1e-4) == 64
    assert uniform_table.default_n_samples(5e-5) == 33


def test_default_n_samples_is_not_offered_without_a_length_scale():
    """A model with no oscillation or decay scale must ask for n explicitly."""

    class _Featureless(WakefieldBase):
        def wake(self, z):
            return np.zeros_like(np.atleast_1d(z), dtype=float)

        def impedance(self, k):
            return np.zeros_like(np.atleast_1d(k), dtype=complex)

    with pytest.raises(NotImplementedError, match="Pass n explicitly"):
        TabularWakefield.from_wakefield(_Featureless(), zmax=1e-4)


def test_impact_z_export_needs_no_range(pseudomode_model):
    """The pseudomode to table to IMPACT-Z chain runs without any chosen parameter."""
    rfdata = create_impact_z_wakefield_rfdata(pseudomode_model)
    zmax = pseudomode_model.default_zmax

    assert rfdata.shape == (pseudomode_model.default_n_samples(zmax), 4)
    assert len(rfdata) <= IMPACT_Z_MAX_WAKEFIELD_ROWS
    assert rfdata[-1, 0] == pytest.approx(zmax)

    table = TabularWakefield.from_impact_z(rfdata)
    z = -np.linspace(0, zmax, 401)
    error = np.abs(table.wake(z) - pseudomode_model.wake(z))

    assert error.max() < 1e-4 * pseudomode_model.W0


def test_impact_z_export_clamps_an_oversized_automatic_table(pseudomode_model):
    """A range too long to resolve is written at the limit, with a warning."""
    zmax = 100 * pseudomode_model.default_zmax

    with pytest.warns(UserWarning, match="under-resolved"):
        rfdata = create_impact_z_wakefield_rfdata(pseudomode_model, zmax=zmax)

    assert rfdata.shape == (IMPACT_Z_MAX_WAKEFIELD_ROWS, 4)


# -----------------------------------------------------------------------------
# IMPACT-Z reader and writer
# -----------------------------------------------------------------------------


def test_impact_z_round_trip(impedance_model, tmp_path):
    """Writing and re-reading must reproduce the wake to interpolation accuracy."""
    zmax = 100 * impedance_model.s0
    filename = tmp_path / "rfdata41.in"

    write_impact_z_wakefield(filename, impedance_model, zmax=zmax, n=2000)
    table = TabularWakefield.from_impact_z(filename)

    z = -np.linspace(0.01 * zmax, 0.99 * zmax, 1301)
    W_model = impedance_model.wake(z)
    error = np.abs(table.wake(z) - W_model)

    assert error.max() < 1e-4 * impedance_model.W0


def test_impact_z_writer_uses_the_impact_z_abscissa(impedance_model, tmp_path):
    """The file must ascend in s = -z from zero, with the wake sign unchanged."""
    zmax = 100 * impedance_model.s0
    filename = tmp_path / "rfdata41.in"

    write_impact_z_wakefield(filename, impedance_model, zmax=zmax, n=256)
    data = parse_impact_z_wakefield(filename)

    assert data["s"][0] == pytest.approx(0.0, abs=1e-18)
    assert data["s"][-1] == pytest.approx(zmax)
    assert np.all(np.diff(data["s"]) > 0)

    # A positive longitudinal wake is energy-losing in both conventions.
    assert data["Wz"][0] > 0
    assert data["Wz"][0] == pytest.approx(impedance_model.wake(np.array([0.0]))[0])

    assert np.all(data["Wx"] == 0)
    assert np.all(data["Wy"] == 0)


def test_impact_z_writer_transverse_columns(impedance_model, tmp_path):
    """Optional callables of z <= 0 fill the two dipole wake columns."""
    zmax = 100 * impedance_model.s0
    filename = tmp_path / "rfdata41.in"

    write_impact_z_wakefield(
        filename,
        impedance_model,
        zmax=zmax,
        n=128,
        wake_x=lambda z: 1e18 * z,
        wake_y=lambda z: np.full_like(z, 2.0),
    )
    data = parse_impact_z_wakefield(filename)

    np.testing.assert_allclose(data["Wx"], -1e18 * data["s"], rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(data["Wy"], 2.0, rtol=1e-12)


def test_impact_z_writer_rejects_too_many_rows(impedance_model, tmp_path):
    """A table longer than 5000 rows overruns the IMPACT-Z arrays."""
    with pytest.raises(ValueError, match="5000"):
        write_impact_z_wakefield(
            tmp_path / "rfdata41.in",
            impedance_model,
            zmax=100 * impedance_model.s0,
            n=IMPACT_Z_MAX_WAKEFIELD_ROWS + 1,
        )


def test_create_rfdata_matches_the_written_file(impedance_model, tmp_path):
    """The writer is a thin wrapper: the file must hold the array it is given."""
    zmax = 100 * impedance_model.s0
    filename = tmp_path / "rfdata41.in"

    rfdata = create_impact_z_wakefield_rfdata(impedance_model, zmax, n=512)
    write_impact_z_wakefield(filename, impedance_model, zmax=zmax, n=512)

    assert rfdata.shape == (512, 4)
    np.testing.assert_allclose(np.loadtxt(filename), rfdata, rtol=1e-15, atol=0)


def test_create_rfdata_rejects_too_many_rows(impedance_model):
    """The row limit belongs to the array builder, not to the file writer."""
    with pytest.raises(ValueError, match="5000"):
        create_impact_z_wakefield_rfdata(
            impedance_model,
            zmax=100 * impedance_model.s0,
            n=IMPACT_Z_MAX_WAKEFIELD_ROWS + 1,
        )


def test_parse_impact_z_wakefield_accepts_an_array(impedance_model, tmp_path):
    """A table held in memory must parse identically to the same table on disk."""
    zmax = 100 * impedance_model.s0
    filename = tmp_path / "rfdata41.in"

    rfdata = create_impact_z_wakefield_rfdata(impedance_model, zmax, n=256)
    write_impact_z_wakefield(filename, impedance_model, zmax=zmax, n=256)

    from_array = parse_impact_z_wakefield(rfdata)
    from_file = parse_impact_z_wakefield(filename)

    for key in ("s", "Wz", "Wx", "Wy"):
        np.testing.assert_allclose(from_array[key], from_file[key], rtol=1e-15, atol=0)


def test_from_impact_z_accepts_an_array(impedance_model, tmp_path):
    """An ImpactZInput file_data entry can be turned back into a wakefield model."""
    zmax = 100 * impedance_model.s0
    filename = tmp_path / "rfdata41.in"

    rfdata = create_impact_z_wakefield_rfdata(impedance_model, zmax, n=256)
    write_impact_z_wakefield(filename, impedance_model, zmax=zmax, n=256)

    from_array = TabularWakefield.from_impact_z(rfdata)
    from_file = TabularWakefield.from_impact_z(filename)

    z = -np.linspace(0.0, zmax, 401)
    np.testing.assert_allclose(from_array.wake(z), from_file.wake(z), rtol=1e-15)


def test_from_wakefield_rejects_range_beyond_a_source_table(impedance_model):
    """Resampling past the end of a table would return the fill value, not the wake."""
    zmax = 100 * impedance_model.s0
    table = TabularWakefield.from_wakefield(impedance_model, zmax=zmax, n=256)

    with pytest.raises(ValueError, match="zero"):
        TabularWakefield.from_wakefield(table, zmax=2 * zmax, n=256)

    with pytest.raises(ValueError, match="zero"):
        create_impact_z_wakefield_rfdata(table, zmax=2 * zmax, n=256)

    # The full range of the source table remains available.
    resampled = TabularWakefield.from_wakefield(table, zmax=zmax, n=128)
    assert resampled.z_data[0] == pytest.approx(-zmax)


def test_nonuniform_source_table_is_sampled_at_its_finest_spacing():
    """A fine feature in a non-uniform table must survive, or the export must warn."""
    z = np.r_[-np.geomspace(1e-3, 1e-8, 100), 0.0]
    source = TabularWakefield(z, np.exp(z / 1e-7))

    resampled = TabularWakefield.from_wakefield(source, zmax=1e-6)
    assert resampled.wake(-1e-7) == pytest.approx(source.wake(-1e-7), rel=1e-3)

    with pytest.warns(UserWarning, match="under-resolved"):
        create_impact_z_wakefield_rfdata(source)


@pytest.mark.parametrize(
    "z",
    [-np.linspace(0, 1e-3, 10), np.array([-3e-6, -2e-6, -2e-6, -1e-6, 0.0])],
    ids=["descending", "repeated"],
)
def test_tabular_rejects_a_non_increasing_grid(z):
    with pytest.raises(ValueError, match="strictly increasing"):
        TabularWakefield(z, np.ones_like(z))


def test_from_wakefield_rejects_a_source_table_short_of_the_origin():
    """A table that stops before z = 0 would export the fill value at the source."""
    table = TabularWakefield(np.linspace(-1e-3, -1e-6, 100), np.full(100, 1e15))

    with pytest.raises(ValueError, match="short of the source particle"):
        TabularWakefield.from_wakefield(table)

    with pytest.raises(ValueError, match="short of the source particle"):
        create_impact_z_wakefield_rfdata(table)


def test_parse_impact_z_wakefield_rejects_nonuniform_grid(tmp_path):
    """IMPACT-Z takes the step from the first two rows, so the grid must be uniform."""
    s = np.array([0.0, 1e-6, 3e-6, 6e-6, 1e-5])
    dat = np.column_stack([s, np.ones_like(s), np.zeros_like(s), np.zeros_like(s)])

    filename = tmp_path / "nonuniform.in"
    np.savetxt(filename, dat)

    with pytest.raises(ValueError, match="not uniformly spaced"):
        parse_impact_z_wakefield(filename)


def test_parse_impact_z_wakefield_rejects_wrong_column_count(tmp_path):
    filename = tmp_path / "three_columns.in"
    np.savetxt(filename, np.zeros((10, 3)))

    with pytest.raises(ValueError, match="4 columns"):
        parse_impact_z_wakefield(filename)


def test_parse_impact_z_wakefield_shifts_the_origin(tmp_path):
    """IMPACT-Z subtracts the first abscissa from the whole column on reading."""
    s = 5e-6 + np.arange(10) * 2e-6
    dat = np.column_stack([s, np.ones_like(s), np.zeros_like(s), np.zeros_like(s)])

    filename = tmp_path / "offset.in"
    np.savetxt(filename, dat)

    data = parse_impact_z_wakefield(filename)

    assert data["s"][0] == 0.0
    np.testing.assert_allclose(data["s"], s - s[0], rtol=1e-12, atol=0)


# -----------------------------------------------------------------------------
# IMPACT-T reader and writer
# -----------------------------------------------------------------------------


def test_impact_t_data_matches_the_impact_z_columns(pseudomode_model):
    """Both codes tabulate the same wake; IMPACT-T drops the position column."""
    zmax = 1e-4
    data, length = create_impact_t_wakefield_data(pseudomode_model, zmax=zmax, n=128)
    rfdata = create_impact_z_wakefield_rfdata(pseudomode_model, zmax=zmax, n=128)

    assert data.shape == (128, 3)
    assert length == pytest.approx(zmax)
    np.testing.assert_array_equal(data, rfdata[:, 1:])


def test_impact_t_round_trip(impedance_model, tmp_path):
    zmax = 100 * impedance_model.s0
    filename = tmp_path / "fort.41"

    length = write_impact_t_wakefield(
        filename, impedance_model, zmax=zmax, n=1000, wake_x=lambda z: 1e18 * z
    )
    data = parse_impact_t_wakefield(filename, length)
    table = TabularWakefield.from_impact_t(filename, length)

    np.testing.assert_allclose(data["s"][[0, -1]], [0.0, zmax], rtol=1e-15)
    np.testing.assert_allclose(data["Wx"], -1e18 * data["s"], rtol=1e-12, atol=1e-6)
    assert np.all(data["Wy"] == 0)

    z = -np.linspace(0.01 * zmax, 0.99 * zmax, 401)
    error = np.abs(table.wake(z) - impedance_model.wake(z))
    assert error.max() < 1e-4 * impedance_model.W0


def test_impact_t_rows_are_limited(pseudomode_model):
    with pytest.raises(ValueError, match="1000"):
        create_impact_t_wakefield_data(
            pseudomode_model, zmax=1e-4, n=IMPACT_T_MAX_WAKEFIELD_ROWS + 1
        )

    with pytest.warns(UserWarning, match="under-resolved"):
        data, _ = create_impact_t_wakefield_data(
            pseudomode_model, zmax=10 * pseudomode_model.default_zmax
        )
    assert len(data) == IMPACT_T_MAX_WAKEFIELD_ROWS


@pytest.mark.parametrize(
    "call",
    [
        create_impact_t_wakefield_data,
        lambda table: write_impact_t_wakefield(os.devnull, table),
        lambda table: table.to_impact_t(),
    ],
    ids=["function", "writer", "method"],
)
def test_row_limit_warning_points_at_the_caller(pseudomode_table, call):
    """The warning names the caller's line, whether a function or a method is used."""
    with pytest.warns(UserWarning, match="under-resolved") as record:
        call(pseudomode_table)

    assert record[0].filename == __file__


def test_parse_impact_t_wakefield_accepts_two_columns():
    """Before version 3.0 IMPACT-T applied one transverse column to both planes."""
    dat = np.column_stack([np.linspace(2, 1, 5), np.linspace(0, 4, 5)])

    data = parse_impact_t_wakefield(dat, length=4e-6)

    np.testing.assert_allclose(data["s"], [0, 1e-6, 2e-6, 3e-6, 4e-6])
    np.testing.assert_array_equal(data["Wx"], data["Wy"])


@pytest.mark.parametrize(
    "dat, length, match",
    [
        (np.zeros((10, 4)), 1e-4, "3 columns"),
        (np.zeros((IMPACT_T_MAX_WAKEFIELD_ROWS + 1, 3)), 1e-4, "1000"),
        (np.zeros((10, 3)), 0.0, "length must be positive"),
    ],
    ids=["columns", "rows", "length"],
)
def test_parse_impact_t_wakefield_rejects_invalid_tables(dat, length, match):
    with pytest.raises(ValueError, match=match):
        parse_impact_t_wakefield(dat, length)


def test_tabular_impact_methods_match_the_writers(uniform_table, tmp_path):
    """The methods are the module functions applied to the table itself."""
    table = uniform_table

    rfdata = table.to_impact_z(tmp_path / "rfdata41.in")
    write_impact_z_wakefield(tmp_path / "reference.in", table)
    np.testing.assert_array_equal(rfdata, create_impact_z_wakefield_rfdata(table))
    assert (tmp_path / "rfdata41.in").read_text() == (
        tmp_path / "reference.in"
    ).read_text()

    data, length = table.to_impact_t(tmp_path / "fort.41")
    reference_length = write_impact_t_wakefield(tmp_path / "fort.42", table)
    assert length == reference_length == pytest.approx(1e-4)
    np.testing.assert_array_equal(data, rfdata[:, 1:])
    assert (tmp_path / "fort.41").read_text() == (tmp_path / "fort.42").read_text()

    # A uniform table that already ends at z = 0 is written at its own samples.
    np.testing.assert_allclose(rfdata[::-1, 1], table.W_data, rtol=1e-12)


# -----------------------------------------------------------------------------
# Bmad z_long wake table
# -----------------------------------------------------------------------------


def _bmad_z_long_rows(s: str) -> np.ndarray:
    """Return the (z, w) rows of a z_long table written by TabularWakefield.to_bmad."""
    body = s.split("w = {", 1)[1].rsplit("}}}", 1)[0]
    rows = [line.rstrip(",").split() for line in body.splitlines() if line.strip()]
    return np.array(rows, dtype=float)


def test_to_bmad_writes_a_uniform_table_unchanged(uniform_table):
    s = uniform_table.to_bmad()

    assert s.startswith("{amp_scale = 1, z_scale = 1, scale_with_length = T,")
    rows = _bmad_z_long_rows(s)
    np.testing.assert_array_equal(rows[:, 0], uniform_table.z_data)
    np.testing.assert_array_equal(rows[:, 1], uniform_table.W_data)
    # Bmad requires a z = 0 row; a negative zero is written as zero.
    assert "-0.00000000000000000e+00" not in s


def test_to_bmad_resamples_a_nonuniform_table():
    """Bmad requires equal spacing and a z = 0 row."""
    z = np.r_[-np.geomspace(1e-4, 1e-7, 50), 0.0]
    table = TabularWakefield(z, np.exp(z / 1e-5))

    rows = _bmad_z_long_rows(table.to_bmad())

    assert rows[-1, 0] == 0.0
    np.testing.assert_allclose(np.diff(rows[:, 0]), rows[1, 0] - rows[0, 0], rtol=1e-9)
    np.testing.assert_allclose(rows[:, 1], table.wake(rows[:, 0]), rtol=1e-12)


def test_to_bmad_limits_the_resample_of_a_finely_spaced_table():
    """Logarithmic spacing near the origin must not produce millions of rows."""
    z = np.r_[-np.geomspace(1e-3, 1e-9, 200), 0.0]
    table = TabularWakefield(z, np.exp(z / 1e-4))
    assert table.default_n_samples(table.default_zmax) > BMAD_MAX_AUTOMATIC_ROWS

    with pytest.warns(UserWarning, match="finest spacing") as record:
        s = table.to_bmad()

    assert record[0].filename == __file__
    assert len(_bmad_z_long_rows(s)) == BMAD_MAX_AUTOMATIC_ROWS


def test_to_bmad_writes_parameters_and_file(uniform_table, tmp_path):
    filename = tmp_path / "wake.bmad"

    s = uniform_table.to_bmad(
        filename, amp_scale=2.5, z_scale=0.5, scale_with_length=False
    )

    assert s.startswith("{amp_scale = 2.5, z_scale = 0.5, scale_with_length = F,")
    assert filename.read_text() == s


def _tao_sr_z_long_table(table: TabularWakefield, digits: int = 8) -> np.ndarray:
    """Reproduce the array Tao returns for a z_long table written by to_bmad."""
    dz = table.z_data[1] - table.z_data[0]
    nn = len(table.z_data) - 1
    # Bmad extends the table symmetrically about z = 0, and Tao prints
    # z(i) = -z0 + (i-1)*dz with es18.8, that is with 8 digits after the point.
    z = -nn * dz + np.arange(2 * nn + 1) * dz
    W = np.concatenate([table.W_data, np.zeros(nn)])
    rows = np.array(
        [[float(f"{a:.{digits}e}"), float(f"{b:.{digits}e}")] for a, b in zip(z, W)]
    )
    # Tao prints a rounding residue at z = 0, which NumPy computes exactly.
    rows[nn, 0] = 1.5e-20
    return rows


@pytest.fixture(scope="module")
def bmad_rows(pseudomode_table) -> tuple[TabularWakefield, np.ndarray]:
    return pseudomode_table, _tao_sr_z_long_table(pseudomode_table)


def test_from_bmad_recovers_the_table(bmad_rows):
    table, rows = bmad_rows
    result = TabularWakefield.from_bmad(rows)

    assert len(result.z_data) == len(table.z_data)
    assert result.z_data[-1] == 0
    np.testing.assert_allclose(
        np.diff(result.z_data), table.z_data[1] - table.z_data[0]
    )
    np.testing.assert_allclose(result.W_data, table.W_data, rtol=1e-8)


@pytest.mark.parametrize("digits", [6, 8, 15])
def test_from_bmad_does_not_depend_on_the_print_precision(pseudomode_table, digits):
    """Tao prints es18.8 today; coarser or finer output must be read the same way."""
    table = pseudomode_table
    result = TabularWakefield.from_bmad(_tao_sr_z_long_table(table, digits))

    assert len(result.z_data) == len(table.z_data)
    assert result.z_data[-1] == 0
    np.testing.assert_allclose(result.W_data, table.W_data, rtol=10.0**-digits)


def test_from_bmad_table_is_written_back_unchanged(bmad_rows, recwarn):
    """The rebuilt grid ends at exactly zero, so to_bmad does not resample."""
    result = TabularWakefield.from_bmad(bmad_rows[1])

    rows = _bmad_z_long_rows(result.to_bmad())

    assert len(recwarn) == 0
    np.testing.assert_array_equal(rows[:, 0], result.z_data)


def test_from_bmad_applies_the_scale_factors(bmad_rows):
    """Bmad applies amp_scale * W_table(z_scale * z)."""
    _, rows = bmad_rows
    plain = TabularWakefield.from_bmad(rows)
    scaled = TabularWakefield.from_bmad(rows, amp_scale=2, z_scale=0.5)

    np.testing.assert_allclose(scaled.W_data, 2 * plain.W_data)
    np.testing.assert_allclose(scaled.z_data, 2 * plain.z_data)


def test_from_bmad_rejects_a_wake_ahead_of_the_source(bmad_rows):
    rows = bmad_rows[1].copy()
    rows[-1, 1] = 1e12

    with pytest.raises(ValueError, match="ahead of the source"):
        TabularWakefield.from_bmad(rows)


def test_from_bmad_rejects_a_nonuniform_grid(bmad_rows):
    rows = bmad_rows[1].copy()
    rows[10, 0] += 0.3 * (rows[1, 0] - rows[0, 0])

    with pytest.raises(ValueError, match="uniformly spaced"):
        TabularWakefield.from_bmad(rows)


def test_from_bmad_rejects_a_table_without_the_origin():
    rows = np.column_stack([-np.linspace(1e-4, 1e-6, 50), np.ones(50)])

    with pytest.raises(ValueError, match="no row at z = 0"):
        TabularWakefield.from_bmad(rows)


def test_from_bmad_explains_an_empty_table():
    """Tao returns an empty array for an element whose wake has no z_long table."""
    with pytest.raises(ValueError, match="no z_long wake"):
        TabularWakefield.from_bmad(np.empty((0,)))


@pytest.mark.parametrize("z_scale", [0.0, -1.0])
def test_from_bmad_rejects_a_nonpositive_z_scale(bmad_rows, z_scale):
    with pytest.raises(ValueError, match="z_scale must be positive"):
        TabularWakefield.from_bmad(bmad_rows[1], z_scale=z_scale)


# -----------------------------------------------------------------------------
# IMPACT-Z reference table
# -----------------------------------------------------------------------------


def test_reference_table_is_a_decaying_wake():
    """The IMPACT-Z Example3 table is a monotonically decaying longitudinal wake."""
    data = parse_impact_z_wakefield(test_data / "rfdata41.in")

    assert len(data["s"]) <= IMPACT_Z_MAX_WAKEFIELD_ROWS
    assert data["s"][1] - data["s"][0] == pytest.approx(2e-6)
    assert data["Wz"][0] > 0
    assert np.all(np.diff(data["Wz"]) < 0)
    assert np.all(data["Wx"] == 0)
    assert np.all(data["Wy"] == 0)


def test_reference_table_as_tabular_wakefield():
    """Reading the reference table gives a causal wake in the z <= 0 convention."""
    table = TabularWakefield.from_impact_z(test_data / "rfdata41.in")

    data = parse_impact_z_wakefield(test_data / "rfdata41.in")

    assert table.z_data[-1] == pytest.approx(0.0, abs=1e-18)
    assert table.z_data[0] == pytest.approx(-data["s"][-1])

    # The wake is largest at the source particle and falls off behind it.
    assert table.wake(0.0) == pytest.approx(data["Wz"][0])
    smax = data["s"][-1]
    assert table.wake(-smax) < table.wake(-smax / 2) < table.wake(0.0)

    assert table.wake(1e-6) == 0.0
