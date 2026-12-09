"""
Regression test suite for sonogram.py (Sonogram class).

The proprietary commonlib C extensions, psutil and loguru are stubbed in
conftest.py, which must be imported before this module so the stubs are in
sys.modules when sonogram.py is loaded.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import conftest  # noqa: F401  (installs stub modules into sys.modules)

_spec = importlib.util.spec_from_file_location(
    "sonogram", Path(__file__).parent / "DzpEBFz5-sonogram.py")
sonogram = importlib.util.module_from_spec(_spec)
sys.modules["sonogram"] = sonogram
_spec.loader.exec_module(sonogram)

Sonogram = sonogram.Sonogram

FS = 16000.0
N = 32768
TONE_HZ = 1000.0
FC = 1.0e6


class FakeSignal:
    """Minimal stand-in for the Signal class used by Sonogram."""

    def __init__(self, n=N, Fs=FS, fc=FC, BW=None):
        self.Fs = Fs
        self.fc = fc
        self.BW = BW if BW is not None else Fs
        rng = np.random.default_rng(42)
        t = np.arange(n) / Fs
        data = (np.exp(2j * np.pi * TONE_HZ * t)
                + 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)))
        self.data = data.astype(np.complex64)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]


def make_sonogram(n=N, **kwargs):
    s = Sonogram(FakeSignal(n=n), **kwargs)
    s.set_time_resolution(2)
    return s


@pytest.fixture
def sono():
    s = make_sonogram()
    yield s
    Sonogram._nb_cpus = None


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------

def test_invalid_load_policy_raises():
    with pytest.raises(ValueError, match="load_policy"):
        Sonogram(FakeSignal(), load_policy="bogus")


def test_too_short_signal_raises():
    with pytest.raises(ValueError, match="samples"):
        Sonogram(FakeSignal(n=100))


def test_cpu_count_none_fallback(monkeypatch):
    monkeypatch.setattr(sonogram.psutil, "cpu_count", lambda logical=True: None)
    monkeypatch.setattr(sonogram.os, "cpu_count", lambda: None)
    Sonogram._nb_cpus = None
    Sonogram(FakeSignal())
    assert Sonogram._nb_cpus == 2  # falls back to 4 cpus -> max(1, min(2, 2))
    Sonogram._nb_cpus = None


def test_cpu_count_none_uses_os_fallback(monkeypatch):
    monkeypatch.setattr(sonogram.psutil, "cpu_count", lambda logical=True: None)
    Sonogram._nb_cpus = None
    Sonogram(FakeSignal())
    nb = sonogram.os.cpu_count()
    assert Sonogram._nb_cpus == max(1, min(nb - 2, (nb + 4) // 4))
    Sonogram._nb_cpus = None


# ---------------------------------------------------------------------------
# Window handling
# ---------------------------------------------------------------------------

def test_set_window_type_rejects_unknown(sono):
    with pytest.raises(ValueError, match="window"):
        sono.set_window_type("bogus")


def test_set_window_type_invalidates_cached_window(sono):
    win_hanning, _ = sono.get_window()
    sono.get_psd(P=64)
    assert sono._current_psd is not None
    sono.set_window_type("kaiser")
    assert sono._current_segment_size is None
    assert sono._current_psd is None
    assert sono._Sonogram__psd is None
    win_kaiser, _ = sono.get_window()
    assert len(win_kaiser) == sono.segment_size
    assert not np.allclose(win_hanning, win_kaiser)


def test_all_window_types_have_exact_segment_length(sono):
    for index in range(len(sono.get_time_resolutions())):
        sono.set_time_resolution(index)
        for window_type in ("rect", "hanning", "kaiser"):
            sono.set_window_type(window_type)
            win, corr = sono.get_window()
            assert len(win) == sono.segment_size
            assert np.all(win >= 0.0)
            assert corr > 0.0


# ---------------------------------------------------------------------------
# Overlap / hop
# ---------------------------------------------------------------------------

def test_set_overlap_validates_range(sono):
    with pytest.raises(ValueError, match="overlap"):
        sono.set_overlap(1.0)
    with pytest.raises(ValueError, match="overlap"):
        sono.set_overlap(-0.1)


def test_set_overlap_changes_hop_and_invalidates(sono):
    sono.set_time_resolution(4)
    sono._full_setup()
    assert sono.offsets is not None
    default_hop = int(np.diff(sono.offsets)[0])
    assert default_hop == sono.segment_size // 2  # default overlap 0.5

    sono.set_overlap(0.25)
    assert sono.offsets is None  # cached offsets must be invalidated
    sono._full_setup()
    expected_hop = int(round(sono.segment_size * 0.75))
    assert np.all(np.diff(sono.offsets) == expected_hop)


# ---------------------------------------------------------------------------
# complete_sonogram / compute consistency (regression: offset mismatch)
# ---------------------------------------------------------------------------

def test_complete_sonogram_with_time_range_is_consistent(sono):
    # The stub c_sonogram_threaded raises IndexError if an offset reads past
    # the sliced signal; the old code computed offsets for the full signal
    # but sliced a shorter one -> out-of-bounds. This must now pass.
    sono.complete_sonogram(t_start=0.25, t_stop=0.75)
    assert sono.X.shape[0] == len(sono.offsets)
    assert np.all(np.isfinite(sono.X))
    assert abs(sono._current_sono['t_start'] - 0.25) < 1e-6
    # stop index is inclusive (int(t_stop*Fs) + 1), allow one sample
    assert abs(sono._current_sono['t_stop'] - 0.75) < 1.5 / sono.Fs


def test_full_setup_rejects_non_positive_P(sono):
    with pytest.raises(ValueError, match="P"):
        sono._full_setup(P=0)


def test_compute_rejects_unknown_mode(sono):
    sono._full_setup()
    with pytest.raises(ValueError, match="mode"):
        sono.compute(mode="bogus")


# ---------------------------------------------------------------------------
# Guard rails
# ---------------------------------------------------------------------------

def test_projections_require_computed_sonogram(sono):
    sono.get_psd(P=4)  # subset PSD -> sonogram not fully computed
    assert sono._current_sono is None
    with pytest.raises(RuntimeError, match="No sonogram"):
        sono.get_projections()
    sono.complete_sonogram()  # now it works
    t, f, Xt, Xf = sono.get_projections()
    assert Xt.shape == (len(t),)
    assert Xf.shape == (len(f),)


def test_get_psd_averaging_requires_resolution():
    s = Sonogram(FakeSignal())
    with pytest.raises(RuntimeError, match="set_time_resolution"):
        s.get_psd_averaging()
    s.set_time_resolution(0)
    assert s.get_psd_averaging() >= 1


def test_get_psd_values_at_requires_psd(sono):
    with pytest.raises(ValueError, match="No PSD"):
        sono.get_psd_values_at([TONE_HZ])
    sono.get_psd()
    vals = sono.get_psd_values_at([TONE_HZ], mode="linear")
    assert vals.shape == (1,)
    assert vals[0] > 0.0
    with pytest.raises(ValueError, match="mode"):
        sono.get_psd_values_at([TONE_HZ], mode="bogus")


def test_set_time_resolution_rejects_non_integer(sono):
    with pytest.raises(ValueError, match="integer"):
        sono.set_time_resolution(1.5)
    sono.set_time_resolution(2.0)
    assert sono.get_resolution_index() == 2


def test_get_psd_rejects_unknown_mode(sono):
    with pytest.raises(ValueError, match="mode"):
        sono.get_psd(mode="bogus")


def test_get_multiple_psd_rejects_unknown_mode(sono):
    with pytest.raises(ValueError, match="mode"):
        sono.get_multiple_psd(mode="bogus")


def test_get_multiple_psd_clipping_requires_ref(sono):
    with pytest.raises(ValueError, match="clipping_ref_dB"):
        sono.get_multiple_psd(clipping_lo_dB=-10.0)
    f, psd_list = sono.get_multiple_psd(
        clipping_ref_dB=0.0, clipping_lo_dB=-10.0, clipping_hi_dB=10.0)
    assert len(f) > 0
    assert len(psd_list) > 0


# ---------------------------------------------------------------------------
# get_percentiles must not depend on the linear flag (regression: double dB)
# ---------------------------------------------------------------------------

def test_percentiles_independent_of_linear_flag(sono):
    sono.get_psd(P=64)
    sono.get_sonogram()  # stabilize cached X / minmax / psd before comparing
    f1, P1, Xc1 = sono.get_percentiles()
    sono.set_linear(True)
    f2, P2, Xc2 = sono.get_percentiles()
    assert np.allclose(f1, f2)
    assert np.allclose(P1, P2)
    assert np.all(np.isfinite(Xc1))
    assert np.all(np.isfinite(Xc2))


# ---------------------------------------------------------------------------
# End-to-end behaviour
# ---------------------------------------------------------------------------

def test_end_to_end_psd_and_sonogram(sono):
    f, psd_lin = sono.get_psd(mode="linear")
    assert len(f) == len(psd_lin)
    peak_f = f[int(np.argmax(psd_lin))]
    assert abs(peak_f - TONE_HZ) <= 2 * sono.df

    t, f2, X_dB = sono.get_sonogram()
    assert X_dB.shape == (len(t), len(f2))
    assert np.all(np.isfinite(X_dB))

    # linear=True must override the default dB output
    _, _, X_lin = sono.get_sonogram(linear=True)
    assert np.allclose(10 * np.log10(X_lin), X_dB, rtol=1e-4, atol=1e-4)

    # dB projections must be finite (no log10(0) -> -inf)
    _, _, Xt, Xf = sono.get_projections()
    assert np.all(np.isfinite(Xt)) and np.all(np.isfinite(Xf))
    _, _, Xt2, Xf2, _ = sono.get_full_projections()
    assert np.all(np.isfinite(Xt2)) and np.all(np.isfinite(Xf2))
    _, _, Xt3 = sono.get_time_projection()
    assert np.all(np.isfinite(Xt3))
    _, ptd = sono.get_ptd()
    assert np.all(np.isfinite(ptd))
    _, psm = sono.get_psm(mode="dB")
    assert np.all(np.isfinite(psm))


def test_on_carrier_shifts_frequency_axis(sono):
    sono.set_on_carrier(True)
    assert sono.is_on_carrier()
    f, _ = sono.get_psd()
    assert abs(f[0] - (-FS / 2 + FC)) < 1e-3


def test_delete_data_guard(sono):
    sono.get_psd()
    sono.delete_data()
    assert sono.data_deleted
    with pytest.raises(RuntimeError, match="delete_data"):
        sono.set_time_resolution(1)
    with pytest.raises(RuntimeError, match="delete_data"):
        sono.get_sonogram()
    with pytest.raises(RuntimeError, match="delete_data"):
        sono.get_psd()


def test_destroy_releases_resources(sono):
    sono.get_psd()
    sono.get_sonogram()
    sono.destroy()
    assert sono.win is None
    assert sono.psd_offsets is None
    assert sono.sono_offsets is None
    assert sono.offsets is None
    assert sono.X is None
    assert sono.f is None and sono.t is None
