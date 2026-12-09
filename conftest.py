"""
Test harness for sonogram.py.

sonogram.py depends on the proprietary `commonlib` C extensions plus `psutil`
and `loguru`, none of which are available outside the production environment.
This conftest injects lightweight pure-numpy stub modules into sys.modules
BEFORE sonogram is imported, so the Python logic of the Sonogram class can be
tested in isolation.

The stub for c_sonogram_threaded deliberately raises IndexError when an
offset would read past the end of the signal buffer: this turns the former
silent out-of-bounds read (offsets computed for a different time range than
the one sliced in compute()) into a hard test failure.
"""
import sys
import types

import numpy as np


def _make_module(name, parent=None, attr=None):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    if parent is not None:
        setattr(sys.modules[parent], attr, mod)
    return mod


def _install_commonlib_stubs():
    _make_module("commonlib")
    _make_module("commonlib.dsp", "commonlib", "dsp")
    _make_module("commonlib.probability", "commonlib", "probability")
    _make_module("commonlib.spectrum", "commonlib", "spectrum")
    _make_module("commonlib.ngmath", "commonlib", "ngmath")
    _make_module("commonlib.ngmath.interpolation", "commonlib.ngmath", "interpolation")

    c_power = _make_module("commonlib.dsp.c_power", "commonlib.dsp", "c_power")

    def c_linear_to_dB(X):
        return 10.0 * np.log10(np.asarray(X, dtype=np.float64))

    c_power.c_linear_to_dB = c_linear_to_dB

    context_utils = _make_module("commonlib.dsp.context_utils", "commonlib.dsp", "context_utils")
    context_utils.get_number_of_samples_to_load = lambda s, verbose=False: len(s)

    c_extrema = _make_module("commonlib.ngmath.c_extrema", "commonlib.ngmath", "c_extrema")
    c_extrema.c_fclip = lambda x, lo, hi: np.clip(x, lo, hi)

    c_funcs = _make_module("commonlib.ngmath.c_funcs", "commonlib.ngmath", "c_funcs")

    def c_quick_hanning(n):
        if n <= 1:
            return np.ones(n, dtype=np.float32)
        return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / (n - 1))).astype(np.float32)

    c_funcs.c_quick_hanning = c_quick_hanning

    c_integers = _make_module("commonlib.ngmath.c_integers", "commonlib.ngmath", "c_integers")

    def c_nearestpow2(n):
        n = int(n)
        return 1 if n <= 1 else 1 << (n - 1).bit_length()

    c_integers.c_nearestpow2 = c_nearestpow2

    resamplers = _make_module(
        "commonlib.ngmath.interpolation.resamplers",
        "commonlib.ngmath.interpolation", "resamplers")

    def ptp_downsampler(f, psd_list, nb_pixels=2048):
        f = np.asarray(f)
        if len(f) <= nb_pixels:
            return f, psd_list
        edges = np.linspace(0, len(f), nb_pixels + 1).astype(int)
        f_new = np.array([f[edges[i]:edges[i + 1]].mean() for i in range(nb_pixels)])
        new_list = []
        for psd in psd_list:
            psd = np.asarray(psd)
            new_list.append(
                np.array([psd[edges[i]:edges[i + 1]].max() for i in range(nb_pixels)]))
        return f_new, new_list

    resamplers.ptp_downsampler = ptp_downsampler

    prob_tools = _make_module(
        "commonlib.probability.probability_tools", "commonlib.probability", "probability_tools")
    prob_tools.percentile = lambda a, q: float(np.percentile(a, q * 100.0))

    c_spectrum = _make_module("commonlib.spectrum.c_spectrum", "commonlib.spectrum", "c_spectrum")
    c_spectrum.c_adjust_segment_size = lambda min_segment_size, Fs: 0

    def c_sonogram_threaded(x, win, offsets, win_correction, X, psd, minmax,
                            accumulate, nb_threads):
        x = np.asarray(x)
        win = np.asarray(win)
        M = len(win)
        D = M // 2  # tests use the default 0.5 overlap
        n_rows = (len(x) - M) // D + 1
        N = X.size // n_rows
        Xr = X.reshape(n_rows, N)
        offsets = np.asarray(offsets)
        if len(offsets) == 0:
            minmax.append(0.0)
            minmax.append(0.0)
            return
        acc = np.zeros(N, dtype=np.float64)
        lo, hi = np.inf, -np.inf
        for off in offsets:
            off = int(off)
            if off + M > len(x):
                raise IndexError(
                    f"offset {off} + segment {M} exceeds signal length {len(x)}")
            seg = x[off:off + M] * win
            spec = np.fft.fft(seg, N)
            # sonogram.py builds f as Fs/N*arange(N) - Fs/2, i.e. it expects
            # an fftshifted spectrum
            p = np.fft.fftshift(np.abs(spec) ** 2) * win_correction
            Xr[off // D, :] = p.astype(np.float32)
            acc += p
            lo = min(lo, float(p.min()))
            hi = max(hi, float(p.max()))
        if accumulate:
            psd[:] = (acc / len(offsets)).astype(np.float32)
        minmax.append(lo)
        minmax.append(hi)

    c_spectrum.c_sonogram_threaded = c_sonogram_threaded

    def c_percentiles_threaded(X, N, X_min_dB, scaler, diffusive):
        X = np.asarray(X)
        N = int(N)
        bins = np.clip(((X - X_min_dB) * scaler).astype(int), 0, N - 1)
        out = np.zeros((N, X.shape[1]), dtype=np.int32)
        for col in range(X.shape[1]):
            np.add.at(out[:, col], bins[:, col], 1)
        return out

    c_spectrum.c_percentiles_threaded = c_percentiles_threaded


def _install_psutil_stub():
    try:
        import psutil  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    mod = _make_module("psutil")
    mod.cpu_count = lambda logical=True: 8


def _install_loguru_stub():
    try:
        import loguru  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    mod = _make_module("loguru")

    class _Logger:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    mod.logger = _Logger()


_install_commonlib_stubs()
_install_psutil_stub()
_install_loguru_stub()
