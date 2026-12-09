"""
Author    : Christophe Grimault
Date      : 2008-01-29
Version   : $Id: sonogram.py 22675 2022-02-04 16:49:29Z grimault $

Copyright (c)   Novagrid   2008

This software is proprietary software; you can not redistribute
it and/or modify it without permission of the author or of the
above named company.
You should have received a license along with this software.
"""
import math
import os
from gettext import gettext as _

import psutil
from loguru import logger
from numpy import (
    absolute,
    arange,
    argsort,
    around,
    array,
    empty,
    float32,
    inf,
    kaiser,
    log10,
    mean,
    median,
    ones,
    reshape,
    zeros,
)

from commonlib.dsp.c_power import c_linear_to_dB
from commonlib.dsp.context_utils import get_number_of_samples_to_load
from commonlib.ngmath.c_extrema import c_fclip
from commonlib.ngmath.c_funcs import c_quick_hanning
from commonlib.ngmath.c_integers import c_nearestpow2
from commonlib.ngmath.interpolation.resamplers import ptp_downsampler
from commonlib.probability.probability_tools import percentile
from commonlib.spectrum.c_spectrum import (
    c_adjust_segment_size,
    c_percentiles_threaded,
    c_sonogram_threaded,
)


class Sonogram:
    """
    This class is used by the sonogram widget. It computes a time x frequency
    representation of a Signal instance s. It offers the possibility to pro-
    ject the representation on the frequency and time axis, and to do some
    clipping that sometimes enhances some details.
    """
    # Class parameters
    __min_fft_size = 64
    __max_fft_size = 262144 * 2
    __min_segment_size = 64
    __min_nb_segments = 3
    __max_psd_dyn_dB = 100.0
    __padding = 2
    __overlap = 0.5
    _nb_cpus = None

    def __init__(self, s, load_policy='context', debug=False, verbose=False, extend_resolutions=False):
        """
        Constructor for a Sonogram instance. Compute the waterfall PSD of signal s
        with specified resolution and store it as an internal and private object
        along with frequency vector, time vector, etc ... a reference on s is
        also kept.

        Inputs :
            s          Signal    a Signal instance
        """
        super().__init__()
        
        # If the number of threads used is not set, then do it below
        if self._nb_cpus is None:
            nb = psutil.cpu_count(logical=False) or os.cpu_count() or 4
            Sonogram.set_nb_cpus(max(1, min(nb - 2, (nb + 4) // 4)))
        
        if len(s) < self.__min_segment_size * self.__min_nb_segments:
            raise ValueError(f"Signal s should have more than "
                             f"{self.__min_segment_size * self.__min_nb_segments:d} samples")
        
        if load_policy == 'context':
            Ns = get_number_of_samples_to_load(s, verbose=debug)
            self.__S = s[:Ns]
        elif load_policy == 'whole':
            self.__S = s[:]
        else:
            raise ValueError(f"Unknown load_policy {load_policy!r}, "
                             f"expected 'context' or 'whole'")
        
        self.Ns = len(self.__S)
        
        self.Fs = s.Fs
        self.Ts = 1.0 / self.Fs
        self.fc = s.fc
        self.BW = s.BW

        self.__linear = False
        self.__on_carrier = False
        self.__window_type = "hanning"
        
        # [ Adjust to series : 10, 16, 25, 40, 66.67, 100, 160, ...]
        # First section is to find the segment_size that matches a duration
        # that is a perfect decile and the smallest one (ex : 0.001, 0.1, 1.0)
        d = c_adjust_segment_size(self.__min_segment_size, self.Fs)
        self.__min_segment_size += d
        
        min_segment_size_lo = (self.__min_segment_size // 8) * 8  # Ensure mem alignment
        min_segment_size_hi = min_segment_size_lo + 8
        
        if self.__min_segment_size - min_segment_size_lo < 4:
            self.__min_segment_size = min_segment_size_lo
        else:
            self.__min_segment_size = min_segment_size_hi
        
        # Compute available time resolution
        self.__segment_sizes = [self.__min_segment_size, ]
        if extend_resolutions:
            multipliers = [1.3, 1.28125, 1.3, 1.33333, 1.25]
        else:
            multipliers = [1.6, 1.5625, 1.6, 5. / 3., 1.5]

        p = 0
        while True:
            previous_segment_size = self.__segment_sizes[-1]
            next_segment_size = int(
                    previous_segment_size * multipliers[p % len(multipliers)]) // 4 * 4  # Ensure mem alignment
            
            next_segment_size_lo = (next_segment_size // 8) * 8  # Ensure mem alignment
            next_segment_size_hi = next_segment_size_lo + 8
            
            if next_segment_size - next_segment_size_lo < 4:
                next_segment_size = next_segment_size_lo
            else:
                next_segment_size = next_segment_size_hi
            
            # With the 2 lines below, we try to match, not a power of 2
            # but an integer multiple of a smaller power of two :
            # Example : 1225 will be set to 1216 which is 64 * 19 and still very close...
            k2 = c_nearestpow2(next_segment_size) // 32
            next_segment_size = round(next_segment_size / k2) * k2
            
            next_fft_size = c_nearestpow2(int((self.__padding - 0.2) * next_segment_size))
            if next_segment_size > self.Ns // self.__min_nb_segments:
                break
            if next_fft_size > self.__max_fft_size:
                break
            self.__segment_sizes.append(next_segment_size)
            p += 1
        
        self.__time_resolutions = array(self.__segment_sizes, dtype=float32) / self.Fs
        self.__frequency_resolutions = 1.0 / (self.__padding * self.__time_resolutions)
        # for (tr, fr) in zip(self.__time_resolutions, self.__frequency_resolutions):
        #     print(tr, fr)
        
        # Shows that nothing is selected and computed yet
        self.__index = None
        self.X = None
        self.__psd = None
        self.__mean_psd = None
        self._current_sono = None
        self._current_psd = None
        self._current_segment_size = None
        self.__debug = debug
        self.__verbose = verbose
        self.offsets = None
        
        self.data_deleted = False
        
        self.Nr = 0
        self.Tr = 0.0
    
    def destroy(self):
        self.__S = None
        
        self.__time_resolutions = None
        self.__frequency_resolutions = None
        self.__index = None
        self.X = None
        self.__psd = None
        self.__mean_psd = None
        self._current_sono = None
        self._current_psd = None
        self._current_segment_size = None
        self.offsets = None
        self.win = None
        self.win_correction = None
        self.psd_offsets = None
        self.sono_offsets = None
        self.dt = self.df = None
        self._Xmin = self._Xmax = None
        self.f, self.t = None, None
    
    def delete_data(self):
        """
        This call must be used with caution as the sonogram will lose the initial array
        of data and then, it cannot be recomputed with other resolutions, etc...
        """
        del self.__S
        del self.X
        self.data_deleted = True
    
    def set_window_type(self, window_type="hanning"):
        """
        Select the window that is applied in the time domain,
        to all signal segments before taking the FFT, and build
        the power spectral density.
        """
        if window_type not in ("rect", "hanning", "kaiser"):
            raise ValueError("Unknown window name")
        if window_type != self.__window_type:
            self.__window_type = window_type
            # Invalidate the cached window and every result computed with the old one
            self._current_segment_size = None
            self._current_sono = None
            self._current_psd = None
            self.__psd = None
    
    def data_changed(self, s=None):
        """
        This call indicates that the data storage self.__S, that is the array of samples
        passed to __init__ has changed. Therefore, this will force to recompute the PSD
        or the sonogram, on the next call get_psd() or get_sonogram().
        """
        self._current_sono, self.X = None, None
        self._current_psd, self.__psd = None, None
        self.offsets = None
        if s is not None:
            self.__S = s[:get_number_of_samples_to_load(s)]
            self.Ns = len(self.__S)

    @classmethod
    def set_nb_cpus(cls, nb_cpus=1):
        """
        Set the number of threads processes used to compute the PSD and the sonogram
        """
        cls._nb_cpus = nb_cpus
    
    def set_overlap(self, overlap=0.5):
        """
        Set the overlapping factor, between consecutive segments of the STFT.
        """
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        if overlap != self.__overlap:
            self.__overlap = overlap
            # Segment offsets and computed results depend on the overlap
            self.offsets = None
            self._current_sono = None
            self._current_psd = None
            self.__psd = None
    
    def set_linear(self, flag=True):
        self.__linear = flag
    
    def set_on_carrier(self, flag=True):
        """
        If this flag is True, the frequencies returned are 'on carrier' which
        means that the carrier frequency of the record is added to the baseband
        frequencies.
        WARNING : In this mode, the frequency values passed as arguments of the methods
        must be in 'on carrier' if this flag is true, baseband otherwise !
        """
        self.__on_carrier = flag
    
    def is_on_carrier(self):
        return self.__on_carrier
    
    def get_resolution_index(self):
        """
        Returns the internal value for the resolution index
        """
        return self.__index
    
    def get_time_resolutions(self):
        """
        The Sonogram is *time driven* and the time resolutions are fixed
        for the given Signal s. This method returns a list of available
        time resolutions.
        """
        return self.__time_resolutions
    
    def set_time_resolution(self, index=None):
        """
        The choice of a time resolution among the proposed resolutions (see
        method just above) is specified here, by giving the corresponding index
        in the list.
        Inputs:
            index    int    Index in the list returned by get_time_resolutions()
        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        if index is None:
            index = len(self.__time_resolutions) // 2
        if isinstance(index, float) and not index.is_integer():
            raise ValueError("index must be an integer")
        index = int(index)

        # First make sure index is within valid range
        index = max(0, (min(index, len(self.__time_resolutions) - 1)))
        
        # Then select resolution...
        self.__index = index
        self.__time_resolution = self.__time_resolutions[index]
        self.__frequency_resolution = self.__frequency_resolutions[index]
        # The 5/4 factor compensates the hanning window that acts
        # like if the duration is reduced compared to rect window.
        self.segment_size = self.__segment_sizes[index]
        self.segment_duration = self.segment_size / self.Fs
        self.fft_size = c_nearestpow2(int((self.__padding - 0.2) * self.segment_size))
    
    def get_time_resolution(self):
        """
        Retrieve current time resolution
        """
        return self.__time_resolution
    
    def get_frequency_resolutions(self):
        """
        This method returns a list of available frequency resolutions.
        """
        return self.__frequency_resolutions
    
    def set_frequency_resolution(self, index: int):
        """
        The choice of a frequency resolution among the proposed resolutions (see
        method just above) is specified here, by giving the corresponding index
        in the list.
        Inputs:
            index    int    Index in the list returned by get_frequency_resolutions()
        """
        self.set_time_resolution(index)
    
    def set_frequency_resolution_close_to(self, expected_resolution: float):
        """
        Set the resolution to a value just better than the specified value

        Inputs:
            expected_resolution    float    Minimum resolution that is expected (Hz)
        """
        # Keep current resolution if None is specified
        if expected_resolution is None:
            return
        
        # Find resolution that is just better than resolution expected
        index = 0
        for index, resolution in enumerate(self.__frequency_resolutions):
            if resolution < expected_resolution:
                break
        
        if index == 0:
            self.set_frequency_resolution(index)
        else:
            lo_res = self.__frequency_resolutions[index]
            hi_res = self.__frequency_resolutions[index - 1]
            th_res = (lo_res*hi_res*hi_res) ** 0.333  # not geometric center but one (2/3) that favors lo res
            if expected_resolution > th_res:
                # Geometrically, we are closer to hi_res
                self.set_frequency_resolution(index - 1)
            else:
                # Geometrically, we are closer to lo_res
                self.set_frequency_resolution(index)
    
    def get_frequency_resolution(self):
        """
        Retrieve current frequency resolution
        """
        return self.__frequency_resolution
    
    def get_psd_averaging(self, t_start=None, t_stop=None):
        if getattr(self, "segment_size", None) is None:
            raise RuntimeError("No resolution selected -> call set_time_resolution() first")

        t_start = 0.0 if t_start is None else t_start
        
        if t_stop is None:
            t_stop = (self.Ns - 1) / self.Fs
        else:
            t_stop = min((self.Ns - 1) / self.Fs, t_stop)
        
        start_index = int(t_start * self.Fs)
        stop_index = int(t_stop * self.Fs) + 1
        data_segment_length = stop_index - start_index  # size of vector where TF is computed
        P = (data_segment_length - self.segment_size) // self._get_hop() + 1
        
        return P
    
    def get_window(self):
        """
        Avoids computing the same window if the size remains the same,
        for example between the calls to get_psd() and get_sonogram().
        """
        if self._current_segment_size != self.segment_size:
            if self.__window_type == "rect":
                self.win = ones(self.segment_size, float32)
                self.win_correction = 1.0 / self.segment_size
            elif self.__window_type == "kaiser":
                self.win = kaiser(self.segment_size, 4.5).astype(float32)
                # Kaiser vs rectangle and normalize FFT output
                self.win_correction = 2.0546 / self.segment_size
            else:
                self.win = c_quick_hanning(self.segment_size)
                # Hanning vs rectangle and normalize FFT output
                self.win_correction = 2.6669 / self.segment_size
            
            # True density estimate in dBm/Hz implies dividing by Fs and x 1000
            self.win_correction *= 1000 / self.Fs
            self._current_segment_size = self.segment_size
        
        return self.win, self.win_correction
    
    def _get_hop(self):
        """Distance in samples between two consecutive segments of the STFT"""
        return max(1, int(round(self.segment_size * (1.0 - self.__overlap))))

    def _full_setup(self, P=None, t_start=None, t_stop=None):
        if P is not None and P < 1:
            raise ValueError("P must be a positive integer")

        t_start = 0.0 if t_start is None else t_start
        t_stop = (self.Ns - 1) / self.Fs if t_stop is None else min((self.Ns - 1) / self.Fs, t_stop)
        
        start_index = int(t_start * self.Fs)
        stop_index = min(self.Ns, int(t_stop * self.Fs) + 1)
        data_segment_length = stop_index - start_index  # size of vector where TF is computed
        # c_t_start, c_t_stop = start_index / self.Fs, stop_index / self.Fs
        
        if data_segment_length < 2 * self.segment_size:
            raise ValueError(_("Time selection is too small"))
        
        D = self._get_hop()
        offsets = arange(0, data_segment_length, D, dtype='int32')
        self.offsets = offsets[offsets + self.segment_size <= data_segment_length]
        
        P = len(self.offsets) if P is None else P
        
        if len(self.offsets) <= P:
            # All the offsets are needed to compute a PSD with P FFTs to average
            self.psd_offsets = self.offsets.copy()
            self.sono_offsets = None
            self.P_max_reached = True  # To avoid recomputing the PSD from get_psd() call
        else:
            if len(self.offsets) // P < 1.3:
                # Most of the offsets are needed to compute a PSD with P FFTs to average
                # so we prefer to compute all offsets, then the full sonogram will be ready
                self.psd_offsets = self.offsets.copy()
                self.sono_offsets = None
            else:
                # Only compute the specified number FFT by choosing a subset of P offsets
                misalign = absolute(around(self.offsets / (data_segment_length / P))
                                    - self.offsets / (data_segment_length / P))
                all_ids = argsort(misalign)
                psd_ids = all_ids[:P]
                self.psd_offsets = self.offsets[psd_ids]
                self.psd_offsets.sort()
                sono_ids = all_ids[P:]
                self.sono_offsets = self.offsets[sono_ids]
                self.sono_offsets.sort()
            self.P_max_reached = False
        
        self.X = empty(len(self.offsets) * self.fft_size, float32)
        self.__psd = empty(self.fft_size, float32)
        self.psd_offsets_ratio = len(self.psd_offsets) / len(self.offsets)
    
    def compute(self, t_start=None, t_stop=None, mode="psd"):
        """
        Update the internal time x frequency representation of self.s according to the
        current resolution settings, inside the specified time limits.

        Inputs :
            - t_start   float    low time bound. If none, start with first sample [s]
            - t_stop    float    high time bound. If none, stop with last sample [s]
            - mode      str      'psd' to compute only the averaged PSD, 'sonogram'
                                 to compute the full time x frequency representation
        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        if mode not in ("psd", "sonogram"):
            raise ValueError(f"Unknown mode {mode!r}, expected 'psd' or 'sonogram'")
        
        t_start = 0.0 if t_start is None else t_start
        t_stop = (self.Ns - 1) / self.Fs if t_stop is None else min((self.Ns - 1) / self.Fs, t_stop)

        start_index = max(0, int(t_start * self.Fs))
        stop_index = min(self.Ns, int(t_stop * self.Fs) + 1)
        # print("compute : ", t_start, t_stop, start_index, stop_index, self.Ns)
        
        c_t_start, c_t_stop = start_index / self.Fs, stop_index / self.Fs
        
        win, win_correction = self.get_window()
        x = self.__S[start_index:stop_index]
        if x.dtype != 'complex64':
            x = x.astype('complex64')
        
        minmax = []
        nb_threads = max(1, min(4, self._nb_cpus))

        if mode == 'psd':
            c_sonogram_threaded(x, win, self.psd_offsets, win_correction,
                                self.X, self.__psd, minmax, True, nb_threads)
            # Very low values (close to zero) lead to high dB excursion.
            # So add small offset to limit.
            self.__psd += self.__psd.max() * 10 ** (-self.__max_psd_dyn_dB / 10)
            self._current_psd = {'index': self.__index, 't_start': c_t_start, 't_stop': c_t_stop,
                                 'nb_fft_for_PSD': len(self.psd_offsets), 'fft_size_for_PSD': self.fft_size,
                                 'segment_size': self.segment_size}
            if self.sono_offsets is None:
                self._current_sono = {'index': self.__index, 't_start': c_t_start, 't_stop': c_t_stop,
                                      'nb_fft_for_PSD': len(self.psd_offsets), 'fft_size_for_PSD': self.fft_size,
                                      'segment_size': self.segment_size}
            else:
                self._current_sono = None
        
        elif mode == 'sonogram':
            if self._current_psd is None or self.sono_offsets is None:
                c_sonogram_threaded(x, win, self.offsets, win_correction,
                                    self.X, self.__psd, minmax, True, nb_threads)
            else:
                c_sonogram_threaded(x, win, self.sono_offsets, win_correction,
                                    self.X, self.__psd, minmax, False, nb_threads)
            
            self._current_sono = {'index': self.__index, 't_start': c_t_start, 't_stop': c_t_stop,
                                  'nb_fft_for_PSD': len(self.offsets), 'fft_size_for_PSD': self.fft_size,
                                  'segment_size': self.segment_size}
        
        self.X = reshape(self.X, (len(self.offsets), self.fft_size))
        if len(minmax) != 2:
            raise RuntimeError("c_sonogram_threaded did not return the expected min/max")
        self._Xmin, self._Xmax = minmax
        
        # Now compute time and frequency axis : keep double precision on all these attributes
        self.t = (self.Ts * (self.offsets + self.segment_size // 2))
        self.dt = self.t[1] - self.t[0]
        self.f = self.Fs / self.fft_size * arange(self.fft_size) - self.Fs / 2
        self.df = self.f[1] - self.f[0]
        
        self.Nr = self.Ns - self.offsets[-1] - self.segment_size // 2
        self.Tr = (self.Ns - self.offsets[-1] - self.segment_size // 2) / self.Fs
        # print("Rem time = ", (self.Ns - self.offsets[-1] - self.segment_size//2)/self.Fs, self.Ns
        #       - self.offsets[-1] - self.segment_size/2)
        return self.Tr
    
    def _get_nb_fft_for_PSD(self):
        return self._current_psd['nb_fft_for_PSD']
    
    nb_fft_for_PSD = property(_get_nb_fft_for_PSD)
    
    def _get_fft_size_for_PSD(self):
        return self._current_psd['fft_size_for_PSD']
    
    fft_size_for_PSD = property(_get_fft_size_for_PSD)
    
    def sonogram_is_updated(self):
        return bool(self._current_sono is not None and self._current_sono['index'] == self.__index)
    
    def get_sonogram_minmax(self):
        if self.X is None:
            if self.__verbose:
                logger.info("No TF computed yet", )
        elif self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        else:
            return self._Xmin, self._Xmax
    
    def get_psd_minmax(self, f_start=None, f_stop=None, max_pct=1.0):
        """
        This method is only used by the sonogram.canvas to adjust the colormap
        """
        if self.__psd is None:
            if self.__verbose:
                logger.info("No TF computed yet", )
        else:
            f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
            psd = self.__psd[f_start_index:f_stop_index]
            
            self._psd_min = psd.min()
            if 0.0 < max_pct < 1.0:
                self._psd_max = percentile(psd, max_pct)
            else:
                self._psd_max = psd.max()
            
            if self.__linear:
                return 10 * math.log10(self._psd_min), 10 * math.log10(self._psd_max)
            else:
                return self._psd_min, self._psd_max
    
    def get_df_dt(self):
        """Returns freq and time steps of transform if available"""
        if self.X is not None:
            return self.df, self.dt
        else:
            raise ValueError('No sonogram available')
    
    def get_sonogram(self, t_start=None, t_stop=None, f_start=None, f_stop=None, linear=None):
        """
        Select in time and frequency the internal time x frequency
        representation of self.s according to the current resolution
        settings, inside the specified time and freq limits.

        Inputs :
            - t_start   float  low time bound. If none, start with first row
            - t_stop    float  high time bound. If none, stop with last row
            - f_start   float  low time bound. If none, start with first column
            - f_stop    float  high time bound. If none, stop with last column

        Outputs :
            - X    array(float32)  extraction of the current frequency representation
                               inside the specified bounds
        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")

        t_start = 0.0 if t_start is None else t_start
        t_stop = (self.Ns - 1) / self.Fs if t_stop is None else min((self.Ns - 1) / self.Fs, t_stop)
        
        if self._current_sono is None:
            base_message = "Sonogram not available, computed "
            if self.offsets is None:
                self._full_setup()
            self.compute(t_start=None, t_stop=None, mode='sonogram')
        else:
            Ts = 1. / self.Fs
            delta_start = self._current_sono['t_start'] - t_start
            delta_stop = self._current_sono['t_stop'] - t_stop
            
            if self._current_sono['index'] != self.__index:
                base_message = "Sonogram not valid (resolution), computed new "
                self._full_setup()
                self.compute(t_start=None, t_stop=None, mode='sonogram')
            elif delta_start > 2 * Ts or delta_stop < -2 * Ts:
                base_message = "Sonogram not valid (selection), computed new "
                self._full_setup()
                self.compute(t_start=None, t_stop=None, mode='sonogram')
            else:
                base_message = "Sonogram valid, used former "
        
        if self.__debug:
            logger.info(base_message + f"with M = {self._current_sono['segment_size']:d} "
                                       f"(N = {self._current_sono['fft_size_for_PSD']:d}), "
                                       f"P = {self._current_sono['nb_fft_for_PSD']:d}")
        if self.__verbose:
            logger.info(f"Using current TF with resolution {self.__frequency_resolution:1.1f} ({self.fft_size:d})")
        
        t_start_index, t_stop_index = self.__select_time_range(t_start, t_stop)
        f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
        # X = self.X[t_start_index:t_stop_index, f_start_index:f_stop_index]
        X = self.X[t_start_index:t_stop_index, f_start_index:f_stop_index].copy()
        
        f = self.f[f_start_index:f_stop_index]
        if self.__on_carrier:
            f = f + self.fc
            
        use_linear = self.__linear if linear is None else linear
        if use_linear:
            retvals = (self.t[t_start_index:t_stop_index], f, X)  # self._clip(X))
        else:
            # If sonogram contains zeros, then limit low values to 150 dB of dynamic below
            # the highest values of the sonogram. This prevents -inf values to creep inside
            # and prevents the "black display" effect in the spectrum analyzer window.
            if self._Xmin == 0.0:
                X += self._Xmax * 10 ** (-150. / 10)
            X = reshape(c_linear_to_dB(X), X.shape)
            
            # These lines allows you to put a test pattern for the colormap
            # X[10:50, 500:600] = -105.
            # X[10:50, 700:800] = -100.
            # X[10:50, 900:1000] = -95.
            # X[10:50, 1100:1200] = -90.
            # X[10:50, 1300:1400] = -80.
            # X[10:50, 1500:1600] = -70.
            
            retvals = (self.t[t_start_index:t_stop_index], f, X)
        
        return retvals
    
    def complete_sonogram(self, t_start=None, t_stop=None, f_start=None, f_stop=None):
        """
        Complete the sonogram calculation after a call to get the PSD which does
        not necessarily compute all the lines of the sonogram matrix.
        Inputs :
            - t_start   float  low time bound. If none, start with first row
            - t_stop    float  high time bound. If none, stop with last row
            - f_start   float  low time bound. If none, start with first column
            - f_stop    float  high time bound. If none, stop with last column

        """

        t_start = 0.0 if t_start is None else t_start
        t_stop = (self.Ns - 1) / self.Fs if t_stop is None else min((self.Ns - 1) / self.Fs, t_stop)
        
        if self._current_sono is None:
            base_message = "Sonogram not available, computed "
            if self.offsets is None:
                self._full_setup(t_start=t_start, t_stop=t_stop)
            self.compute(t_start, t_stop, mode='sonogram')
        
        elif self._current_sono['index'] != self.__index:
            base_message = "Sonogram not valid (resolution), computed new "
            self._full_setup(t_start=t_start, t_stop=t_stop)
            self.compute(t_start, t_stop, mode='sonogram')
        
        elif self._current_sono['t_start'] > t_start or self._current_sono['t_stop'] < t_stop:
            base_message = "Sonogram not valid (selection), computed new "
            self._full_setup(t_start=t_start, t_stop=t_stop)
            self.compute(t_start, t_stop, mode='sonogram')
        else:
            base_message = "Sonogram valid, used former "
        
        if self.__debug:
            logger.info(base_message + f"with M = {self._current_sono['segment_size']:d} "
                                       f"(N = {self._current_sono['fft_size_for_PSD']:d}), "
                                       f"P = {self._current_sono['nb_fft_for_PSD']:d}")
        if self.__verbose:
            logger.info(f"Completed current TF with resolution {self.__frequency_resolution:1.1f} ({self.fft_size:d})")
    
    def get_percentiles(self, t_start=None, t_stop=None, f_start=None, f_stop=None, delta=0.5, diffusive=True):
        """
        Computes and returns percentile curves in dB.
        Inputs :
            - t_start   float  low time bound. If none, start with first row
            - t_stop    float  high time bound. If none, stop with last row
            - f_start   float  low time bound. If none, start with first column
            - f_stop    float  high time bound. If none, stop with last column
            - delta     float  quantization step in dB
        Outputs :
            - f         array  frequency range
            - P         array  power range
            - Xc        array  power density
        """
        if self.X is None:
            raise ValueError("No TF -> call compute() before")
        
        X_min, X_max = self.get_sonogram_minmax()
        X_max_dB = 10 * math.log10(X_max)
        X_min_dB = 10 * math.log10(X_min) if X_min > 0 else X_max_dB - 150.0
        
        if self.__psd is None:
            raise ValueError("No PSD available -> call get_psd() or compute(mode='psd') first")
        f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
        psd_min_dB = 10 * math.log10(self.__psd[f_start_index:f_stop_index].min())
        
        # Limit the Dynamic to 100 dB below to the max
        X_min_dB = max(X_min_dB, X_max_dB - 100.0)
        
        # Limit the Dynamic to 20 dB below to the psd min
        X_min_dB = max(X_min_dB, psd_min_dB - 20)
        
        X_min_dB -= delta
        X_max_dB += delta
        
        # Get the sonogram in dB
        _t, f, X = self.get_sonogram(t_start=t_start, t_stop=t_stop, f_start=f_start, f_stop=f_stop, linear=False)
        
        # Compute the scaler for C++ accelerator
        if X_max_dB - X_min_dB <= 0:
            X_min_dB = X_max_dB - 1.0
        N = int(math.floor((X_max_dB - X_min_dB) / delta))
        scaler = 1.0 / (X_max_dB - X_min_dB) * N
        
        # Allocate the return array
        Xc = c_percentiles_threaded(X, N, X_min_dB, scaler, diffusive)
        
        scaler = 12.0 / 64.0 if diffusive else 1.0 / 64.0
        # Xc = (Xc.astype(float32) + 0.5) / (X.shape[0] * float(scaler))
        Xc = (Xc.astype(float32) + 0.5) / (X.shape[0] * scaler)
        
        return f, array([X_min_dB, X_max_dB], dtype='float32'), Xc
    
    def get_projections(self, t_start=None, t_stop=None, f_start=None, f_stop=None):
        """
        Project in time and frequency the internal time x frequency
        representation of self.s according to the current resolution
        settings, inside the specified time and freq limits.

        Inputs :
            - t_start   float  low time bound. If none, start with first row
            - t_stop    float  high time bound. If none, stop with last row
            - f_start   float  low time bound. If none, start with first column
            - f_stop    float  high time bound. If none, stop with last column
        Outputs :
        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        if self.X is None:
            raise ValueError("No TF -> call compute() before")
        
        t_start_index, t_stop_index = self.__select_time_range(t_start, t_stop)
        f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
        
        X = self.X[t_start_index:t_stop_index, f_start_index:f_stop_index]
        Xt = X.mean(axis=1)
        Xf = X.mean(axis=0)
        
        f = self.f[f_start_index:f_stop_index]
        if self.__on_carrier:
            f = f + self.fc
        
        if self.__linear:
            return self.t[t_start_index:t_stop_index], f, Xt, Xf
        else:
            zero_floor = self._Xmax * 10 ** (-150. / 10)
            if Xt.min() == 0.0:
                Xt = Xt + zero_floor
            if Xf.min() == 0.0:
                Xf = Xf + zero_floor
            return self.t[t_start_index:t_stop_index], f, 10 * log10(Xt), 10 * log10(Xf)
    
    def get_full_projections(self, t_start=None, t_stop=None, f_start=None, f_stop=None):
        """
        Project in time and frequency the internal time x frequency
        representation of self.s according to the current resolution
        settings, inside the specified time and freq limits.

        Inputs :
            - t_start   float  low time bound. If none, start with first row
            - t_stop    float  high time bound. If none, stop with last row
            - f_start   float  low time bound. If none, start with first column
            - f_stop    float  high time bound. If none, stop with last column
        Outputs :
        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        if self.X is None:
            raise ValueError("No TF -> call compute() before")
        
        t_start_index, t_stop_index = self.__select_time_range(t_start, t_stop)
        f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
        
        Xt = self.X[:, f_start_index:f_stop_index].mean(axis=1)
        Xf = self.X[t_start_index:t_stop_index, :].mean(axis=0)
        
        f = self.f.copy()
        if self.__on_carrier:
            f = f + self.fc
        
        if self.__linear:
            return self.t, f, Xt, Xf, (t_start_index, t_stop_index, f_start_index, f_stop_index)
        else:
            zero_floor = self._Xmax * 10 ** (-150. / 10)
            if Xt.min() == 0.0:
                Xt = Xt + zero_floor
            if Xf.min() == 0.0:
                Xf = Xf + zero_floor
            return (self.t, f, 10 * log10(Xt), 10 * log10(Xf),
                    (t_start_index, t_stop_index, f_start_index, f_stop_index))
    
    def get_time_projection(self, t_start=None, t_stop=None, f_start=None, f_stop=None):
        """
        Project in time only the internal time x frequency
        representation of self.s according to the current resolution
        settings, inside the specified time and freq limits.

        Inputs :
            - t_start   float  low time bound. If none, start with first row
            - t_stop    float  high time bound. If none, stop with last row
            - f_start   float  low time bound. If none, start with first column
            - f_stop    float  high time bound. If none, stop with last column

        Outputs :

        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        if self.X is None:
            raise ValueError("No TF available -> call compute() before")
        
        t_start_index, t_stop_index = self.__select_time_range(t_start, t_stop)
        f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
        
        X = self.X[t_start_index:t_stop_index, f_start_index:f_stop_index]
        Xt = X.mean(axis=1)
        
        f = (self.f[f_start_index] + self.f[f_stop_index - 1]) / 2
        if self.__on_carrier:
            f = f + self.fc
        
        if self.__linear:
            return self.t[t_start_index:t_stop_index], f, Xt
        else:
            if Xt.min() == 0.0:
                Xt = Xt + self._Xmax * 10 ** (-150. / 10)
            return self.t[t_start_index:t_stop_index], f, 10 * log10(Xt)
    
    def get_psd(self, f_start=None, f_stop=None, mode="norm_dB", P=128, t_start=None, t_stop=None, t_ids=None, **kw):
        """
        Returns the PSD inside given frequency bounds. If f_start is None, we assume that the
        value is the lowest available. If f_stop is None, we assume that the value is the highest
        available.
        Inputs :
            - f_start     low frequency bound. If none, lowest freq available is assumed [Hz]
            - f_stop      high frequency bound. If none, highest freq available is assumed [Hz]
            - mode        The PSD can be given in various modes :
                            "linear" unnormalized linear PSD
                            "dB"     unnormalized PSD in dB
                            "norm_dB"    normalized PSD (by the mean) in dB
            - t_start     low time bound. If none, lowest time available is assumed [s]
            - t_stop      high time bound. If none, highest time available is assumed [s]
            - t_ids      [int] To compute the PSD from a discrete subset of spectra
        Outputs :
            - f           Array of frequency values
            - X           Corresponding PSD values in dB or linear, depending on mode
        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        if mode not in ("linear", "dB", "norm_dB"):
            raise ValueError(f"Unknown mode {mode!r}, expected 'linear', 'dB' or 'norm_dB'")
        
        if (self._current_psd is not None and self._current_psd['index'] == self.__index
                and (self.nb_fft_for_PSD >= P or (self.nb_fft_for_PSD < P and self.P_max_reached))):
            psd = self.__psd
            base_message = "Used former "
        else:
            self._full_setup(P=P)
            self.compute(t_start=None, t_stop=None, mode='psd')

            psd = self.__psd
            base_message = "Computed new "
        
        if kw.get('debug', self.__debug):
            logger.info(base_message + f"PSD with M = {self.segment_size:d} "
                                       f"(N = {self._current_psd['fft_size_for_PSD']:d}), "
                                       f"P = {self._current_psd['nb_fft_for_PSD']:d}")
        
        f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
        
        if t_start is None and t_stop is None:
            psd = psd[f_start_index:f_stop_index]
        else:
            self.complete_sonogram()
            t_start_index, t_stop_index = self.__select_time_range(t_start, t_stop)
            if t_ids is None:
                X = self.X[t_start_index:t_stop_index, f_start_index:f_stop_index]
            else:
                X = self.X[t_ids, f_start_index:f_stop_index]
            psd = mean(X, 0)
        
        f = self.f[f_start_index:f_stop_index]
        if self.__on_carrier:
            f = f + self.fc
        
        if mode == "linear":
            return f, psd
        elif mode == "dB":
            return f, 10 * log10(psd)
        elif mode == "norm_dB":
            self.__mean_psd = psd.mean()
            if self.__mean_psd == inf:
                raise ValueError('Inf value not possible for mean PSD')
            # return f, 10 * log10(psd / float(self.__mean_psd))
            return f, 10 * log10(psd / self.__mean_psd)
    
    def get_psm(self, f_start=None, f_stop=None, mode="norm_dB"):
        """
        Returns the median power spectrum or PSM inside given frequency bounds.
        If f_start is None, we assume that the value is the lowest available.
        If f_stop is None, we assume that the value is the highest available.
        Inputs :
            - f_start     low frequency bound. If none, lowest freq available is assumed [Hz]
            - f_stop      high frequency bound. If none, highest freq available is assumed [Hz]
            - mode        The PSD can be given in various modes :
                            "linear" unnormalized linear PSD
                            "dB"     unnormalized PSD in dB
                            "norm_dB"    normalized PSD (by the mean) in dB
        Outputs :
            - f           Array of frequency values
            - X           Corresponding PSD values in dB or linear, depending on mode
        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
        f = self.f[f_start_index:f_stop_index]
        if self.__on_carrier:
            f = f + self.fc
        X = self.X[:, f_start_index:f_stop_index]  # Need to uncomment handle on X at end of compute()
        psm = median(X, axis=0).astype('f')
        
        if mode == "linear":
            return f, psm
        elif mode == "dB":
            return f, 10 * log10(psm)
        elif mode == "norm_dB":
            self.__mean_psm = float(psm.mean())
            return f, 10 * log10(psm / self.__mean_psm)
            # return f, 10 * log10(psm / float(self.__mean_psm))
        else:
            raise ValueError("Unknown mode")
    
    def get_mean_psd(self):
        """
        Return the mean of the PSD (used to normalize the PSD when
        the mode is set to "norm_dB"). It is returned in linear ...
        """
        if self.__mean_psd is None:
            self.__mean_psd = self.__psd.mean()
        return self.__mean_psd
    
    def get_ptd(self, t_start=None, t_stop=None, f_start=None, f_stop=None):
        """
        Project of the whole frequency domain representation of self.s according
        to the current resolution settings, inside the specified time limits.

        Inputs :
            - t_start   float  low time bound. If none, start with first row
            - t_stop    float  high time bound. If none, stop with last row
        Outputs :
            - ptd       array  signal mean density (dBm/Hz) as a function of time
        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        if self.X is None:
            raise ValueError("No TF available -> call compute() before")
        t_start_index, t_stop_index = self.__select_time_range(t_start, t_stop)
        f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
        
        X = self.X[t_start_index:t_stop_index, f_start_index:f_stop_index]
        if self._Xmin == 0.0:
            X += self._Xmax * 10 ** (-150. / 10)
        Xt = X.mean(axis=1)
        
        if self.__linear:
            return self.t[t_start_index:t_stop_index], Xt
        else:
            return self.t[t_start_index:t_stop_index], 10 * log10(Xt)
    
    def get_psd_values_at(self, frequencies, mode="norm_dB"):
        """
        Returns the PSD values at given frequencies bounds.
            - frequencies [] list|array   Specified frequencies in [Hz]
            - mode        str             The PSD can be given in various modes :
                                            "linear" unnormalized linear PSD
                                            "dB"     unnormalized PSD in dB
                                            "norm_dB"    normalized PSD (by the mean) in dB
        Outputs :
            - X           Array of corresponding PSD values

        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        if self.__psd is None:
            raise ValueError("No PSD available -> call get_psd() or compute(mode='psd') first")
        if mode not in ("linear", "dB", "norm_dB"):
            raise ValueError(f"Unknown mode {mode!r}, expected 'linear', 'dB' or 'norm_dB'")
        
        X = zeros(len(frequencies), dtype=float32)
        for i, f in enumerate(frequencies):
            if self.__on_carrier:
                f -= self.fc
            if self.f[0] <= f <= self.f[-1]:
                f_index = min(max(0, int((f - self.f[0]) / self.df)), len(self.f) - 1)
                X[i] = self.__psd[f_index]
        
        if mode == "linear":
            return X
        elif mode == "dB":
            return 10 * log10(X)
        elif mode == "norm_dB":
            self.__mean_psd = self.__psd.mean()
            if self.__mean_psd == inf:
                raise ValueError('Inf value not possible for mean PSD')
            return 10 * log10(X / self.__mean_psd)
        else:
            raise ValueError(f"Unknown mode {mode!r}, expected 'linear', 'dB' or 'norm_dB'")
    
    def get_multiple_psd(self, f_start=None, f_stop=None, mode="norm_dB", P=128, t_start=None, t_stop=None,
                         T_psd=1.0, nb_pixels=2048,
                         clipping_ref_dB=None, clipping_lo_dB=None, clipping_hi_dB=None,
                         **kw):
        """
        Returns the PSD inside given frequency bounds. If f_start is None, we assume that the
        value is the lowest available. If f_stop is None, we assume that the value is the highest
        available.
        Inputs :
            - f_start     low frequency bound. If none, lowest freq available is assumed [Hz]
            - f_stop      high frequency bound. If none, highest freq available is assumed [Hz]
            - mode        The PSD can be given in various modes :
                            "linear" unnormalized linear PSD
                            "dB"     unnormalized PSD in dB
                            "norm_dB"    normalized PSD (by the mean) in dB
            - clipping_ref_dB Float or None     Must be given if lo or hi limits below are given
            - clipping_lo_dB  Float (< 0) or None     PSD in dB will be clipped at clipping_ref_dB + clipping_lo_dB
            - clipping_hi_dB  Float (> 0) or None     PSD in dB will be clipped at clipping_ref_dB + clipping_hi_dB
        Outputs :
            - f           Array of frequency values
            - X           Corresponding PSD values in dB or linear, depending on mode
        """
        if self.data_deleted:
            raise RuntimeError("Cannot proceed : delete_data() was called to save memory.")
        
        if mode not in ("linear", "dB", "norm_dB"):
            raise ValueError(f"Unknown mode {mode!r}, expected 'linear', 'dB' or 'norm_dB'")
        if clipping_ref_dB is None and (clipping_lo_dB is not None or clipping_hi_dB is not None):
            raise ValueError("clipping_ref_dB is required when clipping_lo_dB or clipping_hi_dB is set")
        
        if (self._current_psd is not None and self._current_psd['index'] == self.__index
                and (self.nb_fft_for_PSD >= P or (self.nb_fft_for_PSD < P and self.P_max_reached))):
            psd = self.__psd
            base_message = "Used former "
        else:
            self._full_setup(P=P)
            self.compute(t_start=None, t_stop=None, mode='psd')

            psd = self.__psd
            base_message = "Computed new "
        
        if kw.get('debug', self.__debug):
            logger.info(base_message + f"PSD with M = {self.segment_size:d} "
                                       f"(N = {self._current_psd['fft_size_for_PSD']:d}), "
                                       f"P = {self._current_psd['nb_fft_for_PSD']:d}")
        
        f_start_index, f_stop_index = self.__select_frequency_range(f_start, f_stop)
        
        self.complete_sonogram()
        
        # Adjust T_dsp to avoid a PSD on a short duration interval at the end
        if t_start is None and t_stop is None:
            t_start = self._current_sono['t_start']
            t_stop = self._current_sono['t_stop']
        
        t_start_index, t_stop_index = self.__select_time_range(t_start, t_stop)
        D = max(1, round(T_psd / self.dt))
        psd_list = []
        for d in arange(t_start_index, t_stop_index, D):
            X = self.X[d:d + D, f_start_index:f_stop_index]
            psd_list.append(X.mean(axis=0))
        
        f = self.f[f_start_index:f_stop_index]
        if self.__on_carrier:
            f = f + self.fc
        
        if mode == "dB":
            psd_list = [10 * log10(psd) for psd in psd_list]
        elif mode == "norm_dB":
            self.__mean_psd = psd.mean()
            if self.__mean_psd == inf:
                raise ValueError('Inf value not possible for mean PSD')
            psd_list = [10 * log10(psd / self.__mean_psd) for psd in psd_list]
            # psd_list = [10 * log10(psd / float(self.__mean_psd)) for psd in psd_list]
        
        if nb_pixels is not None:
            # Overwrite previous calculations
            f, psd_list = ptp_downsampler(f, psd_list, nb_pixels=nb_pixels)
            
            if self.__on_carrier:
                f = f + self.fc
        
        # If one or two clipping limits are specified...
        if clipping_lo_dB is None:
            clipping_lo_dB = -1000.
        if clipping_hi_dB is None:
            clipping_hi_dB = 1000.
        psd_list = [c_fclip(psd, clipping_ref_dB + clipping_lo_dB, clipping_ref_dB + clipping_hi_dB)
                    for psd in psd_list]
        
        return f, psd_list
    
    def __select_frequency_range(self, f_start, f_stop):
        """Private method that factorizes frequency index search"""
        if f_start is None:
            f_start_index = 0
        else:
            if self.__on_carrier:
                f_start -= self.fc
            if self.f[0] <= f_start < self.f[-1]:
                f_start_index = max(0, int((f_start - self.f[0]) / self.df))
            else:
                f_start_index = 0
                if self.__verbose:
                    logger.info("Invalid lower freq limit")
        
        if f_stop is None:
            f_stop_index = len(self.f)
        else:
            if self.__on_carrier:
                f_stop -= self.fc
            if self.f[0] <= f_stop <= self.f[-1] + self.df:
                f_stop_index = min(len(self.f), int(1 + round((f_stop - self.f[0]) / self.df)))
            else:
                f_stop_index = len(self.f)
                if self.__verbose:
                    logger.info("Invalid upper freq limit")
        
        return f_start_index, f_stop_index
    
    def __select_time_range(self, t_start, t_stop):
        """Private method that factorizes time index search"""
        if self._current_sono is None:
            raise RuntimeError("No sonogram computed yet -> call get_sonogram() "
                               "or compute(mode='sonogram') first")
        if t_start is None:
            t_start_index = 0
        else:
            if self._current_sono['t_start'] <= t_start <= self._current_sono['t_stop']:
                t_start_index = max(0, int((t_start - self.t[0]) / self.dt))
            else:
                t_start_index = 0
                if self.__verbose:
                    logger.info("Invalid lower time limit")

        if t_stop is None:
            t_stop_index = len(self.t)
        else:
            if self._current_sono['t_start'] <= t_stop <= self._current_sono['t_stop']:
                t_stop_index = min(len(self.t), int(1 + round((t_stop - self.t[0]) / self.dt)))
            else:
                t_stop_index = len(self.t)
                if self.__verbose:
                    logger.info("Invalid upper time limit")
        
        return t_start_index, t_stop_index
