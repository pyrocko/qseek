from __future__ import annotations

import asyncio
import logging
from fractions import Fraction
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field, PositiveFloat
from pyrocko.trace import _configure_downsampling
from pyrocko.util import UnavailableDecimation, decimate_coeffs
from scipy import signal

from qseek.pre_processing.base import (
    BatchPreProcessing,
    group_traces,
    split_traces,
    traces_data,
)
from qseek.utils import to_threadpool

if TYPE_CHECKING:
    from pyrocko.trace import Trace

    from qseek.waveforms.base import WaveformBatch

logger = logging.getLogger(__name__)


@lru_cache(maxsize=32)
def antialias_filter(up: int, down: int) -> np.ndarray:
    """Design an odd-length FIR for a reduced resampling ratio.

    Frequencies are in cycles per sample at the upsampled rate. Keep the
    passband flat to 70% of the lower Nyquist frequency and start the
    stopband at Nyquist. resample_poly supplies the gain for upsampling.
    """
    if min(up, down) < 1:
        raise ValueError("Resampling factors must be positive.")
    factor = max(up, down)
    if factor == 1:
        taps = np.ones(1, dtype=np.float32)
    else:
        nyquist = 0.5 / factor
        passband = 0.7 * nyquist
        length, beta = signal.kaiserord(80.0, 2 * (nyquist - passband))
        length |= 1
        # Remez becomes expensive for long filters at nearly equal rates
        # (e.g. 199 to 200 Hz). Keep the transition band for those ratios.
        if factor <= 64:
            taps = signal.remez(length, [0, passband, nyquist, 0.5], [1, 0], fs=1.0)
        else:
            taps = signal.firwin(
                length, (passband + nyquist) / 2, window=("kaiser", beta), fs=1.0
            )
        taps = taps.astype(np.float32)
    taps.flags.writeable = False
    return taps


def resample(
    traces: list[Trace],
    delta_t: float,
    demean: bool = False,
) -> list[Trace]:
    """Resample traces using polyphase filtering to exactly match the target rate.

    Args:
        traces: The traces to resample.
        delta_t: The new sampling interval in seconds.
        demean: Whether to remove the mean before resampling. Defaults to False.

    Returns:
        list[Trace]: The resampled traces.
    """
    if len({tr.deltat for tr in traces}) > 1:
        raise ValueError("Traces have different sampling rates, cannot resample.")

    in_deltat = traces[0].deltat
    data = traces_data(traces)
    ratio = Fraction(in_deltat / delta_t).limit_denominator(1000)
    # Center each trace for mean padding, but use zero padding on traces
    # with gaps. A NaN mean would otherwise contaminate the entire trace.
    offset = None
    if ratio != 1 or demean:
        offset = data.mean(axis=1, keepdims=True)
        offset[~np.isfinite(offset)] = 0
        data -= offset

    data_resampled = signal.resample_poly(
        data,
        ratio.numerator,
        ratio.denominator,
        window=antialias_filter(ratio.numerator, ratio.denominator),
        axis=1,
    )
    if offset is not None and not demean:
        data_resampled += offset
    out_deltat = in_deltat * ratio.denominator / ratio.numerator

    for trace, trace_data in zip(traces, data_resampled, strict=True):
        trace.deltat = out_deltat
        trace.set_ydata(trace_data)
    return traces


def downsample(
    traces: list[Trace],
    delta_t: float,
    demean: bool = False,
) -> list[Trace]:
    """Downsample the traces, the decimation has to be an integer factor.

    Args:
        traces (list[Trace]): The traces to downsample.
        delta_t (float): The new sampling interval in seconds.
        demean (bool, optional): Whether to remove the mean from the traces.
        Defaults to False.

    Returns:
        list[Trace]: The downsampled traces.
    """
    if len({tr.deltat for tr in traces}) != 1:
        raise ValueError("Traces have different sampling rates, cannot downsample.")

    traces_deltat = traces[0].deltat
    try:
        upscale_sratio, decimation_sequence = _configure_downsampling(
            traces_deltat,
            delta_t,
            allow_upsample_max=5,
        )
    except UnavailableDecimation:
        logger.warning(
            "Cannot downsample traces to desired sampling rate. "
            "The current sampling rate is %s Hz.",
            1.0 / traces_deltat,
        )
        return traces

    data = traces_data(traces)
    if demean:
        data -= np.mean(data, axis=1, keepdims=True)

    if upscale_sratio > 1:
        data = np.repeat(data, upscale_sratio, axis=1)

    deltat = traces_deltat / upscale_sratio
    time_shift = 0.0
    for n_decimate in decimation_sequence:
        b, a, n = decimate_coeffs(n_decimate, None, "fir-remez")
        # FIR filter, converting it to second-order sections is unstable
        data = signal.lfilter(b, a, data, axis=1)
        data = data[:, n // 2 :: n_decimate].copy()
        # The FIR delay is n / 2 samples, half a sample remains for odd orders
        time_shift += (n / 2 - n // 2) * deltat
        deltat *= n_decimate

    for trace, trace_data in zip(traces, data, strict=True):
        trace.deltat = delta_t
        trace.tmin -= time_shift
        trace.set_ydata(trace_data)
    return traces


class Downsample(BatchPreProcessing):
    """Downsample the traces to a new sampling frequency."""

    process: Literal["downsample"] = "downsample"

    sampling_frequency: PositiveFloat = Field(
        default=100.0,
        description="The new sampling frequency in Hz.",
    )

    async def process_batch(self, batch: WaveformBatch) -> WaveformBatch:
        desired_delta_t = 1.0 / self.sampling_frequency
        traces = self.filter_traces(batch)
        chunks = [
            chunk
            for (delta_t, _), trace_group in group_traces(traces)
            if desired_delta_t > delta_t
            for chunk in split_traces(list(trace_group), self.n_threads)
        ]
        await asyncio.gather(
            *(
                to_threadpool(self.thread_pool, downsample, chunk, desired_delta_t)
                for chunk in chunks
            )
        )
        return batch


class Resample(BatchPreProcessing):
    """Resample the traces to a new sampling frequency.

    The anti-alias filter passes frequencies up to 70% of the lower Nyquist
    frequency. For example, when you resample from 250 Hz to 100 Hz, the
    passband ends at 35 Hz and the stopband starts at 50 Hz.
    """

    process: Literal["resample"] = "resample"

    sampling_frequency: PositiveFloat = Field(
        default=100.0,
        description="The new sampling frequency in Hz.",
    )

    async def process_batch(self, batch: WaveformBatch) -> WaveformBatch:
        new_delta_t = 1.0 / self.sampling_frequency
        traces = self.filter_traces(batch)
        chunks = [
            chunk
            for (delta_t, _), trace_group in group_traces(traces)
            if delta_t != new_delta_t
            for chunk in split_traces(list(trace_group), self.n_threads)
        ]
        await asyncio.gather(
            *(
                to_threadpool(self.thread_pool, resample, chunk, new_delta_t)
                for chunk in chunks
            )
        )
        return batch
