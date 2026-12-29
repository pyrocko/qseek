from __future__ import annotations

import numpy as np
import pytest
from pyrocko.trace import Trace

from qseek.pre_processing.resample import resample


def _tone(rate: int, frequency: float, offset: float = 0.0, extra: int = 0) -> Trace:
    t = np.arange(10 * rate + extra) / rate
    return Trace(
        station="TEST",
        channel="HHZ",
        deltat=1.0 / rate,
        tmin=1_700_000_000.125,
        # A sine without a phase offset would vanish at the output Nyquist
        # even without a filter. Use a cosine to exercise that frequency.
        ydata=offset + np.cos(2 * np.pi * frequency * t),
    )


@pytest.mark.parametrize("rate", [200, 250])
@pytest.mark.parametrize("frequency", [30, 35, 50, 55, 60])
def test_tone_response(rate: int, frequency: int) -> None:
    trace = _tone(rate, frequency)
    resample([trace], delta_t=0.01)
    expected = (
        np.cos(2 * np.pi * frequency * np.arange(1000) / 100)
        if frequency <= 35
        else np.zeros(1000)
    )
    np.testing.assert_allclose(trace.ydata[50:-50], expected[50:-50], atol=1e-3)


@pytest.mark.parametrize("rate", [40, 120, 200, 250])
def test_timing_and_offset(rate: int) -> None:
    even, odd = (_tone(rate, 5, offset=12, extra=i) for i in (0, 1))
    start = even.tmin
    for tr in (even, odd):
        size = tr.ydata.size
        resample([tr], delta_t=0.01)
        assert tr.tmin == start
        assert tr.deltat == pytest.approx(0.01)
        assert tr.ydata.size == (size * 100 + rate - 1) // rate
        assert tr.ydata.dtype == np.float32
        expected = 12 + np.cos(2 * np.pi * 5 * np.arange(tr.ydata.size) / 100)
        np.testing.assert_allclose(tr.ydata[50:-50], expected[50:-50], atol=1e-3)
    np.testing.assert_allclose(even.ydata[50:950], odd.ydata[50:950], atol=1e-3)


def test_constant_edges_and_cache() -> None:
    from qseek.pre_processing.resample import antialias_filter

    antialias_filter.cache_clear()
    for _ in range(2):
        tr = _tone(250, 0, offset=123)
        resample([tr], delta_t=0.01)
        np.testing.assert_allclose(tr.ydata, 124, atol=1e-5)
    assert antialias_filter.cache_info().hits == 1
    assert not antialias_filter(2, 5).flags.writeable


def test_long_filter_and_gap() -> None:
    """One missing sample must not turn a whole trace into NaNs."""
    tr = _tone(199, 5)
    tr.ydata[995] = np.nan
    resample([tr], delta_t=0.01)
    expected = np.cos(2 * np.pi * 5 * np.arange(1000) / 100)
    assert np.isnan(tr.ydata[500])
    for part in (slice(50, 450), slice(550, 950)):
        np.testing.assert_allclose(tr.ydata[part], expected[part], atol=1e-3)
