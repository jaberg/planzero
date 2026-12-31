import pytest
import numpy as np

from .sts import *
from .ureg import u

nan = float('nan')

def test_add():
    a = annual_report(times=[10 * u.years], values=[5 * u.kg])
    b = annual_report(times=[10 * u.years], values=[8 * u.kg])

    c = a + b
    assert c.times == array.array('d', [10])
    assert np.isnan(c.values[0])
    assert c.values[1:] == array.array('d', [13])
    assert c.v_unit == u.kg

def test_add_scalar_dimensionless():
    a = annual_report(times=[10 * u.years], values=[5 * u.dimensionless])

    c = a + 1
    assert c.times == array.array('d', [10])
    assert np.isnan(c.values[0])
    assert c.values[1:] == array.array('d', [6])
    assert c.v_unit == u.dimensionless

def test_to():
    a = annual_report(times=[10 * u.years], values=[1000 * u.kg]).to('metric_ton')
    print(a.v_unit)
    print(u.metric_ton)
    assert a.v_unit == u.metric_ton
    assert a.values[1] == 1

def test_scale_convert():
    a = scale_convert(
        annual_report(times=[10 * u.years], values=[1000 * u.kg]),
        2 * u.meter / u.kg)
    print(a.v_unit)
    print(u.metric_ton)
    assert a.v_unit == u.meter
    assert a.values[1] == 2000

def test_mul_scale_convert_no_interp():
    a = (annual_report(times=[10 * u.years], values=[1000 * u.kg]) * (2 * u.meter / u.kg))
    print(a.v_unit)
    print(u.metric_ton)
    assert a.v_unit == u.meter
    assert a.values[1] == 2000

def test_mul_scale_convert_interp():
    a = STS(
        times=[-10, 10],
        t_unit=u.years,
        values=[-1, 0, 1],
        v_unit=u.kg,
        interpolation=InterpolationMode.current)
    b = 2 * u.meter / u.kg

    c = a * b
    print(c.v_unit)
    print(u.metric_ton)
    assert c.v_unit == u.meter
    assert c.values[0] == -2
    assert c.values[1] == 0
    assert c.values[2] == 2
    assert c.times[0] == -10
    assert c.times[1] == 10


def test_add_nointerp_nointerp_no_overlap():
    a = STS(
        times=[-10, 10],
        t_unit=u.years,
        values=[-1, 0, 1],
        v_unit=u.kg,
        interpolation=InterpolationMode.no_interpolation)
    b = STS(
        times=[-9, 9],
        t_unit=u.years,
        values=[-1, 0, 1],
        v_unit=u.kg,
        interpolation=InterpolationMode.no_interpolation)
    c = a + b
    assert len(c.times) == 0


def test_mul_sts_sts_scale_convert_zero():
    a = STS(
        times=[-10, 10],
        t_unit=u.years,
        values=[-1, 0, 1],
        v_unit=u.kg,
        interpolation=InterpolationMode.current)
    b = STS(
        times=[-3, 4],
        t_unit=u.years,
        values=[0, 0, 0],
        v_unit=u.meter,
        interpolation=InterpolationMode.current)
    for c in (a * b, b * a):
        print(c.v_unit)
        print(u.metric_ton)
        assert c.v_unit == u.meter * u.kg
        assert c.values[0] == 0
        assert c.values[1] == 0
        assert c.values[2] == 0
        assert c.times[0] == -10
        assert c.times[1] == 10


def test_setdefault_zero():
    a = annual_report(times=[10 * u.years], values=[1 * u.m])
    b = with_default_zero(a, [5 * u.years, 10 * u.years, 15 * u.years])
    c = with_default_zero(a, [5 * u.years, 15 * u.years])

    assert b.times == array.array('d', [5, 10, 15])
    assert c.values[1:] == array.array('d', [0, 1, 0])

    assert b.times == c.times
    assert b.values[1:] == c.values[1:]


def test_idx_of_first_len_1():
    a = annual_report(times=[10 * u.years], values=[1 * u.m])
    assert a._idx_of_time(10 * u.years) == (1, True)


def test_idx_of_first_len_2():
    a = annual_report(times=[10 * u.years, 20 * u.years], values=[1 * u.m, 2 * u.m])
    assert a._idx_of_time(10 * u.years) == (1, True)
    assert a._idx_of_time(20 * u.years) == (2, True)


def test_pint_rmul():
    a = u.Quantity('1 kg')
    b = annual_report(times=[10 * u.years, 20 * u.years], values=[1 * u.m, 2 * u.m])
    c = a * b
    assert isinstance(c, STS)
    assert c.v_unit == u.kg * u.m


def test_decay():
    a = annual_report(
        times=[10 * u.years, 12 * u.years],
        values=[1 * u.m, 2 * u.m])
    b = annual_report_decay(
        a,
        timescale=4 * u.years,
        horizon=50 * u.years)

    assert 0 * u.m <= b.max() < 2 * u.m
    assert a.sum() == 3 * u.m
    assert b.values[1] == 0.25
    assert 2.99 * u.m <= b.sum() <= 3 * u.m


def test_setdefault_zero():
    a = annual_report(
        times=[10 * u.years, 12 * u.years],
        values=[1 * u.m, 2 * u.m])

    b = a.setdefault_zero([1 * u.years, 6 * u.months, 10 * u.years])
    assert b is a
    assert b.times == array.array('d', [.5, 1, 10, 12])
    assert b.values[1:] == array.array('d', [0, 0, 1, 2])

# TODO: test bin_integrals, integral, delay, interleave, mul_interp_interp, add_interp_interp

def test_pint_quantity_ops_defer_to_sts():
    # Regression: pint 0.26 broke Quantity * STS; Quantity should defer to STS
    # so STS handles units and interpolation semantics.
    a = u.Quantity('3 kg')
    b = annual_report(times=[10 * u.years, 20 * u.years], values=[1 * u.m, 2 * u.m])

    mul = a * b
    assert isinstance(mul, STS)
    assert mul.v_unit == u.kg * u.m
    assert mul.values[1:] == array.array('d', [3.0, 6.0])

    # Quantity +/- / STS should defer to STS (not be swallowed/wrapped by pint).
    # STS does not currently implement these reflected operations, so we assert
    # we reach STS's own error rather than a pint-wrapped Quantity result.
    for fn in [
        lambda: a + annual_report(times=[10 * u.years], values=[2 * u.kg]),
        lambda: a - annual_report(times=[10 * u.years], values=[2 * u.kg]),
        lambda: a / annual_report(times=[10 * u.years], values=[2 * u.s]),
    ]:
        with pytest.raises(NotImplementedError):
            fn()
