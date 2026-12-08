"""One-step covariance oracle for the documented Python sigma constructors."""

import numpy as np
import polars as pl
import pytest

from nyx_space import Spacecraft
from nyx_space.anise import MetaAlmanac
from nyx_space.anise.astro import Orbit
from nyx_space.anise.constants import Frames
from nyx_space.mission_design import Dynamics, Propagator
from nyx_space.orbit_determination import (
    KalmanVariant,
    ProcessNoise,
    SpacecraftEstimate,
    SpacecraftODProcess,
)
from nyx_space.time import Epoch, Unit


@pytest.mark.parametrize("constructor", ["accel", "velocity"])
@pytest.mark.parametrize("scale", [0.0, 1.0, 2.0])
def test_process_noise_standard_deviations(constructor, scale, tmp_path):
    # Exactly one default 60-second covariance step from P=0.
    # Thus Phi*P*Phi.T is zero regardless of the orbit dynamics.
    almanac = MetaAlmanac().process()
    frame = Frames.EME2000.with_mu_km3_s2(398600.435436)
    orbit = Orbit(7000.0, 0.0, 0.0, 0.0, 7.5, 0.0,
                  Epoch("2025-08-25 11:55:44 UTC"), frame)
    estimate = SpacecraftEstimate.from_diag(Spacecraft(orbit), np.zeros(9))
    prop = Propagator(Dynamics(), almanac)
    dt = Unit.Second * 60
    sigma_v = np.array([0.001, 0.002, 0.0]) * scale  # m/s
    if constructor == "accel":
        pn = ProcessNoise.from_accel_m_s2(*(sigma_v / 60.0), Unit.Minute * 2)
    else:
        pn = ProcessNoise.from_velocity_m_s(*sigma_v, dt, Unit.Minute * 2)
    od = SpacecraftODProcess(prop, KalmanVariant.DeviationTracking, {},
                            process_noise=pn)
    output = od.predict_for(estimate, dt).to_parquet(str(tmp_path / "noise.pq"))
    data = pl.read_parquet(output)
    assert len(data) == 2, "Expected initial estimate and one time update"
    for axis, value in zip(("Vx", "Vy", "Vz"), sigma_v):
        columns = [c for c in data.columns
                   if c.startswith(f"Covariance {axis}*{axis} ")
                   and c.endswith("(km^2/s^2)")]
        assert len(columns) == 1
        actual = data[columns[0]][-1]
        expected = (float(value) * 1e-3) ** 2
        print(f"SIGMA_ORACLE {constructor} {scale} {axis}: {actual:.17g} vs {expected:.17g}")
        assert actual == pytest.approx(expected, rel=1e-10, abs=0.0), "SIGMA_ORACLE"
