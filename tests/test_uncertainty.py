"""Unit tests for the Monte Carlo uncertainty quantification engine."""

from pathlib import Path

from geohack2026.demand import DemandProfile
from geohack2026.physics.uncertainty import MonteCarloEngine, MonteCarloResults


def test_monte_carlo_engine_sampling():
    engine = MonteCarloEngine(seed=42, num_samples=50)
    samples = engine.sample_parameters()

    assert len(samples) == 50
    assert "permeability_md" in samples.columns
    assert "gradient_c_per_km" in samples.columns
    assert "demand_scale" in samples.columns
    assert "electricity_price_eur" in samples.columns
    assert "gas_price_eur" in samples.columns

    # Check bounds
    assert samples["permeability_md"].min() > 50.0
    assert samples["gradient_c_per_km"].min() >= 25.0
    assert samples["gradient_c_per_km"].max() <= 36.0


def test_monte_carlo_simulation_execution():
    demand = DemandProfile.from_csv(
        Path("data/raw/GEMINI_Heating_Demand_Daily_2027.csv"),
        Path("data/raw/GEMINI_Cooling_Demand_Daily_2027.csv"),
    )

    # Fast test with 10 samples
    engine = MonteCarloEngine(seed=123, num_samples=10)
    res = engine.run_simulation(demand_profile=demand, num_doublets=2)

    assert isinstance(res, MonteCarloResults)
    assert res.num_samples == 10
    assert res.lcoh.p50 > 0.0
    assert res.lcoh.p10 <= res.lcoh.p50 <= res.lcoh.p90
    assert res.npv_m_eur.p10 <= res.npv_m_eur.p50 <= res.npv_m_eur.p90
    assert len(res.raw_samples_df) == 10
