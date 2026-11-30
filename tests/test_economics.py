"""Unit tests for techno-economic models and thermodynamic exergy allocation."""

from geohack2026.physics.economics import (
    PlantCapexBreakdown,
    PlantOpexBreakdown,
    TechnoEconomicModel,
)


def test_techno_economic_capex_and_opex():
    model = TechnoEconomicModel()

    # 1 doublet plant
    capex_1 = model.calculate_capex(num_doublets=1, depth_m=2500.0)
    assert isinstance(capex_1, PlantCapexBreakdown)
    assert capex_1.total_capex_m_eur > 20.0
    assert capex_1.drilling_and_wells_m_eur > 15.0

    # 2 doublet plant
    capex_2 = model.calculate_capex(num_doublets=2, depth_m=2500.0)
    assert capex_2.total_capex_m_eur > capex_1.total_capex_m_eur

    # OPEX
    opex_2 = model.calculate_opex(
        total_capex_m_eur=capex_2.total_capex_m_eur,
        num_doublets=2,
        net_electricity_gwh=2.5,
        aux_gas_consumed_gwh=3.5,
    )
    assert isinstance(opex_2, PlantOpexBreakdown)
    assert opex_2.total_opex_m_eur > 1.0


def test_exergy_cost_allocation_and_project_evaluation():
    model = TechnoEconomicModel()
    capex = model.calculate_capex(num_doublets=2)
    opex = model.calculate_opex(
        total_capex_m_eur=capex.total_capex_m_eur,
        num_doublets=2,
        net_electricity_gwh=2.0,
        aux_gas_consumed_gwh=1.0,
    )

    res = model.evaluate_project(
        capex=capex,
        opex=opex,
        heating_delivered_gwh=111.0,
        cooling_delivered_gwh=26.0,
    )

    # Exergy fraction check: heating + cooling fractions must sum to 1.0
    assert round(res.exergy_heat_fraction + res.exergy_cool_fraction, 4) == 1.0000
    assert res.exergy_heat_fraction > 0.90  # High-temp heat has much higher Carnot quality factor
    assert res.exergy_cool_fraction < 0.10

    # Levelized costs
    assert res.lcoh_eur_per_mwh > 20.0
    assert res.lcoh_eur_per_mwh < 100.0
    assert res.lcoc_eur_per_mwh > 0.0

    # Project DCF
    assert res.annual_revenue_m_eur > 0.0
    assert res.npv_m_eur > 0.0
    assert res.irr_pct > 6.0
    assert res.simple_payback_years < 30.0
