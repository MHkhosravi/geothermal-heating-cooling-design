"""Unit tests for geothermal physics, subsurface, heat upgrade, and cooling models."""

import pytest

from geohack2026.physics.cooling import CoolingPlant
from geohack2026.physics.heat_upgrade import (
    AuxiliaryBoiler,
    CHPUnit,
    IndustrialHeatPump,
)
from geohack2026.physics.subsurface import (
    MAX_BRINE_COOLING_DELTA_T_C,
    MAX_FLOW_PER_DOUBLET_M3_H,
    DoubletSystem,
    SubsurfaceParameters,
)
from geohack2026.physics.system_balance import IntegratedSystem


def test_subsurface_parameters_and_temperature():
    params = SubsurfaceParameters()
    assert params.depth_m == 2500.0
    assert params.gradient_c_per_km == 30.0
    assert params.surface_temp_c == 12.0
    assert params.reservoir_temp_c == 87.0
    assert params.brine_density_kg_m3 == 1030.0
    assert params.brine_viscosity_pa_s == 0.00040
    assert params.brine_cp_j_kg_k == 4000.0


def test_doublet_system_capacity_and_bounds():
    doublets = DoubletSystem(num_doublets=2)

    # Max flow test: 300 m3/h per doublet, 40 C cooling
    perf = doublets.evaluate(flow_per_doublet_m3_h=300.0, delta_t_cooling_c=40.0)
    assert perf.total_flow_m3_h == 600.0
    assert perf.brine_inlet_temp_c == 87.0
    assert perf.brine_outlet_temp_c == 47.0
    assert perf.brine_cooling_delta_t_c == 40.0
    # Q = m_dot * cp * delta_T = (600 * 1030 / 3600) * 4000 * 40 / 1e6 = 27.467 MWth
    assert round(perf.thermal_power_mwth, 2) == 27.47
    # Fuel power: 600 * 0.8 * 0.8 * 35.8 / 3600 = 3.819 MW
    assert round(perf.ch4_fuel_power_mw, 2) == 3.82

    # Flow bounds validation
    with pytest.raises(ValueError, match="is below minimum stable flow"):
        doublets.evaluate(flow_per_doublet_m3_h=30.0)

    with pytest.raises(ValueError, match="exceeds hard challenge cap"):
        doublets.evaluate(flow_per_doublet_m3_h=350.0)

    with pytest.raises(ValueError, match="Brine cooling delta T"):
        doublets.evaluate(flow_per_doublet_m3_h=200.0, delta_t_cooling_c=45.0)


def test_doublet_productivity_index():
    doublets = DoubletSystem(num_doublets=1)
    pi = doublets.calculate_productivity_index(drainage_radius_m=750.0, skin_factor=0.0)
    assert pi > 10.0  # (m3/h)/bar


def test_industrial_heat_pump():
    hp = IndustrialHeatPump(eta_carnot=0.50, target_temp_c=100.0)
    cop = hp.calculate_cop(source_temp_c=75.0)
    # T_h = 373.15, delta_T = 25.0 => COP_ideal = 14.926 => COP = 7.463
    assert round(cop, 2) == 7.46

    res = hp.evaluate(thermal_output_mwth=10.0, source_temp_c=75.0)
    assert res.thermal_output_mwth == 10.0
    assert round(res.electrical_input_mwel, 2) == round(10.0 / cop, 2)
    assert round(res.evaporator_heat_absorbed_mwth + res.electrical_input_mwel, 2) == 10.0

    # Zero heat output edge case
    zero_res = hp.evaluate(thermal_output_mwth=0.0, source_temp_c=75.0)
    assert zero_res.thermal_output_mwth == 0.0
    assert zero_res.electrical_input_mwel == 0.0


def test_chp_and_boiler():
    chp = CHPUnit(thermal_efficiency=0.50, electrical_efficiency=0.35)
    res = chp.evaluate(fuel_input_mw=4.0)
    assert res.thermal_output_mwth == 2.0
    assert res.electrical_output_mwel == 1.4

    boiler = AuxiliaryBoiler(efficiency=0.92)
    th, fuel = boiler.evaluate(required_thermal_mwth=4.6)
    assert th == 4.6
    assert round(fuel, 2) == 5.0


def test_cooling_plant():
    plant = CoolingPlant(absorption_capacity_mwcool=6.0, absorption_cop=0.70, electric_cop=5.0)

    # 1. Zero cooling
    zero_cool = plant.evaluate(demand_mwcool=0.0, available_geothermal_heat_mwth=10.0)
    assert zero_cool.total_cooling_delivered_mwcool == 0.0

    # 2. Pure absorption (4 MWcool with 10 MWth heat available)
    pure_abs = plant.evaluate(demand_mwcool=4.0, available_geothermal_heat_mwth=10.0)
    assert pure_abs.total_cooling_delivered_mwcool == 4.0
    assert pure_abs.absorption_cooling_mwcool == 4.0
    assert pure_abs.electric_chiller_cooling_mwcool == 0.0
    assert round(pure_abs.absorption_heat_consumed_mwth, 2) == round(4.0 / 0.70, 2)

    # 3. Peak cooling (10 MWcool: 6 MW absorption + 4 MW electric)
    peak_cool = plant.evaluate(demand_mwcool=10.0, available_geothermal_heat_mwth=15.0)
    assert peak_cool.total_cooling_delivered_mwcool == 10.0
    assert peak_cool.absorption_cooling_mwcool == 6.0
    assert peak_cool.electric_chiller_cooling_mwcool == 4.0
    assert peak_cool.electric_chiller_electricity_mwel == 4.0 / 5.0


def test_integrated_system_simulation():
    system = IntegratedSystem(num_doublets=2, absorption_cooling_capacity_mwcool=6.0)

    # Winter peak heating day
    winter_state = system.simulate_day(
        date_str="2027-01-28",
        heating_demand_mwth=30.0,
        cooling_demand_mwcool=0.0,
    )
    assert winter_state.constraints_satisfied
    assert winter_state.heating_delivered_mwth == 30.0
    assert winter_state.heating_supply_temp_c == 100.0
    assert winter_state.brine_cooling_delta_t_c <= MAX_BRINE_COOLING_DELTA_T_C
    assert winter_state.brine_flow_per_doublet_m3_h <= MAX_FLOW_PER_DOUBLET_M3_H

    # Summer peak cooling day
    summer_state = system.simulate_day(
        date_str="2027-07-19",
        heating_demand_mwth=2.673,
        cooling_demand_mwcool=10.0,
    )
    assert summer_state.constraints_satisfied
    assert summer_state.cooling_plant.total_cooling_delivered_mwcool == 10.0
    assert summer_state.cooling_plant.chilled_water_supply_temp_c == 20.0
    assert summer_state.heating_delivered_mwth == 2.673

    # Maintenance day
    maint_state = system.simulate_day(
        date_str="2027-05-15",
        heating_demand_mwth=0.0,
        cooling_demand_mwcool=0.0,
        is_maintenance=True,
    )
    assert maint_state.doublets_active == 0
    assert maint_state.total_brine_flow_m3_h == 0.0
    assert maint_state.constraints_satisfied
