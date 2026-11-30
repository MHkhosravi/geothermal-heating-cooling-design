"""Unit tests for GEMINI simulator integration bridge."""

from geohack2026.integrations.gemini_bridge import (
    HAS_GEMINI,
    AbsorptionChillerModel,
    DistrictHeatingNetworkModel,
    load_and_run_gemini_plant,
    register_gemini_extensions,
)


def test_gemini_extensions_registration():
    if not HAS_GEMINI:
        return
    register_gemini_extensions()
    from gemini_simulator.registry import COMPONENT_REGISTRY

    assert "heat_pump" in COMPONENT_REGISTRY
    assert "absorption_chiller" in COMPONENT_REGISTRY
    assert "district_heating_network" in COMPONENT_REGISTRY


def test_absorption_chiller_model():
    chiller = AbsorptionChillerModel()
    chiller.update_parameters({"cop_thermal": 0.72})
    chiller.calculate_output({"heat_input_w": 1e7})

    assert chiller.output["cooling_power_w"] == 7.2e6
    assert chiller.output["cooling_power_mw"] == 7.2
    assert chiller.output["heat_consumed_mw"] == 10.0


def test_district_heating_network_model():
    net = DistrictHeatingNetworkModel()
    net.update_parameters({"required_supply_temp_c": 100.0})

    # Compliant case (100 C)
    net.calculate_output({"temperature_in": 100.0, "heat_delivered_w": 2e7, "flow_rate": 0.1})
    assert net.output["compliant"]
    assert net.output["delivered_supply_temp_c"] == 100.0
    assert net.output["delivered_heat_mw"] == 20.0

    # Non-compliant case (85 C)
    net.calculate_output({"temperature_in": 85.0, "heat_delivered_w": 2e7, "flow_rate": 0.1})
    assert not net.output["compliant"]


def test_load_and_run_gemini_plant():
    if not HAS_GEMINI:
        return

    # Small test plant using native GEMINI components
    plant_data = {
        "components": {
            "boiler": {
                "type": "boiler",
                "parameters": {
                    "caloric_value": 5e7,
                    "efficiency_factor": 0.9,
                    "gas_emission_factor": 56.6,
                },
            },
            "chiller": {
                "type": "absorption_chiller",
                "parameters": {"cop_thermal": 0.70},
            },
        },
        "boundary_inputs": [
            {"component": "boiler", "key": "gas_flow_rate", "value": 0.05},
            {"component": "boiler", "key": "water_flow_rate", "value": 0.05},
            {"component": "boiler", "key": "temperature_in", "value": 55.0},
            {"component": "chiller", "key": "heat_input_w", "value": 5e6},
        ],
        "connections": [],
    }

    res = load_and_run_gemini_plant(plant_data)
    assert res.solver_status == "SUCCESS"
    assert "boiler" in res.component_outputs
    assert "chiller" in res.component_outputs
    assert res.total_thermal_power_mw > 0.0
