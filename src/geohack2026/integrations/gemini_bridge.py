"""Connect to the GEMINI simulator and add the extra components."""

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

# Use the local GEMINI checkout if there is one
EXTERNAL_GEMINI_SRC = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "external"
    / "gemini-geothermal-suite-open"
    / "src"
)
if str(EXTERNAL_GEMINI_SRC) not in sys.path and EXTERNAL_GEMINI_SRC.exists():
    sys.path.insert(0, str(EXTERNAL_GEMINI_SRC))

try:
    from gemini_model.heatpump.heatpump_basic import HeatpumpBasic
    from gemini_model.model_abstract import StaticModel
    from gemini_simulator.project_loader import build_project
    from gemini_simulator.registry import COMPONENT_REGISTRY

    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    COMPONENT_REGISTRY = {}  # type: ignore[assignment]
    StaticModel = object


class AbsorptionChillerModel(StaticModel):
    """Single-effect LiBr-H2O Absorption Chiller model for GEMINI simulator."""

    def __init__(self) -> None:
        """Initialize absorption chiller model parameters."""
        self.parameters: dict[str, Any] = {
            "cop_thermal": 0.70,
            "cop_aux_electrical": 50.0,
            "chilled_water_temp_c": 20.0,
        }
        self.output: dict[str, Any] = {}

    def update_parameters(self, parameters: Mapping[str, Any]) -> None:
        """Update model parameters."""
        for key, val in parameters.items():
            self.parameters[key] = val

    def calculate_output(self, u: Mapping[str, Any], x: Any = None) -> None:
        """Calculate cooling output, heat consumption, and electrical consumption."""
        del x
        heat_input_w = u.get("heat_input_w", 0.0)
        cop_th = self.parameters["cop_thermal"]
        cop_el = self.parameters["cop_aux_electrical"]

        cooling_w = heat_input_w * cop_th
        aux_el_w = cooling_w / cop_el if cop_el > 0 else 0.0

        self.output["cooling_power_w"] = cooling_w
        self.output["cooling_power_mw"] = cooling_w / 1e6
        self.output["heat_consumed_w"] = heat_input_w
        self.output["heat_consumed_mw"] = heat_input_w / 1e6
        self.output["aux_electricity_w"] = aux_el_w
        self.output["aux_electricity_mw"] = aux_el_w / 1e6
        self.output["chilled_water_temp_c"] = self.parameters["chilled_water_temp_c"]


class DistrictHeatingNetworkModel(StaticModel):
    """District heating network interface model verifying 100 C delivery."""

    def __init__(self) -> None:
        """Initialize district heating network parameters."""
        self.parameters: dict[str, Any] = {
            "required_supply_temp_c": 100.0,
            "return_temp_c": 55.0,
        }
        self.output: dict[str, Any] = {}

    def update_parameters(self, parameters: Mapping[str, Any]) -> None:
        """Update parameters."""
        for key, val in parameters.items():
            self.parameters[key] = val

    def calculate_output(self, u: Mapping[str, Any], x: Any = None) -> None:
        """Record delivered temperature and power, and verify compliance."""
        del x
        supply_t = u.get("temperature_in", 0.0)
        flow_m3s = u.get("flow_rate", 0.0)
        heat_delivered_w = u.get("heat_delivered_w", 0.0)

        required_t = self.parameters["required_supply_temp_c"]
        compliant = abs(supply_t - required_t) <= 1.0

        self.output["delivered_supply_temp_c"] = supply_t
        self.output["delivered_heat_w"] = heat_delivered_w
        self.output["delivered_heat_mw"] = heat_delivered_w / 1e6
        self.output["flow_rate_m3s"] = flow_m3s
        self.output["compliant"] = compliant


def register_gemini_extensions() -> None:
    """Register custom and extended component models into GEMINI registry."""
    if not HAS_GEMINI:
        return

    reg = cast("dict[str, Any]", COMPONENT_REGISTRY)
    if "heat_pump" not in reg:
        reg["heat_pump"] = HeatpumpBasic

    if "absorption_chiller" not in reg:
        reg["absorption_chiller"] = AbsorptionChillerModel

    if "district_heating_network" not in reg:
        reg["district_heating_network"] = DistrictHeatingNetworkModel


# Auto-register on import
register_gemini_extensions()


@dataclass(frozen=True)
class GeminiSimulationResult:
    """Outputs from running a GEMINI plant configuration."""

    solver_status: str
    component_outputs: dict[str, dict[str, Any]]
    total_thermal_power_mw: float
    total_electrical_consumption_mw: float


def load_and_run_gemini_plant(project_data: dict[str, Any] | str | Path) -> GeminiSimulationResult:
    """Load a plant JSON into GEMINI solver and execute steady-state simulation."""
    if not HAS_GEMINI:
        msg = "GEMINI simulator is not installed or available."
        raise RuntimeError(msg)

    if isinstance(project_data, (str, Path)):
        with Path(project_data).open("r", encoding="utf-8") as f:
            project_dict = json.load(f)
    else:
        project_dict = project_data

    solver = build_project(project_dict)
    solver.run()

    component_outputs = {}
    for name, comp in solver.components.items():
        component_outputs[name] = dict(getattr(comp, "output", {}))

    th_power = 0.0
    el_power = 0.0
    for outputs in component_outputs.values():
        if "power_th" in outputs:
            th_power += float(outputs["power_th"]) / 1e6
        elif "Thermal_production" in outputs:
            th_power += float(outputs["Thermal_production"]) / 1e6
        if "power_el" in outputs:
            el_power += float(outputs["power_el"]) / 1e6
        elif "electrical_consumption" in outputs:
            el_power += float(outputs["electrical_consumption"]) / 1e6

    return GeminiSimulationResult(
        solver_status="SUCCESS",
        component_outputs=component_outputs,
        total_thermal_power_mw=round(th_power, 3),
        total_electrical_consumption_mw=round(el_power, 3),
    )
