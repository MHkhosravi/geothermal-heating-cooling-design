"""Heat upgrade models: Heat pump, Combined Heat & Power (CHP), and Boiler."""

from dataclasses import dataclass

KELVIN_OFFSET = 273.15
DEFAULT_CARNOT_EFFICIENCY = 0.50
DEFAULT_CHP_THERMAL_EFFICIENCY = 0.50
DEFAULT_CHP_ELECTRICAL_EFFICIENCY = 0.35
DEFAULT_BOILER_EFFICIENCY = 0.92
DISTRICT_SUPPLY_TEMP_C = 100.0


@dataclass(frozen=True)
class HeatPumpResult:
    """Performance results of industrial high-temperature heat pump."""

    cop: float
    source_temp_in_c: float
    target_temp_out_c: float
    thermal_output_mwth: float
    evaporator_heat_absorbed_mwth: float
    electrical_input_mwel: float


@dataclass(frozen=True)
class CHPResult:
    """Performance results of combined heat and power unit."""

    fuel_input_mw: float
    thermal_output_mwth: float
    electrical_output_mwel: float
    thermal_efficiency: float
    electrical_efficiency: float


@dataclass(frozen=True)
class HeatUpgradeSummary:
    """Combined summary of geothermal heat extraction and upgrade to 100 C."""

    geothermal_direct_mwth: float
    heat_pump_mwth: float
    heat_pump_mwel: float
    chp_thermal_mwth: float
    chp_electrical_mwel: float
    boiler_mwth: float
    boiler_fuel_mw: float
    total_thermal_delivered_mwth: float
    district_supply_temp_c: float
    net_external_electricity_mwel: float
    total_fuel_consumed_mw: float


class IndustrialHeatPump:
    """High-temperature water-water heat pump based on Carnot efficiency."""

    def __init__(
        self,
        eta_carnot: float = DEFAULT_CARNOT_EFFICIENCY,
        target_temp_c: float = DISTRICT_SUPPLY_TEMP_C,
    ) -> None:
        """Initialize heat pump with Carnot efficiency factor and target output temperature."""
        if eta_carnot <= 0.0 or eta_carnot > 1.0:
            msg = f"Carnot efficiency must be in (0, 1], got {eta_carnot}."
            raise ValueError(msg)
        self.eta_carnot = eta_carnot
        self.target_temp_c = target_temp_c

    def calculate_cop(self, source_temp_c: float) -> float:
        """Calculate thermodynamic COP for lifting from source_temp_c to target_temp_c."""
        if source_temp_c >= self.target_temp_c:
            msg = (
                f"Source temperature ({source_temp_c} C) must be below "
                f"target temperature ({self.target_temp_c} C)."
            )
            raise ValueError(msg)

        t_hot_k = self.target_temp_c + KELVIN_OFFSET
        t_source_k = source_temp_c + KELVIN_OFFSET
        delta_t = t_hot_k - t_source_k

        cop_ideal = t_hot_k / delta_t
        return float(self.eta_carnot * cop_ideal)

    def evaluate(
        self,
        thermal_output_mwth: float,
        source_temp_c: float,
    ) -> HeatPumpResult:
        """Evaluate electrical input and evaporator heat for a required thermal output."""
        if thermal_output_mwth < 0.0:
            msg = f"Thermal output cannot be negative: {thermal_output_mwth}"
            raise ValueError(msg)

        if thermal_output_mwth == 0.0:
            return HeatPumpResult(
                cop=0.0,
                source_temp_in_c=source_temp_c,
                target_temp_out_c=self.target_temp_c,
                thermal_output_mwth=0.0,
                evaporator_heat_absorbed_mwth=0.0,
                electrical_input_mwel=0.0,
            )

        cop = self.calculate_cop(source_temp_c)
        electrical_input_mwel = thermal_output_mwth / cop
        evaporator_heat = thermal_output_mwth - electrical_input_mwel

        return HeatPumpResult(
            cop=round(cop, 3),
            source_temp_in_c=round(source_temp_c, 2),
            target_temp_out_c=round(self.target_temp_c, 2),
            thermal_output_mwth=round(thermal_output_mwth, 3),
            evaporator_heat_absorbed_mwth=round(evaporator_heat, 3),
            electrical_input_mwel=round(electrical_input_mwel, 3),
        )


class CHPUnit:
    """Gas-fired combined heat and power unit using separated geothermal gas."""

    def __init__(
        self,
        thermal_efficiency: float = DEFAULT_CHP_THERMAL_EFFICIENCY,
        electrical_efficiency: float = DEFAULT_CHP_ELECTRICAL_EFFICIENCY,
    ) -> None:
        """Initialize CHP with thermal and electrical efficiencies."""
        total_eff = thermal_efficiency + electrical_efficiency
        if total_eff > 1.0 or thermal_efficiency <= 0.0 or electrical_efficiency <= 0.0:
            msg = f"Combined efficiency must be <= 1.0, got {total_eff}."
            raise ValueError(msg)
        self.thermal_efficiency = thermal_efficiency
        self.electrical_efficiency = electrical_efficiency

    def evaluate(self, fuel_input_mw: float) -> CHPResult:
        """Evaluate thermal and electrical outputs from fuel input rate."""
        if fuel_input_mw < 0.0:
            msg = f"Fuel input cannot be negative: {fuel_input_mw}"
            raise ValueError(msg)

        th_out = fuel_input_mw * self.thermal_efficiency
        el_out = fuel_input_mw * self.electrical_efficiency

        return CHPResult(
            fuel_input_mw=round(fuel_input_mw, 3),
            thermal_output_mwth=round(th_out, 3),
            electrical_output_mwel=round(el_out, 3),
            thermal_efficiency=self.thermal_efficiency,
            electrical_efficiency=self.electrical_efficiency,
        )


class AuxiliaryBoiler:
    """Auxiliary gas boiler for peak heating boost."""

    def __init__(self, efficiency: float = DEFAULT_BOILER_EFFICIENCY) -> None:
        """Initialize boiler with thermal efficiency."""
        if efficiency <= 0.0 or efficiency > 1.0:
            msg = f"Boiler efficiency must be in (0, 1], got {efficiency}."
            raise ValueError(msg)
        self.efficiency = efficiency

    def evaluate(self, required_thermal_mwth: float) -> tuple[float, float]:
        """Return (thermal_output_mwth, fuel_input_mw)."""
        if required_thermal_mwth < 0.0:
            msg = f"Required heat cannot be negative: {required_thermal_mwth}"
            raise ValueError(msg)
        fuel_mw = required_thermal_mwth / self.efficiency
        return round(required_thermal_mwth, 3), round(fuel_mw, 3)
