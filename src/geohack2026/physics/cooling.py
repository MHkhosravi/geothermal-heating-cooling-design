"""District cooling models: Single-effect Absorption Chiller and Electric Chiller."""

from dataclasses import dataclass

DEFAULT_ABSORPTION_COP_THERMAL = 0.70
DEFAULT_ABSORPTION_COP_ELECTRICAL = 50.0  # auxiliary solution pump power
DEFAULT_ELECTRIC_CHILLER_COP = 5.0
DISTRICT_COOLING_SUPPLY_TEMP_C = 20.0
DISTRICT_COOLING_RETURN_TEMP_C = 26.0  # Delta T = 6.0 K return for high-temperature radiant cooling


@dataclass(frozen=True)
class AbsorptionChillerResult:
    """Operating results of single-effect LiBr/H2O absorption chiller."""

    cooling_output_mwcool: float
    thermal_heat_input_mwth: float
    auxiliary_electricity_mwel: float
    cop_thermal: float
    chilled_water_temp_c: float


@dataclass(frozen=True)
class ElectricChillerResult:
    """Operating results of vapor-compression electric chiller."""

    cooling_output_mwcool: float
    electrical_input_mwel: float
    heat_rejected_mwth: float
    cop_electrical: float
    chilled_water_temp_c: float


@dataclass(frozen=True)
class CoolingPlantResult:
    """Combined performance of hybrid geothermal absorption and electric cooling plant."""

    total_cooling_delivered_mwcool: float
    chilled_water_supply_temp_c: float
    absorption_cooling_mwcool: float
    absorption_heat_consumed_mwth: float
    absorption_aux_electricity_mwel: float
    electric_chiller_cooling_mwcool: float
    electric_chiller_electricity_mwel: float
    total_electricity_consumed_mwel: float
    total_geothermal_heat_used_mwth: float


class AbsorptionChiller:
    """Single-effect water/lithium-bromide absorption chiller driven by geothermal heat."""

    def __init__(
        self,
        cop_thermal: float = DEFAULT_ABSORPTION_COP_THERMAL,
        cop_aux_electrical: float = DEFAULT_ABSORPTION_COP_ELECTRICAL,
        chilled_water_temp_c: float = DISTRICT_COOLING_SUPPLY_TEMP_C,
    ) -> None:
        """Initialize absorption chiller with thermal COP and auxiliary electrical factor."""
        if cop_thermal <= 0.0 or cop_thermal > 1.2:
            msg = f"Single-effect absorption COP should be in (0, 1.2], got {cop_thermal}."
            raise ValueError(msg)
        self.cop_thermal = cop_thermal
        self.cop_aux_electrical = cop_aux_electrical
        self.chilled_water_temp_c = chilled_water_temp_c

    def evaluate(self, cooling_output_mwcool: float) -> AbsorptionChillerResult:
        """Evaluate required geothermal driving heat and auxiliary pumping electricity."""
        if cooling_output_mwcool < 0.0:
            msg = f"Cooling output cannot be negative: {cooling_output_mwcool}"
            raise ValueError(msg)

        if cooling_output_mwcool == 0.0:
            return AbsorptionChillerResult(
                cooling_output_mwcool=0.0,
                thermal_heat_input_mwth=0.0,
                auxiliary_electricity_mwel=0.0,
                cop_thermal=self.cop_thermal,
                chilled_water_temp_c=self.chilled_water_temp_c,
            )

        q_heat_in = cooling_output_mwcool / self.cop_thermal
        p_el_aux = cooling_output_mwcool / self.cop_aux_electrical

        return AbsorptionChillerResult(
            cooling_output_mwcool=round(cooling_output_mwcool, 3),
            thermal_heat_input_mwth=round(q_heat_in, 3),
            auxiliary_electricity_mwel=round(p_el_aux, 4),
            cop_thermal=self.cop_thermal,
            chilled_water_temp_c=self.chilled_water_temp_c,
        )


class ElectricChiller:
    """High-efficiency vapor-compression chiller for peak cooling."""

    def __init__(
        self,
        cop_electrical: float = DEFAULT_ELECTRIC_CHILLER_COP,
        chilled_water_temp_c: float = DISTRICT_COOLING_SUPPLY_TEMP_C,
    ) -> None:
        """Initialize electric chiller with COP and supply temperature."""
        if cop_electrical <= 0.0:
            msg = f"Electric chiller COP must be positive, got {cop_electrical}."
            raise ValueError(msg)
        self.cop_electrical = cop_electrical
        self.chilled_water_temp_c = chilled_water_temp_c

    def evaluate(self, cooling_output_mwcool: float) -> ElectricChillerResult:
        """Evaluate electricity consumption and heat rejection for cooling output."""
        if cooling_output_mwcool < 0.0:
            msg = f"Cooling output cannot be negative: {cooling_output_mwcool}"
            raise ValueError(msg)

        if cooling_output_mwcool == 0.0:
            return ElectricChillerResult(
                cooling_output_mwcool=0.0,
                electrical_input_mwel=0.0,
                heat_rejected_mwth=0.0,
                cop_electrical=self.cop_electrical,
                chilled_water_temp_c=self.chilled_water_temp_c,
            )

        p_el = cooling_output_mwcool / self.cop_electrical
        q_rejected = cooling_output_mwcool + p_el

        return ElectricChillerResult(
            cooling_output_mwcool=round(cooling_output_mwcool, 3),
            electrical_input_mwel=round(p_el, 3),
            heat_rejected_mwth=round(q_rejected, 3),
            cop_electrical=self.cop_electrical,
            chilled_water_temp_c=self.chilled_water_temp_c,
        )


class CoolingPlant:
    """Hybrid cooling plant prioritizing geothermal absorption with electric chiller backup."""

    def __init__(
        self,
        absorption_capacity_mwcool: float = 6.0,
        absorption_cop: float = DEFAULT_ABSORPTION_COP_THERMAL,
        electric_cop: float = DEFAULT_ELECTRIC_CHILLER_COP,
    ) -> None:
        """Initialize hybrid cooling plant with absorption capacity and equipment COPs."""
        self.absorption_capacity_mwcool = absorption_capacity_mwcool
        self.absorption_chiller = AbsorptionChiller(cop_thermal=absorption_cop)
        self.electric_chiller = ElectricChiller(cop_electrical=electric_cop)

    def evaluate(
        self,
        demand_mwcool: float,
        available_geothermal_heat_mwth: float,
    ) -> CoolingPlantResult:
        """Dispatch cooling demand between geothermal absorption and electric chiller."""
        if demand_mwcool <= 0.0:
            return CoolingPlantResult(
                total_cooling_delivered_mwcool=0.0,
                chilled_water_supply_temp_c=DISTRICT_COOLING_SUPPLY_TEMP_C,
                absorption_cooling_mwcool=0.0,
                absorption_heat_consumed_mwth=0.0,
                absorption_aux_electricity_mwel=0.0,
                electric_chiller_cooling_mwcool=0.0,
                electric_chiller_electricity_mwel=0.0,
                total_electricity_consumed_mwel=0.0,
                total_geothermal_heat_used_mwth=0.0,
            )

        # Max cooling absorption can provide given available heat and capacity
        max_abs_from_heat = available_geothermal_heat_mwth * self.absorption_chiller.cop_thermal
        abs_target = min(demand_mwcool, self.absorption_capacity_mwcool, max_abs_from_heat)

        abs_result = self.absorption_chiller.evaluate(abs_target)

        # Remainder met by electric chiller
        remaining_demand = max(0.0, demand_mwcool - abs_result.cooling_output_mwcool)
        el_result = self.electric_chiller.evaluate(remaining_demand)

        total_cooling = abs_result.cooling_output_mwcool + el_result.cooling_output_mwcool
        total_electricity = abs_result.auxiliary_electricity_mwel + el_result.electrical_input_mwel

        return CoolingPlantResult(
            total_cooling_delivered_mwcool=round(total_cooling, 3),
            chilled_water_supply_temp_c=DISTRICT_COOLING_SUPPLY_TEMP_C,
            absorption_cooling_mwcool=abs_result.cooling_output_mwcool,
            absorption_heat_consumed_mwth=abs_result.thermal_heat_input_mwth,
            absorption_aux_electricity_mwel=abs_result.auxiliary_electricity_mwel,
            electric_chiller_cooling_mwcool=el_result.cooling_output_mwcool,
            electric_chiller_electricity_mwel=el_result.electrical_input_mwel,
            total_electricity_consumed_mwel=round(total_electricity, 4),
            total_geothermal_heat_used_mwth=abs_result.thermal_heat_input_mwth,
        )
