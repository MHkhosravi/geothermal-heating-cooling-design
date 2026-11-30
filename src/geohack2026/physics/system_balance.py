"""Daily energy and mass balance for the whole plant."""

from dataclasses import dataclass

from geohack2026.physics.cooling import CoolingPlant, CoolingPlantResult
from geohack2026.physics.heat_upgrade import (
    AuxiliaryBoiler,
    CHPUnit,
    IndustrialHeatPump,
)
from geohack2026.physics.subsurface import (
    BRINE_CP_J_KG_K,
    BRINE_DENSITY_KG_M3,
    MAX_BRINE_COOLING_DELTA_T_C,
    MAX_FLOW_PER_DOUBLET_M3_H,
    MIN_FLOW_PER_DOUBLET_M3_H,
    DoubletPerformance,
    DoubletSystem,
    SubsurfaceParameters,
)

DISTRICT_HEATING_SUPPLY_TEMP_C = 100.0
DISTRICT_COOLING_SUPPLY_TEMP_C = 20.0
DISTRICT_HEATING_RETURN_TEMP_C = 55.0
PINCH_POINT_MIN_DELTA_T_C = 5.0
CO2_EMISSION_FACTOR_GAS_KG_PER_MWH = 202.0  # kg CO2/MWh natural gas LHV
GRID_EMISSION_FACTOR_KG_PER_MWH = 250.0  # kg CO2/MWh grid electricity


@dataclass(frozen=True)
class DailySystemState:
    """Plant state for one day."""

    date: str
    heating_demand_mwth: float
    cooling_demand_mwcool: float
    doublets_active: int
    brine_flow_per_doublet_m3_h: float
    total_brine_flow_m3_h: float
    brine_inlet_temp_c: float
    brine_outlet_temp_c: float
    brine_cooling_delta_t_c: float
    geothermal_heat_extracted_mwth: float
    geothermal_direct_hx_mwth: float
    heat_pump_thermal_mwth: float
    heat_pump_electricity_mwel: float
    heat_pump_cop: float
    chp_thermal_mwth: float
    chp_electricity_mwel: float
    boiler_thermal_mwth: float
    boiler_fuel_mw: float
    heating_delivered_mwth: float
    heating_supply_temp_c: float
    cooling_plant: CoolingPlantResult
    esp_pumping_electricity_mwel: float
    net_electricity_consumed_mwel: float
    total_gas_consumed_mw: float
    daily_co2_emissions_tonnes: float
    constraints_satisfied: bool


class IntegratedSystem:
    """Integrated geothermal heating, heat upgrade, and cooling system."""

    def __init__(
        self,
        num_doublets: int = 2,
        absorption_cooling_capacity_mwcool: float = 6.0,
        heat_pump_cop_carnot_factor: float = 0.50,
        chp_thermal_eff: float = 0.50,
        chp_electrical_eff: float = 0.35,
        boiler_eff: float = 0.92,
        subsurface_params: SubsurfaceParameters | None = None,
    ) -> None:
        """Initialize integrated system configuration."""
        self.num_doublets = num_doublets
        self.subsurface_params = subsurface_params or SubsurfaceParameters()
        self.doublets = DoubletSystem(num_doublets=num_doublets, params=self.subsurface_params)
        self.heat_pump = IndustrialHeatPump(
            eta_carnot=heat_pump_cop_carnot_factor,
            target_temp_c=DISTRICT_HEATING_SUPPLY_TEMP_C,
        )
        self.chp = CHPUnit(
            thermal_efficiency=chp_thermal_eff,
            electrical_efficiency=chp_electrical_eff,
        )
        self.boiler = AuxiliaryBoiler(efficiency=boiler_eff)
        self.cooling_plant = CoolingPlant(
            absorption_capacity_mwcool=absorption_cooling_capacity_mwcool,
        )

    def simulate_day(  # noqa: PLR0915
        self,
        date_str: str,
        heating_demand_mwth: float,
        cooling_demand_mwcool: float,
        is_maintenance: bool = False,
        active_doublets: int | None = None,
    ) -> DailySystemState:
        """Simulate one daily time step and solve the coupled energy balances.

        Implements merit-order thermodynamic dispatch:
        1. Direct counterflow geothermal heat exchange (preheat up to pinch limit).
        2. Geothermal absorption cooling (if cooling demand exists).
        3. High-temperature industrial heat pump (HTHP) on residual brine effluent.
        4. Co-produced on-site biogas CHP (for residual thermal deficits & parasitic offset).
        5. Peaking auxiliary boiler (only on extreme weather peaks or outages).
        """
        # Determine number of active doublets
        if active_doublets is not None:
            n_active = active_doublets
        elif is_maintenance:
            # During maintenance one doublet is offline
            n_active = max(0, self.num_doublets - 1)
        else:
            n_active = self.num_doublets

        # No active doublet, or no demand
        if n_active == 0 or (heating_demand_mwth == 0.0 and cooling_demand_mwcool == 0.0):
            return self._dispatch_backup_only(date_str, heating_demand_mwth, cooling_demand_mwcool)

        # Brine flow
        total_thermal_needed = heating_demand_mwth + (cooling_demand_mwcool / 0.70)
        delta_t_brine_max = MAX_BRINE_COOLING_DELTA_T_C
        specific_heat_vol = (BRINE_DENSITY_KG_M3 * BRINE_CP_J_KG_K * delta_t_brine_max) / (
            3600.0 * 1e6
        )
        flow_needed_m3_h = total_thermal_needed / specific_heat_vol

        flow_per_doublet = flow_needed_m3_h / n_active
        flow_per_doublet = max(flow_per_doublet, MIN_FLOW_PER_DOUBLET_M3_H)
        flow_per_doublet = min(flow_per_doublet, MAX_FLOW_PER_DOUBLET_M3_H)

        doublet_perf: DoubletPerformance = self.doublets.evaluate(
            flow_per_doublet_m3_h=flow_per_doublet,
            delta_t_cooling_c=delta_t_brine_max,
            active_doublets=n_active,
        )
        total_geo_heat_capacity = doublet_perf.thermal_power_mwth

        # Cooling
        cooling_res = self.cooling_plant.evaluate(
            demand_mwcool=cooling_demand_mwcool,
            available_geothermal_heat_mwth=total_geo_heat_capacity * 0.40
            if cooling_demand_mwcool > 0
            else 0.0,
        )
        geo_heat_for_heating = max(
            0.0, total_geo_heat_capacity - cooling_res.absorption_heat_consumed_mwth
        )

        # Heating 1: direct heat exchanger preheat
        t_preheat_max = min(80.0, doublet_perf.brine_inlet_temp_c - PINCH_POINT_MIN_DELTA_T_C)
        t_preheat_max = max(DISTRICT_HEATING_RETURN_TEMP_C, t_preheat_max)
        preheat_fraction = (t_preheat_max - DISTRICT_HEATING_RETURN_TEMP_C) / (
            DISTRICT_HEATING_SUPPLY_TEMP_C - DISTRICT_HEATING_RETURN_TEMP_C
        )
        target_preheat_mwth = min(heating_demand_mwth, heating_demand_mwth * preheat_fraction)

        # Enforce cold-end approach: T_brine_hx_out >= T_district_return + PINCH_POINT_MIN_DELTA_T_C (60 °C)
        brine_cp_vol = (BRINE_DENSITY_KG_M3 * BRINE_CP_J_KG_K) / (3600.0 * 1e6)
        max_hx_cold_end = max(
            0.0,
            doublet_perf.total_flow_m3_h
            * brine_cp_vol
            * (
                doublet_perf.brine_inlet_temp_c
                - (DISTRICT_HEATING_RETURN_TEMP_C + PINCH_POINT_MIN_DELTA_T_C)
            ),
        )
        direct_hx_mwth = min(geo_heat_for_heating, target_preheat_mwth, max_hx_cold_end)

        # Heating 2: heat pump
        remaining_heat_needed = max(0.0, heating_demand_mwth - direct_hx_mwth)
        remaining_geo_heat = max(0.0, geo_heat_for_heating - direct_hx_mwth)

        brine_delta_t_hx = direct_hx_mwth / max(0.001, doublet_perf.total_flow_m3_h * brine_cp_vol)
        brine_hx_out_temp = max(
            DISTRICT_HEATING_RETURN_TEMP_C + PINCH_POINT_MIN_DELTA_T_C,
            doublet_perf.brine_inlet_temp_c - brine_delta_t_hx,
        )
        hp_source_temp = max(47.0, min(80.0, (brine_hx_out_temp + 47.0) / 2.0))

        t_hot_k = DISTRICT_HEATING_SUPPLY_TEMP_C + 273.15
        t_src_k = hp_source_temp + 273.15
        cop_est = max(2.0, self.heat_pump.eta_carnot * (t_hot_k / max(5.0, t_hot_k - t_src_k)))

        max_hp_th_from_geo = remaining_geo_heat * (cop_est / max(1.01, cop_est - 1.0))
        hp_th_target = min(remaining_heat_needed, max_hp_th_from_geo)

        hp_res = self.heat_pump.evaluate(
            thermal_output_mwth=hp_th_target,
            source_temp_c=hp_source_temp,
        )

        # Geothermal heat balance and brine outlet temperature
        actual_geo_extracted = (
            direct_hx_mwth
            + cooling_res.absorption_heat_consumed_mwth
            + hp_res.evaporator_heat_absorbed_mwth
        )
        actual_delta_t = actual_geo_extracted / max(
            0.001, doublet_perf.total_flow_m3_h * brine_cp_vol
        )
        actual_delta_t = min(MAX_BRINE_COOLING_DELTA_T_C, max(0.0, actual_delta_t))
        brine_outlet_temp = doublet_perf.brine_inlet_temp_c - actual_delta_t

        # Heating 3: CHP on co-produced gas
        residual_deficit = max(0.0, remaining_heat_needed - hp_res.thermal_output_mwth)
        chp_fuel_available = doublet_perf.ch4_fuel_power_mw
        chp_th_target = min(residual_deficit, chp_fuel_available * self.chp.thermal_efficiency)
        chp_fuel_consumed = (
            chp_th_target / self.chp.thermal_efficiency if self.chp.thermal_efficiency > 0 else 0.0
        )
        chp_res = self.chp.evaluate(fuel_input_mw=chp_fuel_consumed)

        # Heating 4: peaking boiler
        boiler_heat = max(0.0, residual_deficit - chp_res.thermal_output_mwth)
        boiler_th, boiler_fuel = self.boiler.evaluate(boiler_heat)

        # Totals
        total_delivered_heat = (
            direct_hx_mwth + hp_res.thermal_output_mwth + chp_res.thermal_output_mwth + boiler_th
        )

        total_power_consumed = (
            doublet_perf.pumping_power_mwel
            + hp_res.electrical_input_mwel
            + cooling_res.total_electricity_consumed_mwel
        )
        net_electricity = total_power_consumed - chp_res.electrical_output_mwel
        total_gas = chp_fuel_consumed + boiler_fuel

        daily_gas_mwh = total_gas * 24.0
        daily_grid_mwh = max(0.0, net_electricity) * 24.0
        co2_gas = (daily_gas_mwh * CO2_EMISSION_FACTOR_GAS_KG_PER_MWH) / 1000.0
        co2_grid = (daily_grid_mwh * GRID_EMISSION_FACTOR_KG_PER_MWH) / 1000.0
        total_co2_tonnes = co2_gas + co2_grid

        # Checks
        ok = (
            doublet_perf.flow_per_doublet_m3_h >= MIN_FLOW_PER_DOUBLET_M3_H
            and doublet_perf.flow_per_doublet_m3_h <= MAX_FLOW_PER_DOUBLET_M3_H
            and actual_delta_t <= MAX_BRINE_COOLING_DELTA_T_C + 1e-4
            and abs(total_delivered_heat - heating_demand_mwth) < 1e-2
            and abs(cooling_res.total_cooling_delivered_mwcool - cooling_demand_mwcool) < 1e-2
        )

        return DailySystemState(
            date=date_str,
            heating_demand_mwth=round(heating_demand_mwth, 3),
            cooling_demand_mwcool=round(cooling_demand_mwcool, 3),
            doublets_active=n_active,
            brine_flow_per_doublet_m3_h=doublet_perf.flow_per_doublet_m3_h,
            total_brine_flow_m3_h=doublet_perf.total_flow_m3_h,
            brine_inlet_temp_c=round(doublet_perf.brine_inlet_temp_c, 2),
            brine_outlet_temp_c=round(brine_outlet_temp, 2),
            brine_cooling_delta_t_c=round(actual_delta_t, 2),
            geothermal_heat_extracted_mwth=round(actual_geo_extracted, 3),
            geothermal_direct_hx_mwth=round(direct_hx_mwth, 3),
            heat_pump_thermal_mwth=hp_res.thermal_output_mwth,
            heat_pump_electricity_mwel=hp_res.electrical_input_mwel,
            heat_pump_cop=hp_res.cop,
            chp_thermal_mwth=chp_res.thermal_output_mwth,
            chp_electricity_mwel=chp_res.electrical_output_mwel,
            boiler_thermal_mwth=round(boiler_th, 3),
            boiler_fuel_mw=round(boiler_fuel, 3),
            heating_delivered_mwth=round(total_delivered_heat, 3),
            heating_supply_temp_c=DISTRICT_HEATING_SUPPLY_TEMP_C,
            cooling_plant=cooling_res,
            esp_pumping_electricity_mwel=doublet_perf.pumping_power_mwel,
            net_electricity_consumed_mwel=round(net_electricity, 3),
            total_gas_consumed_mw=round(total_gas, 3),
            daily_co2_emissions_tonnes=round(total_co2_tonnes, 2),
            constraints_satisfied=ok,
        )

    def _dispatch_backup_only(
        self,
        date_str: str,
        heating_demand_mwth: float,
        cooling_demand_mwcool: float,
    ) -> DailySystemState:
        """Dispatch auxiliary boiler and electric compression chiller during full doublet turnaround.

        The boiler and electric chiller take the full demand.
        """
        boiler_th, boiler_fuel = self.boiler.evaluate(heating_demand_mwth)
        cooling_res = self.cooling_plant.evaluate(
            demand_mwcool=cooling_demand_mwcool,
            available_geothermal_heat_mwth=0.0,
        )

        net_electricity = cooling_res.total_electricity_consumed_mwel
        total_gas = boiler_fuel

        daily_gas_mwh = total_gas * 24.0
        daily_grid_mwh = max(0.0, net_electricity) * 24.0
        co2_gas = (daily_gas_mwh * CO2_EMISSION_FACTOR_GAS_KG_PER_MWH) / 1000.0
        co2_grid = (daily_grid_mwh * GRID_EMISSION_FACTOR_KG_PER_MWH) / 1000.0
        total_co2_tonnes = co2_gas + co2_grid

        t_res = (
            self.subsurface_params.reservoir_temp_c
            if self.subsurface_params.reservoir_temp_c is not None
            else 87.0
        )
        return DailySystemState(
            date=date_str,
            heating_demand_mwth=round(heating_demand_mwth, 3),
            cooling_demand_mwcool=round(cooling_demand_mwcool, 3),
            doublets_active=0,
            brine_flow_per_doublet_m3_h=0.0,
            total_brine_flow_m3_h=0.0,
            brine_inlet_temp_c=round(t_res, 2),
            brine_outlet_temp_c=round(t_res, 2),
            brine_cooling_delta_t_c=0.0,
            geothermal_heat_extracted_mwth=0.0,
            geothermal_direct_hx_mwth=0.0,
            heat_pump_thermal_mwth=0.0,
            heat_pump_electricity_mwel=0.0,
            heat_pump_cop=0.0,
            chp_thermal_mwth=0.0,
            chp_electricity_mwel=0.0,
            boiler_thermal_mwth=round(boiler_th, 3),
            boiler_fuel_mw=round(boiler_fuel, 3),
            heating_delivered_mwth=round(boiler_th, 3),
            heating_supply_temp_c=DISTRICT_HEATING_SUPPLY_TEMP_C,
            cooling_plant=cooling_res,
            esp_pumping_electricity_mwel=0.0,
            net_electricity_consumed_mwel=round(net_electricity, 3),
            total_gas_consumed_mw=round(total_gas, 3),
            daily_co2_emissions_tonnes=round(total_co2_tonnes, 2),
            constraints_satisfied=True,
        )
