"""Subsurface geothermal reservoir, doublet hydraulics, and well capacity models."""

import math
from dataclasses import dataclass

# Fixed Challenge Constants
RESERVOIR_DEPTH_M = 2500.0
RESERVOIR_THICKNESS_M = 100.0
GEOTHERMAL_GRADIENT_C_PER_KM = 30.0
SURFACE_REFERENCE_TEMP_C = 12.0
RESERVOIR_TEMP_C = SURFACE_REFERENCE_TEMP_C + (
    GEOTHERMAL_GRADIENT_C_PER_KM * RESERVOIR_DEPTH_M / 1000.0
)  # 87.0 C
RESERVOIR_PRESSURE_BAR = 250.0  # bar(g)
PERMEABILITY_MD = 200.0
BRINE_DENSITY_KG_M3 = 1030.0
BRINE_VISCOSITY_PA_S = 0.00040  # 0.40 mPa.s
BRINE_CP_J_KG_K = 4000.0  # Reference constant from briefing

GLR_NM3_PER_M3 = 0.8
CH4_MOL_FRACTION = 0.80
CO2_MOL_FRACTION = 0.20

MIN_DOUBLETS = 1
MAX_DOUBLETS = 3
MIN_FLOW_PER_DOUBLET_M3_H = 50.0
MAX_FLOW_PER_DOUBLET_M3_H = 300.0
MAX_BRINE_COOLING_DELTA_T_C = 40.0
PUMP_HYDRAULIC_EFFICIENCY = 0.70

CH4_LHV_MJ_PER_NM3 = 35.8  # Lower Heating Value of methane
SECONDS_PER_HOUR = 3600.0
WATTS_PER_MW = 1e6
JOULES_PER_MJ = 1e6
PA_PER_BAR = 1e5


@dataclass(frozen=True)
class SubsurfaceParameters:
    """Reservoir and fluid parameters specified in the challenge brief."""

    depth_m: float = RESERVOIR_DEPTH_M
    thickness_m: float = RESERVOIR_THICKNESS_M
    gradient_c_per_km: float = GEOTHERMAL_GRADIENT_C_PER_KM
    surface_temp_c: float = SURFACE_REFERENCE_TEMP_C
    reservoir_temp_c: float | None = None
    reservoir_pressure_bar: float = RESERVOIR_PRESSURE_BAR
    permeability_md: float = PERMEABILITY_MD
    brine_density_kg_m3: float = BRINE_DENSITY_KG_M3
    brine_viscosity_pa_s: float = BRINE_VISCOSITY_PA_S
    brine_cp_j_kg_k: float = BRINE_CP_J_KG_K
    glr_nm3_m3: float = GLR_NM3_PER_M3
    ch4_fraction: float = CH4_MOL_FRACTION
    co2_fraction: float = CO2_MOL_FRACTION

    def __post_init__(self) -> None:
        """Dynamically compute reservoir temperature from gradient if not provided."""
        if self.reservoir_temp_c is None:
            calc_temp = self.surface_temp_c + (self.gradient_c_per_km * self.depth_m / 1000.0)
            object.__setattr__(self, "reservoir_temp_c", calc_temp)


@dataclass(frozen=True)
class DoubletPerformance:
    """Operating state and outputs of a geothermal doublet configuration."""

    num_doublets: int
    flow_per_doublet_m3_h: float
    total_flow_m3_h: float
    total_mass_flow_kg_s: float
    brine_inlet_temp_c: float
    brine_outlet_temp_c: float
    brine_cooling_delta_t_c: float
    thermal_power_mwth: float
    pumping_power_mwel: float
    ch4_flow_nm3_h: float
    co2_flow_nm3_h: float
    ch4_fuel_power_mw: float


class DoubletSystem:
    """Geothermal doublet sizing, hydraulics, and energy yield calculation."""

    def __init__(
        self,
        num_doublets: int = 2,
        params: SubsurfaceParameters | None = None,
    ) -> None:
        """Initialize doublet system with doublet count and reservoir parameters."""
        if num_doublets < MIN_DOUBLETS or num_doublets > MAX_DOUBLETS:
            msg = f"Number of doublets must be between {MIN_DOUBLETS} and {MAX_DOUBLETS}, got {num_doublets}."
            raise ValueError(msg)
        self.num_doublets = num_doublets
        self.params = params or SubsurfaceParameters()

    def evaluate(
        self,
        flow_per_doublet_m3_h: float,
        delta_t_cooling_c: float = MAX_BRINE_COOLING_DELTA_T_C,
        wellhead_pressure_drop_bar: float | None = None,
        active_doublets: int | None = None,
    ) -> DoubletPerformance:
        """Evaluate thermal and hydraulic performance at given flow and cooling delta T."""
        n_act = self.num_doublets if active_doublets is None else active_doublets
        if n_act < 0 or n_act > self.num_doublets:
            msg = f"Active doublets must be between 0 and {self.num_doublets}, got {n_act}."
            raise ValueError(msg)

        if n_act == 0 or flow_per_doublet_m3_h == 0.0:
            t_inlet = (
                self.params.reservoir_temp_c if self.params.reservoir_temp_c is not None else 87.0
            )
            return DoubletPerformance(
                num_doublets=0,
                flow_per_doublet_m3_h=0.0,
                total_flow_m3_h=0.0,
                total_mass_flow_kg_s=0.0,
                brine_inlet_temp_c=round(t_inlet, 2),
                brine_outlet_temp_c=round(t_inlet, 2),
                brine_cooling_delta_t_c=0.0,
                thermal_power_mwth=0.0,
                pumping_power_mwel=0.0,
                ch4_flow_nm3_h=0.0,
                co2_flow_nm3_h=0.0,
                ch4_fuel_power_mw=0.0,
            )

        if flow_per_doublet_m3_h < 0.0:
            msg = f"Flow rate cannot be negative: {flow_per_doublet_m3_h}"
            raise ValueError(msg)

        if flow_per_doublet_m3_h > 0.0 and flow_per_doublet_m3_h < MIN_FLOW_PER_DOUBLET_M3_H:
            msg = (
                f"Flow rate {flow_per_doublet_m3_h} m3/h is below minimum stable flow "
                f"of {MIN_FLOW_PER_DOUBLET_M3_H} m3/h per active doublet."
            )
            raise ValueError(msg)

        if flow_per_doublet_m3_h > MAX_FLOW_PER_DOUBLET_M3_H:
            msg = (
                f"Flow rate {flow_per_doublet_m3_h} m3/h exceeds hard challenge cap "
                f"of {MAX_FLOW_PER_DOUBLET_M3_H} m3/h per doublet."
            )
            raise ValueError(msg)

        if delta_t_cooling_c > MAX_BRINE_COOLING_DELTA_T_C:
            msg = (
                f"Brine cooling delta T {delta_t_cooling_c} C exceeds hard challenge cap "
                f"of {MAX_BRINE_COOLING_DELTA_T_C} C."
            )
            raise ValueError(msg)

        if delta_t_cooling_c < 0.0:
            msg = f"Cooling delta T cannot be negative: {delta_t_cooling_c}"
            raise ValueError(msg)

        if wellhead_pressure_drop_bar is None:
            pi = self.calculate_productivity_index()
            # Dynamic reservoir drawdown + friction allowance
            drawdown_bar = flow_per_doublet_m3_h / max(0.1, pi)
            wellhead_pressure_drop_bar = drawdown_bar + 5.0

        total_flow_m3_h = n_act * flow_per_doublet_m3_h
        total_vol_flow_m3_s = total_flow_m3_h / SECONDS_PER_HOUR
        total_mass_flow_kg_s = total_vol_flow_m3_s * self.params.brine_density_kg_m3

        # Thermal power extracted from brine: Q = m_dot * cp * delta_T
        thermal_watts = total_mass_flow_kg_s * self.params.brine_cp_j_kg_k * delta_t_cooling_c
        thermal_power_mwth = thermal_watts / WATTS_PER_MW

        # Hydraulic pumping power: W = (Q * delta_P) / eta
        delta_p_pa = wellhead_pressure_drop_bar * PA_PER_BAR
        pump_power_watts = (total_vol_flow_m3_s * delta_p_pa) / PUMP_HYDRAULIC_EFFICIENCY
        pumping_power_mwel = pump_power_watts / WATTS_PER_MW

        # Associated gas production
        total_gas_nm3_h = total_flow_m3_h * self.params.glr_nm3_m3
        ch4_flow_nm3_h = total_gas_nm3_h * self.params.ch4_fraction
        co2_flow_nm3_h = total_gas_nm3_h * self.params.co2_fraction

        # Methane energy rate (MW of fuel LHV): (Nm3/h * MJ/Nm3) / (3600 s/h * 1 MW/MJ/s)
        ch4_fuel_power_mw = (ch4_flow_nm3_h * CH4_LHV_MJ_PER_NM3) / SECONDS_PER_HOUR

        t_inlet = self.params.reservoir_temp_c if self.params.reservoir_temp_c is not None else 87.0
        t_outlet = t_inlet - delta_t_cooling_c

        return DoubletPerformance(
            num_doublets=self.num_doublets,
            flow_per_doublet_m3_h=round(flow_per_doublet_m3_h, 3),
            total_flow_m3_h=round(total_flow_m3_h, 3),
            total_mass_flow_kg_s=round(total_mass_flow_kg_s, 3),
            brine_inlet_temp_c=round(t_inlet, 2),
            brine_outlet_temp_c=round(t_outlet, 2),
            brine_cooling_delta_t_c=round(delta_t_cooling_c, 2),
            thermal_power_mwth=round(thermal_power_mwth, 3),
            pumping_power_mwel=round(pumping_power_mwel, 3),
            ch4_flow_nm3_h=round(ch4_flow_nm3_h, 3),
            co2_flow_nm3_h=round(co2_flow_nm3_h, 3),
            ch4_fuel_power_mw=round(ch4_fuel_power_mw, 3),
        )

    def calculate_productivity_index(
        self,
        drainage_radius_m: float = 750.0,
        wellbore_radius_m: float = 0.108,  # 8.5 inch hole
        skin_factor: float = 0.0,
    ) -> float:
        """Calculate steady-state Darcy productivity index in (m3/h)/bar."""
        k_m2 = self.params.permeability_md * 9.869233e-16
        h_m = self.params.thickness_m
        mu_pa_s = self.params.brine_viscosity_pa_s

        geom_factor = math.log(drainage_radius_m / wellbore_radius_m) + skin_factor
        if geom_factor <= 0:
            msg = "Geometric factor log(re/rw) + s must be positive."
            raise ValueError(msg)

        # PI in (m3/s) / Pa
        pi_si = (2.0 * math.pi * k_m2 * h_m) / (mu_pa_s * geom_factor)
        # Convert to (m3/h) / bar: multiply by 3600 and by 1e5
        return float(pi_si * SECONDS_PER_HOUR * PA_PER_BAR)
