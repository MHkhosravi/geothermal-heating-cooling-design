"""Cost model with exergy-based cost allocation."""

from dataclasses import dataclass

# Reference Economic Constants
REFERENCE_AMB_TEMP_C = 12.0  # Dead-state temperature T_0
DISTRICT_HEAT_TEMP_C = 100.0  # Heating supply temperature
DISTRICT_COOL_TEMP_C = 20.0  # Cooling supply temperature

GRID_ELECTRICITY_EUR_PER_MWH = 85.0
AUX_NATURAL_GAS_EUR_PER_MWH = 45.0
CARBON_TAX_EUR_PER_TONNE = 75.0
HEAT_TARIFF_EUR_PER_MWH = 75.0
COOL_TARIFF_EUR_PER_MWH = 60.0
WACC_DISCOUNT_RATE = 0.06
LIFETIME_YEARS = 30


@dataclass(frozen=True)
class PlantCapexBreakdown:
    """Itemized capital expenditure breakdown in million EUR."""

    drilling_and_wells_m_eur: float
    esp_pumps_m_eur: float
    surface_separator_gas_m_eur: float
    heat_exchangers_m_eur: float
    high_temp_heat_pump_m_eur: float
    absorption_chiller_m_eur: float
    electric_chiller_backup_m_eur: float
    chp_unit_m_eur: float
    backup_boiler_m_eur: float
    civil_piping_electrical_m_eur: float
    contingency_and_epc_m_eur: float
    total_capex_m_eur: float


@dataclass(frozen=True)
class PlantOpexBreakdown:
    """Itemized annual operating expenditure breakdown in million EUR."""

    fixed_om_m_eur: float
    well_workover_fund_m_eur: float
    grid_electricity_cost_m_eur: float
    auxiliary_gas_cost_m_eur: float
    total_opex_m_eur: float


@dataclass(frozen=True)
class EconomicEvaluationResult:
    """Cost, cash flow and allocation results."""

    capex: PlantCapexBreakdown
    opex: PlantOpexBreakdown
    annualized_capital_cost_m_eur: float
    annual_total_cost_m_eur: float
    exergy_heat_fraction: float
    exergy_cool_fraction: float
    lcoh_eur_per_mwh: float
    lcoc_eur_per_mwh: float
    annual_revenue_m_eur: float
    annual_net_cash_flow_m_eur: float
    npv_m_eur: float
    irr_pct: float
    simple_payback_years: float
    discounted_payback_years: float


class TechnoEconomicModel:
    """Bottom-up cost and cash flow model."""

    def __init__(
        self,
        wacc: float = WACC_DISCOUNT_RATE,
        lifetime_years: int = LIFETIME_YEARS,
        electricity_price_eur_per_mwh: float = GRID_ELECTRICITY_EUR_PER_MWH,
        gas_price_eur_per_mwh: float = AUX_NATURAL_GAS_EUR_PER_MWH,
    ) -> None:
        """Initialize economic parameters."""
        self.wacc = wacc
        self.lifetime_years = lifetime_years
        self.electricity_price = electricity_price_eur_per_mwh
        self.gas_price = gas_price_eur_per_mwh
        self.crf = (self.wacc * (1.0 + self.wacc) ** self.lifetime_years) / (
            (1.0 + self.wacc) ** self.lifetime_years - 1.0
        )

    def calculate_capex(
        self,
        num_doublets: int,
        depth_m: float = 2500.0,
        heat_pump_capacity_mwth: float = 16.0,
        absorption_cooling_capacity_mwcool: float = 6.0,
        electric_chiller_capacity_mwcool: float = 6.0,
        boiler_capacity_mwth: float = 20.0,
        chp_electrical_capacity_mwel: float = 1.5,
    ) -> PlantCapexBreakdown:
        """Calculate bottom-up itemized CAPEX based on European geothermal cost curves."""
        # Depth-dependent well drilling cost (TNO / Dutch benchmark: 2 wells per doublet)
        # Cost per well = 1.8 + 0.0018*z + 1.2e-6*z^2 million EUR
        well_depth_km = depth_m / 1000.0
        cost_per_well = 1.8 + (1.8 * well_depth_km) + (1.2 * (well_depth_km**2))
        drilling_wells = 2.0 * num_doublets * cost_per_well

        # Equipment itemized costs
        esp_pumps = num_doublets * 0.75
        gas_separator = 1.20 * (num_doublets**0.6)  # Economy of scale
        plate_hx = 0.035 * (num_doublets * 14.0)  # Sized for primary brine flow
        hthp = 0.35 * heat_pump_capacity_mwth
        abs_chiller = 0.32 * absorption_cooling_capacity_mwcool
        el_chiller = 0.15 * electric_chiller_capacity_mwcool
        boiler = 0.075 * boiler_capacity_mwth
        chp = 0.85 * chp_electrical_capacity_mwel

        subtotal_direct = (
            drilling_wells
            + esp_pumps
            + gas_separator
            + plate_hx
            + hthp
            + abs_chiller
            + el_chiller
            + boiler
            + chp
        )

        civil_piping = subtotal_direct * 0.12
        contingency_epc = (subtotal_direct + civil_piping) * 0.10
        total_capex = subtotal_direct + civil_piping + contingency_epc

        return PlantCapexBreakdown(
            drilling_and_wells_m_eur=round(drilling_wells, 2),
            esp_pumps_m_eur=round(esp_pumps, 2),
            surface_separator_gas_m_eur=round(gas_separator, 2),
            heat_exchangers_m_eur=round(plate_hx, 2),
            high_temp_heat_pump_m_eur=round(hthp, 2),
            absorption_chiller_m_eur=round(abs_chiller, 2),
            electric_chiller_backup_m_eur=round(el_chiller, 2),
            chp_unit_m_eur=round(chp, 2),
            backup_boiler_m_eur=round(boiler, 2),
            civil_piping_electrical_m_eur=round(civil_piping, 2),
            contingency_and_epc_m_eur=round(contingency_epc, 2),
            total_capex_m_eur=round(total_capex, 2),
        )

    def calculate_opex(
        self,
        total_capex_m_eur: float,
        num_doublets: int,
        net_electricity_gwh: float,
        aux_gas_consumed_gwh: float,
    ) -> PlantOpexBreakdown:
        """Calculate itemized annual OPEX."""
        fixed_om = total_capex_m_eur * 0.022
        well_workover_fund = num_doublets * 0.15
        el_cost = (net_electricity_gwh * 1000.0 * self.electricity_price) / 1e6
        gas_cost = (aux_gas_consumed_gwh * 1000.0 * self.gas_price) / 1e6
        total_opex = fixed_om + well_workover_fund + el_cost + gas_cost

        return PlantOpexBreakdown(
            fixed_om_m_eur=round(fixed_om, 3),
            well_workover_fund_m_eur=round(well_workover_fund, 3),
            grid_electricity_cost_m_eur=round(el_cost, 3),
            auxiliary_gas_cost_m_eur=round(gas_cost, 3),
            total_opex_m_eur=round(total_opex, 3),
        )

    def evaluate_project(
        self,
        capex: PlantCapexBreakdown,
        opex: PlantOpexBreakdown,
        heating_delivered_gwh: float,
        cooling_delivered_gwh: float,
    ) -> EconomicEvaluationResult:
        """Evaluate full project economics, exergy allocation, and 30-year discounted cash flow."""
        annualized_capex = capex.total_capex_m_eur * self.crf
        annual_total_cost = annualized_capex + opex.total_opex_m_eur

        # Exergy cost allocation (Carnot factors)
        t0_annual_k = REFERENCE_AMB_TEMP_C + 273.15  # 12 °C annual mean ambient
        t0_summer_k = 28.0 + 273.15  # 28 °C summer ambient rejection sink for cooling
        t_heat_k = DISTRICT_HEAT_TEMP_C + 273.15  # 100 °C (373.15 K)
        t_cool_k = DISTRICT_COOL_TEMP_C + 273.15  # 20 °C (293.15 K)

        # Carnot exergy factor for heat delivery above annual ambient
        theta_heat = 1.0 - (t0_annual_k / t_heat_k)  # 1 - 285.15/373.15 = 0.2358

        # Carnot refrigeration exergy factor for cooling delivery below summer ambient rejection sink:
        # Minimum mechanical work required to extract heat Q_cool at T_cool and reject to T_0,summer
        theta_cool = (t0_summer_k - t_cool_k) / t_cool_k  # (301.15 - 293.15)/293.15 = +0.02729 > 0

        exergy_heat_mwh = heating_delivered_gwh * 1000.0 * theta_heat
        exergy_cool_mwh = cooling_delivered_gwh * 1000.0 * theta_cool
        total_exergy_mwh = exergy_heat_mwh + exergy_cool_mwh

        omega_heat = exergy_heat_mwh / total_exergy_mwh if total_exergy_mwh > 0 else 0.85
        omega_cool = exergy_cool_mwh / total_exergy_mwh if total_exergy_mwh > 0 else 0.15

        # Levelized costs (EUR/MWh)
        heat_allocated_cost = annual_total_cost * 1e6 * omega_heat
        cool_allocated_cost = annual_total_cost * 1e6 * omega_cool

        lcoh = heat_allocated_cost / max(1.0, heating_delivered_gwh * 1000.0)
        lcoc = cool_allocated_cost / max(1.0, cooling_delivered_gwh * 1000.0)

        # Discounted cash flow
        annual_revenue = (
            (heating_delivered_gwh * 1000.0 * HEAT_TARIFF_EUR_PER_MWH)
            + (cooling_delivered_gwh * 1000.0 * COOL_TARIFF_EUR_PER_MWH)
        ) / 1e6

        net_cash_flow = annual_revenue - opex.total_opex_m_eur

        # NPV calculation
        pv_cash_flows = sum(
            net_cash_flow / ((1.0 + self.wacc) ** year)
            for year in range(1, self.lifetime_years + 1)
        )
        npv = pv_cash_flows - capex.total_capex_m_eur

        # Payback periods
        if net_cash_flow > 0:
            simple_payback = capex.total_capex_m_eur / net_cash_flow
            # Discounted payback
            cum_pv = 0.0
            discounted_payback = float(self.lifetime_years)
            for y in range(1, self.lifetime_years + 1):
                cum_pv += net_cash_flow / ((1.0 + self.wacc) ** y)
                if cum_pv >= capex.total_capex_m_eur:
                    discounted_payback = (
                        y
                        - 1.0
                        + (
                            capex.total_capex_m_eur
                            - (cum_pv - (net_cash_flow / ((1.0 + self.wacc) ** y)))
                        )
                        / (net_cash_flow / ((1.0 + self.wacc) ** y))
                    )
                    break
        else:
            simple_payback = 99.0
            discounted_payback = 99.0

        # Approximate IRR using bisection
        irr = self._calculate_irr(capex.total_capex_m_eur, net_cash_flow)

        return EconomicEvaluationResult(
            capex=capex,
            opex=opex,
            annualized_capital_cost_m_eur=round(annualized_capex, 2),
            annual_total_cost_m_eur=round(annual_total_cost, 2),
            exergy_heat_fraction=round(omega_heat, 4),
            exergy_cool_fraction=round(omega_cool, 4),
            lcoh_eur_per_mwh=round(lcoh, 2),
            lcoc_eur_per_mwh=round(lcoc, 2),
            annual_revenue_m_eur=round(annual_revenue, 2),
            annual_net_cash_flow_m_eur=round(net_cash_flow, 2),
            npv_m_eur=round(npv, 2),
            irr_pct=round(irr * 100.0, 2),
            simple_payback_years=round(simple_payback, 1),
            discounted_payback_years=round(discounted_payback, 1),
        )

    def _calculate_irr(self, capex: float, annual_cf: float) -> float:
        """Calculate project internal rate of return using bisection."""
        if annual_cf <= 0 or (annual_cf * self.lifetime_years) <= capex:
            return 0.0

        low, high = 0.0, 0.40
        for _ in range(50):
            mid = (low + high) / 2.0
            npv_mid = -capex + sum(
                annual_cf / ((1.0 + mid) ** t) for t in range(1, self.lifetime_years + 1)
            )
            if abs(npv_mid) < 1e-3:
                return mid
            if npv_mid > 0:
                low = mid
            else:
                high = mid
        return (low + high) / 2.0
