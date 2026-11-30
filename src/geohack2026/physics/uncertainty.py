"""Monte Carlo uncertainty analysis."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from geohack2026.demand import DemandProfile
from geohack2026.physics.economics import TechnoEconomicModel
from geohack2026.physics.subsurface import SubsurfaceParameters
from geohack2026.physics.system_balance import IntegratedSystem


@dataclass(frozen=True)
class MonteCarloMetrics:
    """Statistical summary percentiles for an uncertain KPI."""

    p10: float
    p50: float
    p90: float
    mean: float
    std: float
    min_val: float
    max_val: float


@dataclass(frozen=True)
class MonteCarloResults:
    """Results of an N-sample Monte Carlo run."""

    num_samples: int
    lcoh: MonteCarloMetrics
    lcoc: MonteCarloMetrics
    npv_m_eur: MonteCarloMetrics
    annual_co2_tonnes: MonteCarloMetrics
    system_cop: MonteCarloMetrics
    raw_samples_df: pd.DataFrame


class MonteCarloEngine:
    """Samples subsurface, demand and price inputs and simulates each case."""

    def __init__(
        self,
        seed: int = 42,
        num_samples: int = 1000,
    ) -> None:
        """Initialize Monte Carlo engine with reproducible seed."""
        self.seed = seed
        self.num_samples = num_samples
        self.rng = np.random.default_rng(seed)

    def sample_parameters(self) -> pd.DataFrame:
        """Draw samples for the uncertain parameters."""
        # Permeability: LogNormal with median 200 mD, sigma = 0.25 (spread approx 120 - 320 mD)
        mu_ln_k = math.log(200.0)
        k_samples = self.rng.lognormal(mean=mu_ln_k, sigma=0.25, size=self.num_samples)

        # Geothermal gradient: Normal with mean 30 C/km, sigma = 1.5 C/km (spread approx 26 - 34 C/km)
        grad_samples = self.rng.normal(loc=30.0, scale=1.5, size=self.num_samples)
        grad_samples = np.clip(grad_samples, 25.0, 36.0)

        # Demand scaling factor: Normal with mean 1.0, sigma = 0.08 (+/- 16% 95% CI)
        demand_samples = self.rng.normal(loc=1.0, scale=0.08, size=self.num_samples)
        demand_samples = np.clip(demand_samples, 0.75, 1.25)

        # Electricity price: Normal mean 85 EUR/MWh, sigma = 12 EUR/MWh
        el_price_samples = self.rng.normal(loc=85.0, scale=12.0, size=self.num_samples)
        el_price_samples = np.clip(el_price_samples, 50.0, 130.0)

        # Gas price: Normal mean 45 EUR/MWh, sigma = 8 EUR/MWh
        gas_price_samples = self.rng.normal(loc=45.0, scale=8.0, size=self.num_samples)
        gas_price_samples = np.clip(gas_price_samples, 25.0, 75.0)

        return pd.DataFrame(
            {
                "permeability_md": k_samples,
                "gradient_c_per_km": grad_samples,
                "demand_scale": demand_samples,
                "electricity_price_eur": el_price_samples,
                "gas_price_eur": gas_price_samples,
            }
        )

    def run_simulation(
        self,
        demand_profile: DemandProfile,
        num_doublets: int = 2,
    ) -> MonteCarloResults:
        """Run full Monte Carlo simulation campaign across all samples."""
        param_df = self.sample_parameters()
        sample_results = []

        # Extract representative annual demand series
        daily_df = demand_profile.df.copy()
        h_demand_base = daily_df["heating_demand_MWth"].to_numpy()
        c_demand_base = daily_df["cooling_demand_MWcool"].to_numpy()

        for idx, row in param_df.iterrows():
            k_val = float(row["permeability_md"])
            grad_val = float(row["gradient_c_per_km"])
            dem_scale = float(row["demand_scale"])
            el_price = float(row["electricity_price_eur"])
            gas_price = float(row["gas_price_eur"])

            sub_params = SubsurfaceParameters(
                permeability_md=k_val,
                gradient_c_per_km=grad_val,
            )

            system = IntegratedSystem(
                num_doublets=num_doublets,
                subsurface_params=sub_params,
            )
            econ_model = TechnoEconomicModel(
                electricity_price_eur_per_mwh=el_price,
                gas_price_eur_per_mwh=gas_price,
            )

            # Annual energy integration across 365 days
            tot_heat_del = 0.0
            tot_cool_del = 0.0
            tot_gas_mwh = 0.0
            tot_el_mwh = 0.0
            tot_co2 = 0.0

            # Daily dispatch over the full year
            for day_idx in range(365):
                h_dem = float(h_demand_base[day_idx] * dem_scale)
                c_dem = float(c_demand_base[day_idx] * dem_scale)
                d_str = f"2027-day-{day_idx + 1}"

                # Staggered maintenance: each doublet undergoes 35 days of turnaround
                # Window 1 (days 121-155): Doublet 1 turnaround, Doublet 2 active
                # Window 2 (days 156-190): Doublet 2 turnaround, Doublet 1 active
                if 121 <= day_idx <= 155 or 156 <= day_idx <= 190:
                    n_act = max(1, num_doublets - 1)
                else:
                    n_act = num_doublets

                state = system.simulate_day(
                    date_str=d_str,
                    heating_demand_mwth=h_dem,
                    cooling_demand_mwcool=c_dem,
                    active_doublets=n_act,
                )

                tot_heat_del += state.heating_delivered_mwth * 24.0
                tot_cool_del += state.cooling_plant.total_cooling_delivered_mwcool * 24.0
                tot_gas_mwh += state.total_gas_consumed_mw * 24.0
                tot_el_mwh += state.net_electricity_consumed_mwel * 24.0
                tot_co2 += state.daily_co2_emissions_tonnes

            capex = econ_model.calculate_capex(num_doublets=num_doublets, depth_m=2500.0)
            opex = econ_model.calculate_opex(
                total_capex_m_eur=capex.total_capex_m_eur,
                num_doublets=num_doublets,
                net_electricity_gwh=tot_el_mwh / 1000.0,
                aux_gas_consumed_gwh=tot_gas_mwh / 1000.0,
            )
            econ_res = econ_model.evaluate_project(
                capex=capex,
                opex=opex,
                heating_delivered_gwh=tot_heat_del / 1000.0,
                cooling_delivered_gwh=tot_cool_del / 1000.0,
            )

            cop_sys = (tot_heat_del + tot_cool_del) / max(1.0, tot_el_mwh + tot_gas_mwh)

            sample_results.append(
                {
                    "sample_id": int(str(idx)),
                    "permeability_md": k_val,
                    "gradient_c_per_km": grad_val,
                    "demand_scale": dem_scale,
                    "electricity_price": el_price,
                    "gas_price": gas_price,
                    "lcoh_eur_per_mwh": econ_res.lcoh_eur_per_mwh,
                    "lcoc_eur_per_mwh": econ_res.lcoc_eur_per_mwh,
                    "npv_m_eur": econ_res.npv_m_eur,
                    "annual_co2_tonnes": tot_co2,
                    "system_cop": cop_sys,
                }
            )

        res_df = pd.DataFrame(sample_results)

        def _calc_metrics(series: pd.Series) -> MonteCarloMetrics:
            return MonteCarloMetrics(
                p10=round(float(np.percentile(series, 10)), 2),
                p50=round(float(np.percentile(series, 50)), 2),
                p90=round(float(np.percentile(series, 90)), 2),
                mean=round(float(np.mean(series)), 2),
                std=round(float(np.std(series)), 2),
                min_val=round(float(np.min(series)), 2),
                max_val=round(float(np.max(series)), 2),
            )

        return MonteCarloResults(
            num_samples=self.num_samples,
            lcoh=_calc_metrics(res_df["lcoh_eur_per_mwh"]),
            lcoc=_calc_metrics(res_df["lcoc_eur_per_mwh"]),
            npv_m_eur=_calc_metrics(res_df["npv_m_eur"]),
            annual_co2_tonnes=_calc_metrics(res_df["annual_co2_tonnes"]),
            system_cop=_calc_metrics(res_df["system_cop"]),
            raw_samples_df=res_df,
        )
