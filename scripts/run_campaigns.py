"""Run the annual simulations, sensitivity sweeps, Monte Carlo and figures."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geohack2026.agent.orchestrator import GeoDesignAgent, OptimizationKPIs
from geohack2026.config import load_design
from geohack2026.demand import DemandProfile
from geohack2026.integrations.gemini_bridge import load_and_run_gemini_plant
from geohack2026.models import BoundaryInput, ComponentSpec, PlantDesign
from geohack2026.physics.economics import (
    TechnoEconomicModel,
)
from geohack2026.physics.subsurface import SubsurfaceParameters
from geohack2026.physics.system_balance import IntegratedSystem
from geohack2026.physics.uncertainty import MonteCarloEngine, MonteCarloResults


def record_agent_trace_and_validations(
    agent: GeoDesignAgent, base_dir: Path, _demand: DemandProfile
) -> None:
    """Log example requests, validations and repair runs for the agent trace."""
    print("--- 1. Recording Agentic Safety Interceptions and Dialogue Trace ---")
    # 1. Missing parameter prompts
    agent.handle_user_prompt("Please design a geothermal system for me.")
    agent.handle_user_prompt("Build a geothermal system")
    agent.handle_user_prompt("Design reservoir demand supply")

    # 2. Hard challenge cap violations
    agent.handle_user_prompt(
        "Design 1 doublet at 450 m3/h with 111 GWh demand, 2500m reservoir, 100 C supply."
    )
    agent.handle_user_prompt("Design 2 doublets at 450 m³/h per doublet with 111 GWh demand.")
    agent.handle_user_prompt("Design 1 doublet at 300.5 m3/h with 111 GWh demand.")
    agent.handle_user_prompt("Design 6 doublets with 111 GWh demand and 100 C supply.")
    agent.handle_user_prompt(
        "Design 2 doublets with 60 C cooling, 111 GWh demand, and 100 C supply."
    )

    # 3. Dynamic Component Synthesis
    agent.synthesize_component_model(
        "HighTemperatureHeatPump",
        {"cop": 4.15, "refrigerant": "R1233zd(E)", "max_temp_c": 110.0},
    )
    agent.synthesize_component_model(
        "AbsorptionChiller",
        {"cop_thermal": 0.70, "working_pair": "H2O-LiBr", "generator_temp_c": 85.0},
    )
    agent.synthesize_component_model(
        "DefectiveChiller",
        {"cop": -5.0},
    )

    # Valid proposals
    agent.handle_user_prompt(
        "Optimize a low capex 1 doublet design for 111 GWh demand at 100 C supply and 2500m reservoir."
    )
    agent.handle_user_prompt(
        "Design reference heating system for 111 GWh annual demand at 100 C supply and 2500m reservoir."
    )
    agent.handle_user_prompt(
        "Design an ultra low carbon 3 doublet system for 111 GWh demand at 100 C supply and 2500m reservoir."
    )

    print("--- 2. Executing Deterministic 4-Tier Validation on Candidates ---")
    for c_path in sorted((base_dir / "configs" / "challenge").glob("candidate_*.json")):
        design = load_design(c_path)
        report = agent.validate_candidate(design)
        print(f"Validated {c_path.name}: ok={report.ok}")

    print("--- 3. Executing Upstream GEMINI Platform Digital Twin Solvers ---")
    for c_path in sorted((base_dir / "configs" / "challenge").glob("candidate_*.json")):
        gem_res = load_and_run_gemini_plant(c_path)
        print(
            f"GEMINI Digital Twin Solver [{c_path.name}]: status={gem_res.solver_status}, "
            f"thermal_power_mw={gem_res.total_thermal_power_mw:.2f} MW, "
            f"electrical_mw={gem_res.total_electrical_consumption_mw:.2f} MW"
        )

    print("--- 4. Demonstrating Autonomous Reflection & Self-Correction Loop ---")
    cand_b = load_design(base_dir / "configs" / "challenge" / "candidate_b_2doublets.json")
    bad_boundary = []
    for b in cand_b.boundary_inputs:
        if "flow" in b.key.lower():
            bad_boundary.append(BoundaryInput(component=b.component, key=b.key, value=380.0))
        else:
            bad_boundary.append(b)
    over_flow_design = PlantDesign(
        metadata={"name": "Candidate B (Over-Flow 380 m3/h Initial)"},
        components=cand_b.components,
        boundary_inputs=tuple(bad_boundary),
        connections=cand_b.connections,
        source_path=cand_b.source_path,
    )
    _repaired, rep_report, rep_log = agent.optimize_design_with_reflection(over_flow_design)
    print(
        f"Autonomous Self-Correction (Boundary Inputs): ok={rep_report.ok}, iterations={len(rep_log)}"
    )

    # Episode 2: Component Parameter Violation (450 m3/h flow and 0.85 pump efficiency)
    bad_components = {}
    for c_name, c_spec in cand_b.components.items():
        p_dict = dict(c_spec.parameters)
        if "producer" in c_name.lower():
            p_dict["max_flow_rate_m3h"] = 450.0
            p_dict["pump_efficiency"] = 0.85
        bad_components[c_name] = ComponentSpec(
            name=c_spec.name,
            component_type=c_spec.component_type,
            parameters=p_dict,
        )
    param_viol_design = PlantDesign(
        metadata={"name": "Candidate B (Component Flow 450 m3/h & Pump Eff 0.85)"},
        components=bad_components,
        boundary_inputs=cand_b.boundary_inputs,
        connections=cand_b.connections,
        source_path=cand_b.source_path,
    )
    _repaired2, rep_report2, rep_log2 = agent.optimize_design_with_reflection(param_viol_design)
    print(
        f"Autonomous Self-Correction (Component Params): ok={rep_report2.ok}, iterations={len(rep_log2)}"
    )


def simulate_candidates(
    op_df: pd.DataFrame, maint_df: pd.DataFrame, runs_dir: Path
) -> tuple[list[OptimizationKPIs], dict[str, pd.DataFrame]]:
    """Simulate candidates A, B and C over the full year."""
    candidate_specs = [
        ("Candidate A (1 Doublet)", 1, 2.5),
        ("Candidate B (2 Doublets Reference)", 2, 5.8),
        ("Candidate C (3 Doublets)", 3, 8.0),
    ]

    all_kpis: list[OptimizationKPIs] = []
    timeseries_dict: dict[str, pd.DataFrame] = {}

    for name, doublets_count, abs_cap in candidate_specs:
        print(f"Running simulation for {name}...")
        system = IntegratedSystem(
            num_doublets=doublets_count,
            absorption_cooling_capacity_mwcool=abs_cap,
        )

        daily_records = []
        tot_heat_dem = 0.0
        tot_heat_del = 0.0
        tot_cool_dem = 0.0
        tot_cool_del = 0.0
        tot_geo = 0.0
        tot_gas = 0.0
        tot_el = 0.0
        tot_co2 = 0.0

        full_df = pd.concat([op_df, maint_df]).sort_values("date").reset_index(drop=True)

        for i, row in full_df.iterrows():
            d_str = str(row["date"].strftime("%Y-%m-%d"))
            h_dem = float(row["heating_demand_MWth"])
            c_dem = float(row["cooling_demand_MWcool"])

            # Maintenance windows per doublet (330 operating days each)
            if doublets_count == 1:
                is_maint = 126 <= i <= 160
                n_act = 0 if is_maint else 1
            elif doublets_count == 2:
                # D1 turnaround (days 121-155), D2 turnaround (days 156-190)
                is_maint = (121 <= i <= 155) or (156 <= i <= 190)
                n_act = 1 if is_maint else 2
            elif doublets_count == 3:
                # D1 (105-139), D2 (140-174), D3 (175-209)
                is_maint = (105 <= i <= 139) or (140 <= i <= 174) or (175 <= i <= 209)
                n_act = 2 if is_maint else 3
            else:
                is_maint = False
                n_act = doublets_count

            state = system.simulate_day(d_str, h_dem, c_dem, active_doublets=n_act)

            rec = {
                "date": d_str,
                "is_maintenance": is_maint,
                "heating_demand_mwth": h_dem,
                "cooling_demand_mwcool": c_dem,
                "doublets_active": state.doublets_active,
                "brine_flow_per_doublet_m3h": state.brine_flow_per_doublet_m3_h,
                "total_brine_flow_m3h": state.total_brine_flow_m3_h,
                "brine_cooling_delta_t_c": state.brine_cooling_delta_t_c,
                "geothermal_extracted_mwth": state.geothermal_heat_extracted_mwth,
                "direct_hx_mwth": state.geothermal_direct_hx_mwth,
                "heat_pump_thermal_mwth": state.heat_pump_thermal_mwth,
                "heat_pump_el_mwel": state.heat_pump_electricity_mwel,
                "chp_thermal_mwth": state.chp_thermal_mwth,
                "chp_el_mwel": state.chp_electricity_mwel,
                "boiler_thermal_mwth": state.boiler_thermal_mwth,
                "boiler_fuel_mw": state.boiler_fuel_mw,
                "heating_delivered_mwth": state.heating_delivered_mwth,
                "cooling_delivered_mwcool": state.cooling_plant.total_cooling_delivered_mwcool,
                "absorption_cooling_mwcool": state.cooling_plant.absorption_cooling_mwcool,
                "electric_cooling_mwcool": state.cooling_plant.electric_chiller_cooling_mwcool,
                "net_electricity_mwel": state.net_electricity_consumed_mwel,
                "total_gas_consumed_mw": state.total_gas_consumed_mw,
                "co2_tonnes": state.daily_co2_emissions_tonnes,
                "constraints_satisfied": state.constraints_satisfied,
            }
            daily_records.append(rec)

            tot_heat_dem += h_dem * 24.0
            tot_heat_del += state.heating_delivered_mwth * 24.0
            tot_cool_dem += c_dem * 24.0
            tot_cool_del += state.cooling_plant.total_cooling_delivered_mwcool * 24.0
            tot_geo += state.geothermal_heat_extracted_mwth * 24.0
            tot_gas += state.total_gas_consumed_mw * 24.0
            tot_el += state.net_electricity_consumed_mwel * 24.0
            tot_co2 += state.daily_co2_emissions_tonnes

        ts_df = pd.DataFrame(daily_records)
        ts_df["date"] = pd.to_datetime(ts_df["date"])
        ts_df = ts_df.sort_values("date").reset_index(drop=True)
        slug = f"candidate_{chr(ord('a') + doublets_count - 1)}"
        ts_df.to_csv(runs_dir / f"{slug}_daily_timeseries.csv", index=False)
        timeseries_dict[slug] = ts_df

        # Economics
        econ_model = TechnoEconomicModel()
        capex = econ_model.calculate_capex(
            num_doublets=doublets_count,
            depth_m=2500.0,
            heat_pump_capacity_mwth=8.0 * doublets_count,
            absorption_cooling_capacity_mwcool=abs_cap,
            electric_chiller_capacity_mwcool=6.0,
            boiler_capacity_mwth=20.0 if doublets_count == 1 else 10.0,
        )
        opex = econ_model.calculate_opex(
            total_capex_m_eur=capex.total_capex_m_eur,
            num_doublets=doublets_count,
            net_electricity_gwh=tot_el / 1000.0,
            aux_gas_consumed_gwh=tot_gas / 1000.0,
        )
        econ_res = econ_model.evaluate_project(
            capex=capex,
            opex=opex,
            heating_delivered_gwh=tot_heat_del / 1000.0,
            cooling_delivered_gwh=tot_cool_del / 1000.0,
        )

        system_cop = (tot_heat_del + tot_cool_del) / max(1.0, tot_el + tot_gas)
        total_useful_demand = tot_heat_dem + tot_cool_dem
        geo_share = (tot_geo / total_useful_demand * 100.0) if total_useful_demand > 0 else 0.0

        kpis = OptimizationKPIs(
            doublets_count=doublets_count,
            heating_demand_gwh=round(tot_heat_dem / 1000.0, 3),
            heating_delivered_gwh=round(tot_heat_del / 1000.0, 3),
            heating_coverage_pct=round(tot_heat_del / tot_heat_dem * 100.0, 2),
            cooling_demand_gwh=round(tot_cool_dem / 1000.0, 3),
            cooling_delivered_gwh=round(tot_cool_del / 1000.0, 3),
            cooling_coverage_pct=round(tot_cool_del / tot_cool_dem * 100.0, 2),
            total_geothermal_heat_gwh=round(tot_geo / 1000.0, 3),
            total_gas_consumed_gwh=round(tot_gas / 1000.0, 3),
            total_electricity_net_gwh=round(tot_el / 1000.0, 3),
            system_cop=round(system_cop, 2),
            annual_co2_tonnes=round(tot_co2, 1),
            estimated_capex_million_eur=round(capex.total_capex_m_eur, 2),
            estimated_opex_million_eur=round(opex.total_opex_m_eur, 2),
            lcoh_eur_per_mwh=round(econ_res.lcoh_eur_per_mwh, 2),
            lcoc_eur_per_mwh=round(econ_res.lcoc_eur_per_mwh, 2),
            npv_million_eur=round(econ_res.npv_m_eur, 2),
            irr_pct=round(econ_res.irr_pct, 2),
            geothermal_energy_share_pct=round(geo_share, 2),
        )
        all_kpis.append(kpis)

    return all_kpis, timeseries_dict


def run_sensitivity_sweeps(
    op_df: pd.DataFrame, maint_df: pd.DataFrame, base_kpis: OptimizationKPIs, tabs_dir: Path
) -> pd.DataFrame:
    """Run parametric sensitivity sweeps over permeability, gradient, and load scaling."""
    sweeps = [
        ("Base Case", 200.0, 30.0, 1.0),
        ("Low Permeability (150 mD)", 150.0, 30.0, 1.0),
        ("High Permeability (250 mD)", 250.0, 30.0, 1.0),
        ("Low Thermal Gradient (28 C/km)", 200.0, 28.0, 1.0),
        ("High Thermal Gradient (32 C/km)", 200.0, 32.0, 1.0),
        ("Low Demand (-15%)", 200.0, 30.0, 0.85),
        ("High Demand (+15%)", 200.0, 30.0, 1.15),
    ]

    sensitivity_records = []
    econ_model = TechnoEconomicModel()

    for label, perm, grad, dem_mult in sweeps:
        p_res = SubsurfaceParameters(
            permeability_md=perm,
            gradient_c_per_km=grad,
        )
        sys_sens = IntegratedSystem(
            num_doublets=2,
            absorption_cooling_capacity_mwcool=5.8,
            subsurface_params=p_res,
        )

        tot_heat_del_s = 0.0
        tot_heat_dem_s = 0.0
        tot_cool_del_s = 0.0
        tot_co2_s = 0.0
        tot_el_s = 0.0
        tot_gas_s = 0.0

        # 365-day chronological integration with per-doublet staggered maintenance
        full_df = pd.concat([op_df, maint_df]).sort_values("date").reset_index(drop=True)
        for i, row in full_df.iterrows():
            d_str = str(row["date"].strftime("%Y-%m-%d"))
            h_dem = float(row["heating_demand_MWth"]) * dem_mult
            c_dem = float(row["cooling_demand_MWcool"]) * dem_mult
            is_maint = (121 <= i <= 155) or (156 <= i <= 190)
            n_act = 1 if is_maint else 2
            st = sys_sens.simulate_day(d_str, h_dem, c_dem, active_doublets=n_act)
            tot_heat_dem_s += h_dem * 24.0
            tot_heat_del_s += st.heating_delivered_mwth * 24.0
            tot_cool_del_s += st.cooling_plant.total_cooling_delivered_mwcool * 24.0
            tot_co2_s += st.daily_co2_emissions_tonnes
            tot_el_s += st.net_electricity_consumed_mwel * 24.0
            tot_gas_s += st.total_gas_consumed_mw * 24.0

        h_cov_s = tot_heat_del_s / tot_heat_dem_s * 100.0

        capex = econ_model.calculate_capex(num_doublets=2, depth_m=2500.0)
        opex = econ_model.calculate_opex(
            total_capex_m_eur=capex.total_capex_m_eur,
            num_doublets=2,
            net_electricity_gwh=tot_el_s / 1000.0,
            aux_gas_consumed_gwh=tot_gas_s / 1000.0,
        )
        res_e = econ_model.evaluate_project(
            capex=capex,
            opex=opex,
            heating_delivered_gwh=tot_heat_del_s / 1000.0,
            cooling_delivered_gwh=tot_cool_del_s / 1000.0,
        )

        sensitivity_records.append(
            {
                "parameter_case": label,
                "permeability_md": perm,
                "gradient_c_per_km": grad,
                "demand_multiplier": dem_mult,
                "heating_coverage_pct": round(h_cov_s, 2),
                "annual_co2_tonnes": round(tot_co2_s, 1),
                "lcoh_eur_per_mwh": round(res_e.lcoh_eur_per_mwh, 2),
                "delta_lcoh_pct": round(
                    (res_e.lcoh_eur_per_mwh - base_kpis.lcoh_eur_per_mwh)
                    / base_kpis.lcoh_eur_per_mwh
                    * 100.0,
                    2,
                ),
            }
        )

    sens_df = pd.DataFrame(sensitivity_records)
    sens_df.to_csv(tabs_dir / "sensitivity_analysis.csv", index=False)
    sens_df.to_markdown(tabs_dir / "sensitivity_analysis.md", index=False)
    print("Saved sensitivity analysis tables.")
    return sens_df


def run_monte_carlo_campaign(
    demand: DemandProfile, tabs_dir: Path, runs_dir: Path
) -> MonteCarloResults:
    """Run 1,000-sample Monte Carlo uncertainty analysis for Candidate B."""
    print("--- 4. Executing 1,000-sample Monte Carlo Risk Quantification Engine ---")
    engine = MonteCarloEngine(seed=42, num_samples=1000)
    mc_res = engine.run_simulation(demand_profile=demand, num_doublets=2)

    # Export raw samples
    mc_res.raw_samples_df.to_csv(runs_dir / "monte_carlo_samples_1000.csv", index=False)

    # Export summary table
    summary_data = [
        {
            "Metric": "Levelized Cost of Heat (LCOH)",
            "Unit": "EUR/MWh",
            "P10": mc_res.lcoh.p10,
            "P50 (Median)": mc_res.lcoh.p50,
            "P90": mc_res.lcoh.p90,
            "Mean": mc_res.lcoh.mean,
            "StdDev": mc_res.lcoh.std,
        },
        {
            "Metric": "Levelized Cost of Cooling (LCOC)",
            "Unit": "EUR/MWh",
            "P10": mc_res.lcoc.p10,
            "P50 (Median)": mc_res.lcoc.p50,
            "P90": mc_res.lcoc.p90,
            "Mean": mc_res.lcoc.mean,
            "StdDev": mc_res.lcoc.std,
        },
        {
            "Metric": "Net Present Value (NPV)",
            "Unit": "Million EUR",
            "P10": mc_res.npv_m_eur.p10,
            "P50 (Median)": mc_res.npv_m_eur.p50,
            "P90": mc_res.npv_m_eur.p90,
            "Mean": mc_res.npv_m_eur.mean,
            "StdDev": mc_res.npv_m_eur.std,
        },
        {
            "Metric": "Annual CO2 Emissions",
            "Unit": "Tonnes/yr",
            "P10": mc_res.annual_co2_tonnes.p10,
            "P50 (Median)": mc_res.annual_co2_tonnes.p50,
            "P90": mc_res.annual_co2_tonnes.p90,
            "Mean": mc_res.annual_co2_tonnes.mean,
            "StdDev": mc_res.annual_co2_tonnes.std,
        },
        {
            "Metric": "Overall System COP",
            "Unit": "-",
            "P10": mc_res.system_cop.p10,
            "P50 (Median)": mc_res.system_cop.p50,
            "P90": mc_res.system_cop.p90,
            "Mean": mc_res.system_cop.mean,
            "StdDev": mc_res.system_cop.std,
        },
    ]

    mc_table_df = pd.DataFrame(summary_data)
    mc_table_df.to_csv(tabs_dir / "monte_carlo_risk_summary.csv", index=False)
    mc_table_df.to_markdown(tabs_dir / "monte_carlo_risk_summary.md", index=False)
    print("Saved Monte Carlo risk summary tables.")
    return mc_res


def plot_campaign_figures(
    figs_dir: Path,
    demand: DemandProfile,
    timeseries_dict: dict[str, pd.DataFrame],
    kpi_df: pd.DataFrame,
    sens_df: pd.DataFrame,
    mc_res: MonteCarloResults,
) -> None:
    """Save figures 1 to 5."""
    # Figure 1: Demand Profiles 2027
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    df_dem = demand.df.copy()
    dates = pd.to_datetime(df_dem["date"])

    ax1.plot(
        dates,
        df_dem["heating_demand_MWth"],
        color="#d7191c",
        linewidth=1.3,
        label="Daily Heating Demand (MWth)",
    )
    ax1.axhline(
        df_dem["heating_demand_MWth"].mean(),
        color="black",
        linestyle="--",
        alpha=0.7,
        label=f"Mean Heating: {df_dem['heating_demand_MWth'].mean():.2f} MWth",
    )
    ax1.set_ylabel("Heating Power (MWth)", fontweight="bold")
    ax1.set_title(
        "2027 Annual Heating & Cooling Demand Profiles (100°C Heating, 20°C Cooling Delivery)",
        fontweight="bold",
    )
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.9)

    ax2.plot(
        dates,
        df_dem["cooling_demand_MWcool"],
        color="#2b83ba",
        linewidth=1.3,
        label="Daily Cooling Demand (MWcool)",
    )
    ax2.axhline(
        df_dem["cooling_demand_MWcool"].mean(),
        color="black",
        linestyle="--",
        alpha=0.7,
        label=f"Mean Cooling: {df_dem['cooling_demand_MWcool'].mean():.2f} MWcool",
    )
    ax2.set_ylabel("Cooling Power (MWcool)", fontweight="bold")
    ax2.set_xlabel("Date (Year 2027)", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    fig.savefig(figs_dir / "fig1_demand_profiles_2027.png", dpi=300)
    plt.close(fig)
    print("Saved fig1_demand_profiles_2027.png")

    # Figure 2: Candidate B Dispatch Comparison
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    df_b = timeseries_dict["candidate_b"]

    axes[0].plot(
        df_b["date"],
        df_b["heating_demand_mwth"],
        label="Heating Demand (100°C target)",
        color="black",
        linewidth=1.2,
    )
    axes[0].plot(
        df_b["date"],
        df_b["direct_hx_mwth"],
        label="Primary Geothermal HX (55°C -> 80°C)",
        color="#2b83ba",
        linewidth=1.5,
    )
    axes[0].plot(
        df_b["date"],
        df_b["heat_pump_thermal_mwth"],
        label="Heat Pump Lift (80°C -> 100°C)",
        color="#fdae61",
        linewidth=1.5,
    )
    axes[0].plot(
        df_b["date"],
        df_b["chp_thermal_mwth"],
        label="Biogas CHP Unit",
        color="#abdda4",
        linewidth=1.5,
    )
    axes[0].plot(
        df_b["date"],
        df_b["boiler_thermal_mwth"],
        label="Auxiliary Boiler (Peaking/Backup)",
        color="#d7191c",
        linewidth=1.5,
        linestyle="--",
    )
    axes[0].set_ylabel("Heating Power (MWth)", fontweight="bold")
    axes[0].set_title(
        "Candidate B (2 Doublets Ref): 365-Day Chronological Heating Dispatch (100% Security of Supply)",
        fontweight="bold",
    )
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", framealpha=0.9, fontsize=8)

    # Cooling dispatch
    axes[1].plot(
        df_b["date"],
        df_b["cooling_demand_mwcool"],
        label="Cooling Demand (20°C target)",
        color="black",
        linewidth=1.2,
    )
    axes[1].plot(
        df_b["date"],
        df_b["absorption_cooling_mwcool"],
        label="Geothermal Absorption Chiller (COP 0.70)",
        color="#1a9641",
        linewidth=1.5,
    )
    axes[1].plot(
        df_b["date"],
        df_b["electric_cooling_mwcool"],
        label="Electric Peaking Chiller (COP 5.0)",
        color="#a6d96a",
        linewidth=1.5,
    )
    axes[1].set_ylabel("Cooling Power (MWcool)", fontweight="bold")
    axes[1].set_title(
        "Candidate B: 365-Day Chronological Cooling Dispatch",
        fontweight="bold",
    )
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper right", framealpha=0.9, fontsize=8)

    # Brine flow comparison
    for slug, label, col in [
        ("candidate_a", "Candidate A (1 Doublet)", "#d7191c"),
        ("candidate_b", "Candidate B (2 Doublets Ref)", "#2b83ba"),
        ("candidate_c", "Candidate C (3 Doublets)", "#2ca25f"),
    ]:
        axes[2].plot(
            timeseries_dict[slug]["date"],
            timeseries_dict[slug]["total_brine_flow_m3h"],
            label=label,
            color=col,
            linewidth=1.3,
        )
    axes[2].axhline(
        300.0, color="#d7191c", linestyle="--", alpha=0.7, label="1 Doublet Max Cap (300 m³/h)"
    )
    axes[2].axhline(
        600.0, color="#2b83ba", linestyle="--", alpha=0.7, label="2 Doublets Max Cap (600 m³/h)"
    )
    axes[2].set_ylabel("Total Brine Flow (m³/h)", fontweight="bold")
    axes[2].set_xlabel("Date", fontweight="bold")
    axes[2].set_title(
        "Total Brine Production Flow Comparison Across All Candidates", fontweight="bold"
    )
    axes[2].grid(True, linestyle=":", alpha=0.6)
    axes[2].legend(loc="upper right", framealpha=0.9, fontsize=8)

    plt.tight_layout()
    fig.savefig(figs_dir / "fig2_candidate_dispatch_comparison.png", dpi=300)
    plt.close(fig)
    print("Saved fig2_candidate_dispatch_comparison.png")

    # Figure 3: Techno-Economic Trade-Offs
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    cand_names = [
        "Candidate A\n(1 Doublet)",
        "Candidate B\n(2 Doublets Ref)",
        "Candidate C\n(3 Doublets)",
    ]
    capex_vals = kpi_df["estimated_capex_million_eur"].values
    lcoh_vals = kpi_df["lcoh_eur_per_mwh"].values
    co2_vals = kpi_df["annual_co2_tonnes"].values

    colors = ["#d7191c", "#2b83ba", "#2ca25f"]
    ax1.scatter(capex_vals, lcoh_vals, color=colors, s=160, zorder=5, edgecolor="black")
    for i, txt in enumerate(cand_names):
        ax1.annotate(
            f"{txt}\n{lcoh_vals[i]:.2f} €/MWh",
            (capex_vals[i], lcoh_vals[i]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
            fontsize=8,
        )
    ax1.set_xlabel("Initial CAPEX (Million EUR)", fontweight="bold")
    ax1.set_ylabel("Levelized Cost of Heat (EUR/MWh)", fontweight="bold")
    ax1.set_title("CAPEX vs. Levelized Cost of Heat (Exergy Allocated)", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.set_xlim(min(capex_vals) * 0.80, max(capex_vals) * 1.15)
    ax1.set_ylim(min(lcoh_vals) * 0.80, max(lcoh_vals) * 1.15)

    ax2.bar(cand_names, co2_vals, color=colors, edgecolor="black", alpha=0.85, width=0.55)
    ax2.set_ylabel("Annual CO₂ Emissions (Tonnes/year)", fontweight="bold")
    ax2.set_title("Annual Greenhouse Gas Footprint", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    for i, v in enumerate(co2_vals):
        ax2.text(i, v + 40, f"{v:.1f} t", ha="center", fontweight="bold", fontsize=9)

    plt.tight_layout()
    fig.savefig(figs_dir / "fig3_techno_economic_tradeoffs.png", dpi=300)
    plt.close(fig)
    print("Saved fig3_techno_economic_tradeoffs.png")

    # Figure 4: Sensitivity Tornado Chart
    fig, ax = plt.subplots(figsize=(9, 5))
    s_labels = sens_df["parameter_case"].values[1:]  # exclude base case
    deltas = sens_df["delta_lcoh_pct"].values[1:]
    y_pos = np.arange(len(s_labels))
    bar_colors = ["#d7191c" if d > 0 else "#2ca25f" for d in deltas]

    ax.barh(y_pos, deltas, color=bar_colors, edgecolor="black", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(s_labels, fontweight="bold")
    ax.axvline(0, color="black", linewidth=1.2)
    ax.set_xlabel("Percentage Change in LCOH relative to Base Case (%)", fontweight="bold")
    ax.set_title(
        "Sensitivity Analysis on Levelized Cost of Heat (Candidate B Reference)", fontweight="bold"
    )
    ax.grid(True, linestyle=":", alpha=0.6)

    for i, v in enumerate(deltas):
        offset = 0.5 if v >= 0 else -1.8
        ax.text(v + offset, i, f"{v:+.1f}%", va="center", fontweight="bold", fontsize=9)

    plt.tight_layout()
    fig.savefig(figs_dir / "fig4_sensitivity_tornado.png", dpi=300)
    plt.close(fig)
    print("Saved fig4_sensitivity_tornado.png")

    # Figure 5: Monte Carlo Uncertainty Distributions
    fig, (ax_mc1, ax_mc2, ax_mc3) = plt.subplots(1, 3, figsize=(14, 4.5))
    samples_df = mc_res.raw_samples_df

    # 1. LCOH distribution
    lcoh_arr = samples_df["lcoh_eur_per_mwh"].values
    ax_mc1.hist(lcoh_arr, bins=35, color="#2b83ba", edgecolor="black", alpha=0.75, density=True)
    ax_mc1.axvline(
        mc_res.lcoh.p10,
        color="#2ca25f",
        linestyle="--",
        linewidth=1.8,
        label=f"P10: {mc_res.lcoh.p10:.1f}",
    )
    ax_mc1.axvline(
        mc_res.lcoh.p50,
        color="black",
        linestyle="-",
        linewidth=2.0,
        label=f"P50: {mc_res.lcoh.p50:.1f}",
    )
    ax_mc1.axvline(
        mc_res.lcoh.p90,
        color="#d7191c",
        linestyle="--",
        linewidth=1.8,
        label=f"P90: {mc_res.lcoh.p90:.1f}",
    )
    ax_mc1.set_xlabel("LCOH (EUR/MWh)", fontweight="bold")
    ax_mc1.set_ylabel("Probability Density", fontweight="bold")
    ax_mc1.set_title("LCOH Risk Distribution", fontweight="bold")
    ax_mc1.grid(True, linestyle=":", alpha=0.6)
    ax_mc1.legend(loc="upper right", fontsize=8)

    # 2. NPV distribution
    npv_arr = samples_df["npv_m_eur"].values
    ax_mc2.hist(npv_arr, bins=35, color="#abdda4", edgecolor="black", alpha=0.75, density=True)
    ax_mc2.axvline(
        mc_res.npv_m_eur.p10,
        color="#d7191c",
        linestyle="--",
        linewidth=1.8,
        label=f"P10: {mc_res.npv_m_eur.p10:.1f}",
    )
    ax_mc2.axvline(
        mc_res.npv_m_eur.p50,
        color="black",
        linestyle="-",
        linewidth=2.0,
        label=f"P50: {mc_res.npv_m_eur.p50:.1f}",
    )
    ax_mc2.axvline(
        mc_res.npv_m_eur.p90,
        color="#2ca25f",
        linestyle="--",
        linewidth=1.8,
        label=f"P90: {mc_res.npv_m_eur.p90:.1f}",
    )
    ax_mc2.set_xlabel("Net Present Value (M EUR)", fontweight="bold")
    ax_mc2.set_ylabel("Probability Density", fontweight="bold")
    ax_mc2.set_title("30-Year Project NPV Risk", fontweight="bold")
    ax_mc2.grid(True, linestyle=":", alpha=0.6)
    ax_mc2.legend(loc="upper right", fontsize=8)

    # 3. CO2 emissions distribution
    co2_arr = samples_df["annual_co2_tonnes"].values
    ax_mc3.hist(co2_arr, bins=35, color="#fdae61", edgecolor="black", alpha=0.75, density=True)
    ax_mc3.axvline(
        mc_res.annual_co2_tonnes.p10,
        color="#2ca25f",
        linestyle="--",
        linewidth=1.8,
        label=f"P10: {mc_res.annual_co2_tonnes.p10:.1f}",
    )
    ax_mc3.axvline(
        mc_res.annual_co2_tonnes.p50,
        color="black",
        linestyle="-",
        linewidth=2.0,
        label=f"P50: {mc_res.annual_co2_tonnes.p50:.1f}",
    )
    ax_mc3.axvline(
        mc_res.annual_co2_tonnes.p90,
        color="#d7191c",
        linestyle="--",
        linewidth=1.8,
        label=f"P90: {mc_res.annual_co2_tonnes.p90:.1f}",
    )
    ax_mc3.set_xlabel("Annual CO₂ Emissions (Tonnes/yr)", fontweight="bold")
    ax_mc3.set_ylabel("Probability Density", fontweight="bold")
    ax_mc3.set_title("Greenhouse Gas Risk Distribution", fontweight="bold")
    ax_mc3.grid(True, linestyle=":", alpha=0.6)
    ax_mc3.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(figs_dir / "fig5_monte_carlo_distributions.png", dpi=300)
    plt.close(fig)
    print("Saved fig5_monte_carlo_distributions.png")


def main() -> None:
    """Run everything and write the results."""
    base_dir = Path.cwd()
    raw_dir = base_dir / "data" / "raw"
    results_dir = base_dir / "results"
    runs_dir = results_dir / "runs"
    figs_dir = results_dir / "figures"
    tabs_dir = results_dir / "tables"

    for d in (runs_dir, figs_dir, tabs_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("--- 1. Ingesting and Windowing 2027 Demand ---")
    demand = DemandProfile.from_csv(
        raw_dir / "GEMINI_Heating_Demand_Daily_2027.csv",
        raw_dir / "GEMINI_Cooling_Demand_Daily_2027.csv",
    )
    op_df, maint_df = demand.get_operational_schedule(operational_days=330)

    # Annual simulations
    print("--- 2. Simulating Candidates A, B, C (365 Days Coupled Merit Order) ---")
    agent = GeoDesignAgent(workspace_dir=base_dir)

    record_agent_trace_and_validations(agent, base_dir, demand)
    all_kpis, timeseries_dict = simulate_candidates(op_df, maint_df, runs_dir)

    # Export Candidates Comparison Table
    kpi_df = pd.DataFrame([asdict(k) for k in all_kpis])
    kpi_df["candidate"] = [
        "Candidate A (1 Doublet)",
        "Candidate B (2 Doublets Ref)",
        "Candidate C (3 Doublets)",
    ]
    cols = [
        "candidate",
        "doublets_count",
        "heating_coverage_pct",
        "cooling_coverage_pct",
        "geothermal_energy_share_pct",
        "total_geothermal_heat_gwh",
        "total_gas_consumed_gwh",
        "total_electricity_net_gwh",
        "system_cop",
        "annual_co2_tonnes",
        "estimated_capex_million_eur",
        "estimated_opex_million_eur",
        "lcoh_eur_per_mwh",
        "lcoc_eur_per_mwh",
        "npv_million_eur",
        "irr_pct",
    ]
    kpi_df = kpi_df[cols]
    kpi_df.to_csv(tabs_dir / "candidates_comparison.csv", index=False)
    kpi_df.to_markdown(tabs_dir / "candidates_comparison.md", index=False)
    print("Saved candidates comparison tables.")

    # Sensitivity
    print("--- 3. Running Sensitivity Sweeps ---")
    sens_df = run_sensitivity_sweeps(op_df, maint_df, all_kpis[1], tabs_dir)

    # Monte Carlo
    mc_res = run_monte_carlo_campaign(demand, tabs_dir, runs_dir)

    # Figures
    print("--- 5. Generating High-Resolution Publication Figures (Fig 1 - 5) ---")
    plot_campaign_figures(figs_dir, demand, timeseries_dict, kpi_df, sens_df, mc_res)

    # Export agent trace
    agent.export_agent_trace(results_dir / "agent_trace.json")
    agent.export_agent_trace(base_dir / "deliverables" / "submission" / "agent_trace.json")
    print("Exported agent trace.")
    print("--- ALL SIMULATION CAMPAIGNS AND FIGURES COMPLETE ---")


if __name__ == "__main__":
    main()
