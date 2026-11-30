"""Tests for the design agent."""

from pathlib import Path

from geohack2026.agent.orchestrator import GeoDesignAgent
from geohack2026.config import load_design
from geohack2026.models import BoundaryInput, ComponentSpec, PlantDesign


def test_agent_missing_input_interception():
    agent = GeoDesignAgent()

    # Prompt with missing demand, temps, and reservoir specs
    resp = agent.handle_user_prompt("Please design a geothermal system for me.")
    assert resp["status"] == "REJECTED_MISSING_INPUTS"
    assert "demand_profile" in resp["missing"]
    assert "supply_temperatures" in resp["missing"]
    assert "reservoir_specifications" in resp["missing"]

    # Check that safety intercept was logged
    intercepts = [m for m in agent.history if m.role == "explanatory_rejection"]
    assert len(intercepts) == 1
    assert "SAFETY INTERCEPT" in intercepts[0].content


def test_agent_unphysical_bounds_interception():
    agent = GeoDesignAgent()

    # Request with 5 doublets (cap is 3)
    resp = agent.handle_user_prompt(
        "Design a 5 doublets system with 111 GWh demand, reservoir at 2500m, and 100 C supply temp."
    )
    assert resp["status"] == "REJECTED_UNPHYSICAL"
    assert "1 and 3 doublets" in resp["message"]

    # Request with 60 C cooling (cap is 40 C)
    resp2 = agent.handle_user_prompt(
        "Design a 2 doublets system with 60 C cooling, 111 GWh demand, and 100 C supply."
    )
    assert resp2["status"] == "REJECTED_UNPHYSICAL"
    assert "cannot exceed 40 C" in resp2["message"]


def test_agent_valid_architecture_proposals():
    agent = GeoDesignAgent()

    # Budget / low-capex proposal
    resp_a = agent.handle_user_prompt(
        "Optimize a low capex 1 doublet design for 111 GWh demand at 100 C supply and 2500m reservoir."
    )
    assert resp_a["status"] == "ACCEPTED"
    assert resp_a["proposal"]["doublets_count"] == 1

    # Reference proposal
    resp_b = agent.handle_user_prompt(
        "Design reference heating system for 111 GWh annual demand at 100 C supply and 2500m reservoir."
    )
    assert resp_b["status"] == "ACCEPTED"
    assert resp_b["proposal"]["doublets_count"] == 2

    # Ultra low carbon proposal
    resp_c = agent.handle_user_prompt(
        "Design an ultra low carbon 3 doublet system for 111 GWh demand at 100 C supply and 2500m reservoir."
    )
    assert resp_c["status"] == "ACCEPTED"
    assert resp_c["proposal"]["doublets_count"] == 3


def test_agent_candidate_validation_and_simulation(tmp_path):
    agent = GeoDesignAgent()

    # Load candidate B design and validate
    candidate_b_path = Path("configs/challenge/candidate_b_2doublets.json")
    design = load_design(candidate_b_path)
    report = agent.validate_candidate(design)
    assert report.ok

    # Run annual simulation
    kpis = agent.run_annual_simulation(doublets_count=2, operational_days=330)
    assert kpis.doublets_count == 2
    assert kpis.heating_coverage_pct == 100.0  # 100% security of supply guaranteed
    assert kpis.cooling_coverage_pct == 100.0
    assert kpis.geothermal_energy_share_pct >= 90.0
    assert kpis.lcoh_eur_per_mwh > 0.0
    assert kpis.npv_million_eur != 0.0

    # Export trace and verify token benchmark
    trace_path = tmp_path / "agent_trace.json"
    agent.export_agent_trace(trace_path)
    assert trace_path.exists()
    assert trace_path.stat().st_size > 0

    benchmark = agent.token_tracker.compute_efficiency_benchmark()
    assert benchmark["token_reduction_pct"] > 70.0
    assert benchmark["deterministic_guardrail_pass_rate_pct"] == 100.0


def test_agent_reflection_and_repair_loop():
    agent = GeoDesignAgent()

    # Valid design converges in 1 iteration
    valid_design = load_design(Path("configs/challenge/candidate_b_2doublets.json"))
    _repaired, report, log = agent.optimize_design_with_reflection(valid_design, max_iterations=2)
    assert report.ok
    assert len(log) == 1
    assert "passed all 4 validation tiers" in log[0]

    # Test self-correction repair on an over-flow design
    cand_b = load_design(Path("configs/challenge/candidate_b_2doublets.json"))
    # Introduce flow violation (380 m3/h > 300 cap)
    bad_boundary = []
    for b in cand_b.boundary_inputs:
        if "flow" in b.key.lower():
            bad_boundary.append(BoundaryInput(component=b.component, key=b.key, value=380.0))
        else:
            bad_boundary.append(b)
    over_flow_design = PlantDesign(
        metadata={"name": "Candidate B with Over-Flow"},
        components=cand_b.components,
        boundary_inputs=tuple(bad_boundary),
        connections=cand_b.connections,
        source_path=cand_b.source_path,
    )
    _repaired_design, rep_report, rep_log = agent.optimize_design_with_reflection(
        over_flow_design, max_iterations=2
    )
    assert rep_report.ok
    assert any("repaired" in msg or "passed" in msg for msg in rep_log)
    assert any(
        e.status == "REFINED" and "FLOW" in "".join(e.issue_codes).upper()
        for e in agent.memory.episodic_history
    )

    # Test reflection error handling on flawed design
    flawed_design = PlantDesign(
        metadata={"name": "Flawed Design"},
        components={
            "comp1": ComponentSpec(
                name="comp1",
                component_type="unknown_device",
                parameters={"some_param": 100.0},
            )
        },
        boundary_inputs=(),
        connections=(),
        source_path=Path("flawed.json"),
    )
    _, report_f, log_f = agent.optimize_design_with_reflection(flawed_design, max_iterations=2)
    assert not report_f.ok
    assert len(log_f) >= 2
    assert any("Critic detected" in entry for entry in log_f)
    assert len(agent.memory.episodic_history) > 0


def test_agent_tool_registry():
    agent = GeoDesignAgent()
    assert "validate_candidate" in agent.tool_registry
    assert "simulate_annual_dispatch" in agent.tool_registry
    assert "evaluate_economics" in agent.tool_registry
    assert "run_monte_carlo" in agent.tool_registry
    assert "synthesize_component_model" in agent.tool_registry

    # Test dynamic model synthesis tool
    synth = agent.tool_registry["synthesize_component_model"](
        "absorption_chiller_v2", {"cop": 0.75, "refrigerant": "LiBr-H2O"}
    )
    assert synth["status"] == "SYNTHESIZED"
    assert synth["component"] == "absorption_chiller_v2"
