from pathlib import Path

from geohack2026.config import load_design
from geohack2026.models import (
    BoundaryInput,
    ComponentSpec,
    ConnectionSpec,
    PlantDesign,
    PortConnection,
)
from geohack2026.validation.plant import validate_design


def test_validate_design_rejects_unknown_connection_successor():
    design = PlantDesign(
        metadata={"name": "test", "units": {}},
        components={"source": ComponentSpec("source", "adder", {})},
        boundary_inputs=(),
        connections=(
            ConnectionSpec(
                predecessor="source",
                successor="missing",
                ports=(PortConnection("output", "input"),),
            ),
        ),
        source_path=Path("test.json"),
    )

    report = validate_design(design)

    assert not report.ok
    assert "connection.unknown_successor" in {issue.code for issue in report.issues}


def test_validate_design_rejects_unknown_connection_predecessor():
    design = PlantDesign(
        metadata={"name": "test", "units": {}},
        components={"sink": ComponentSpec("sink", "adder", {})},
        boundary_inputs=(),
        connections=(
            ConnectionSpec(
                predecessor="missing",
                successor="sink",
                ports=(PortConnection("output", "input"),),
            ),
        ),
        source_path=Path("test.json"),
    )

    report = validate_design(design)

    assert "connection.unknown_predecessor" in {issue.code for issue in report.issues}


def test_validate_design_rejects_boundary_input_for_unknown_component():
    design = PlantDesign(
        metadata={"name": "test", "units": {}},
        components={"source": ComponentSpec("source", "adder", {})},
        boundary_inputs=(BoundaryInput("missing", "input", 1.0),),
        connections=(),
        source_path=Path("test.json"),
    )

    report = validate_design(design)

    assert "boundary.unknown_component" in {issue.code for issue in report.issues}


def test_validate_design_rejects_unregistered_component_type():
    design = PlantDesign(
        metadata={"name": "test", "units": {}},
        components={"cooler": ComponentSpec("cooler", "unsupported_fusion_core", {})},
        boundary_inputs=(),
        connections=(),
        source_path=Path("test.json"),
    )

    report = validate_design(design)

    assert "component.unsupported_type" in {issue.code for issue in report.issues}


def test_validate_design_rejects_empty_component_set():
    design = PlantDesign(
        metadata={"name": "test", "units": {}},
        components={},
        boundary_inputs=(),
        connections=(),
        source_path=Path("test.json"),
    )

    report = validate_design(design)

    assert "design.no_components" in {issue.code for issue in report.issues}


def test_synthetic_smoke_configuration_is_structurally_valid():
    design = load_design(Path("configs/examples/validation-smoke.json"))
    report = validate_design(design)
    assert report.ok


def test_validate_design_tier4_physics_checks():
    # 1. Invalid doublet count (4 doublets)
    bad_doublets = PlantDesign(
        metadata={"name": "test", "doublets_count": 4},
        components={"source": ComponentSpec("source", "adder", {})},
        boundary_inputs=(),
        connections=(),
        source_path=Path("test.json"),
    )
    rep = validate_design(bad_doublets)
    assert "physics.doublets_out_of_range" in {i.code for i in rep.issues}

    # 2. Flow exceeding 300 m3/h cap
    excess_flow = PlantDesign(
        metadata={"name": "test", "doublets_count": 2},
        components={
            "producer_well": ComponentSpec(
                "producer_well", "producer_well", {"max_flow_rate_m3h": 350.0}
            ),
        },
        boundary_inputs=(),
        connections=(),
        source_path=Path("test.json"),
    )
    rep = validate_design(excess_flow)
    assert "physics.flow_exceeds_cap" in {i.code for i in rep.issues}

    # 3. Cooling exceeding 40 C cap
    excess_cooling = PlantDesign(
        metadata={"name": "test", "doublets_count": 2},
        components={
            "heat_exchanger": ComponentSpec(
                "heat_exchanger", "heat_exchanger", {"max_brine_cooling_c": 45.0}
            ),
        },
        boundary_inputs=(),
        connections=(),
        source_path=Path("test.json"),
    )
    rep = validate_design(excess_cooling)
    assert "physics.cooling_exceeds_cap" in {i.code for i in rep.issues}

    # 4. Supply temperature mismatch
    temp_mismatch = PlantDesign(
        metadata={"name": "test", "doublets_count": 2},
        components={
            "district": ComponentSpec(
                "district",
                "district_heating_network",
                {
                    "target_heating_supply_temp_c": 80.0,
                    "target_cooling_supply_temp_c": 15.0,
                },
            ),
        },
        boundary_inputs=(),
        connections=(),
        source_path=Path("test.json"),
    )
    rep = validate_design(temp_mismatch)
    codes = {i.code for i in rep.issues}
    assert "physics.heating_supply_temp_mismatch" in codes
    assert "physics.cooling_supply_temp_mismatch" in codes

    # Check issues by tier
    assert len(rep.issues_by_tier[4]) >= 2
