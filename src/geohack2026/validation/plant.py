"""Four-step validation of plant configurations."""

from collections.abc import Collection
from dataclasses import dataclass

from geohack2026.models import ComponentSpec, PlantDesign

# Registered component types including native GEMINI and project extensions
KNOWN_GEMINI_COMPONENT_TYPES = frozenset(
    {
        "adder",
        "boiler",
        "booster_pump",
        "chp",
        "esp",
        "filter",
        "heat_exchanger",
        "injector_pump",
        "injector_well",
        "mixer",
        "producer_well",
        "reservoir_bottomhole_skin",
        "reservoir_ipr",
        "separator",
        "splitter",
        "well",
        # Extended models
        "heat_pump",
        "absorption_chiller",
        "district_heating_network",
        "district_cooling_network",
    }
)

# Hard Challenge Caps
MIN_DOUBLETS = 1
MAX_DOUBLETS = 3
MIN_STABLE_FLOW_M3_H = 50.0
MIN_PRODUCTION_FLOW_M3_H = 50.0
MAX_PRODUCTION_FLOW_M3_H = 300.0
MAX_BRINE_COOLING_DELTA_T_C = 40.0
REQUIRED_HEATING_SUPPLY_TEMP_C = 100.0
REQUIRED_COOLING_SUPPLY_TEMP_C = 20.0
REQUIRED_PUMP_EFFICIENCY = 0.70


@dataclass(frozen=True)
class ValidationIssue:
    """One machine-readable validation finding with tier classification."""

    code: str
    message: str
    path: str
    tier: int = 1  # 1: Schema, 2: Topology, 3: Units, 4: Challenge Physics


@dataclass(frozen=True)
class ValidationReport:
    """Collection of findings across all validation tiers for one plant design."""

    issues: tuple[ValidationIssue, ...]

    @property
    def ok(self) -> bool:
        """Return whether no validation issues were found."""
        return not self.issues

    @property
    def issues_by_tier(self) -> dict[int, list[ValidationIssue]]:
        """Group validation issues by tier."""
        res: dict[int, list[ValidationIssue]] = {1: [], 2: [], 3: [], 4: []}
        for issue in self.issues:
            res.setdefault(issue.tier, []).append(issue)
        return res


def validate_design(
    design: PlantDesign,
    registered_types: Collection[str] = KNOWN_GEMINI_COMPONENT_TYPES,
) -> ValidationReport:
    """Run all 4 tiers of deterministic validation on a plant design."""
    issues: list[ValidationIssue] = []

    # Tier 1: Schema & Structural Validation
    issues.extend(_validate_tier1_schema(design))

    # Tier 2: Component & Topology Validation
    issues.extend(_validate_tier2_topology(design, registered_types))

    # Tier 3: Unit Consistency Check
    issues.extend(_validate_tier3_units(design))

    # Tier 4: Challenge Physics & Hard Operational Caps
    issues.extend(_validate_tier4_physics(design))

    return ValidationReport(issues=tuple(issues))


def _validate_tier1_schema(design: PlantDesign) -> list[ValidationIssue]:
    """Validate JSON structure, non-empty components, and metadata."""
    issues = []
    if not design.components:
        issues.append(
            ValidationIssue(
                code="design.no_components",
                message="The design does not declare any components.",
                path="components",
                tier=1,
            )
        )
    return issues


def _validate_tier2_topology(
    design: PlantDesign,
    registered_types: Collection[str],
) -> list[ValidationIssue]:
    """Validate component type registration and explicit port connections."""
    issues = []
    for name, component in design.components.items():
        if component.component_type not in registered_types:
            issues.append(
                ValidationIssue(
                    code="component.unsupported_type",
                    message=f"Unsupported component type: {component.component_type}",
                    path=f"components.{name}.type",
                    tier=2,
                )
            )

    # Check that multi-component systems have connections
    if len(design.components) > 1 and not design.connections:
        issues.append(
            ValidationIssue(
                code="topology.no_connections",
                message="The plant has multiple declared components but no connections defining flow.",
                path="connections",
                tier=2,
            )
        )

    for index, boundary_input in enumerate(design.boundary_inputs):
        if boundary_input.component not in design.components:
            issues.append(
                ValidationIssue(
                    code="boundary.unknown_component",
                    message=f"Unknown boundary-input component: {boundary_input.component}",
                    path=f"boundary_inputs[{index}].component",
                    tier=2,
                )
            )

    for index, connection in enumerate(design.connections):
        if connection.predecessor not in design.components:
            issues.append(
                ValidationIssue(
                    code="connection.unknown_predecessor",
                    message=f"Unknown predecessor component: {connection.predecessor}",
                    path=f"connections[{index}].predecessor",
                    tier=2,
                )
            )
        if connection.successor not in design.components:
            issues.append(
                ValidationIssue(
                    code="connection.unknown_successor",
                    message=f"Unknown successor component: {connection.successor}",
                    path=f"connections[{index}].successor",
                    tier=2,
                )
            )
        if not connection.ports:
            issues.append(
                ValidationIssue(
                    code="connection.missing_ports",
                    message=f"Connection {connection.predecessor} -> {connection.successor} has no port mapping.",
                    path=f"connections[{index}].ports",
                    tier=2,
                )
            )
    return issues


def _validate_tier3_units(design: PlantDesign) -> list[ValidationIssue]:
    """Validate consistency of physical units across component parameters."""
    issues = []
    for name, comp in design.components.items():
        for param_key in comp.parameters:
            # Check for confusing mixed pressure keys
            if "pressure" in param_key and not (
                param_key.endswith(("_bar", "_pa")) or param_key == "pressure"
            ):
                issues.append(
                    ValidationIssue(
                        code="units.ambiguous_pressure",
                        message=f"Parameter '{param_key}' should explicitly specify unit suffix ('_bar' or '_pa').",
                        path=f"components.{name}.parameters.{param_key}",
                        tier=3,
                    )
                )
    return issues


def _validate_doublet_balance(design: PlantDesign) -> list[ValidationIssue]:
    """Validate doublet count caps and 1:1 producer-injector pairing."""
    issues = []
    producers = [
        c
        for c in design.components.values()
        if c.component_type in ("producer_well", "well") and "producer" in c.name.lower()
    ]
    injectors = [
        c
        for c in design.components.values()
        if c.component_type in ("injector_well", "well") and "injector" in c.name.lower()
    ]

    doublet_count = design.metadata.get("doublets_count", max(len(producers), 1))

    if doublet_count < MIN_DOUBLETS or doublet_count > MAX_DOUBLETS:
        issues.append(
            ValidationIssue(
                code="physics.doublets_out_of_range",
                message=f"Number of doublets ({doublet_count}) must be between {MIN_DOUBLETS} and {MAX_DOUBLETS}.",
                path="metadata.doublets_count",
                tier=4,
            )
        )

    if producers and not injectors:
        issues.append(
            ValidationIssue(
                code="physics.missing_injectors",
                message=f"Plant declares {len(producers)} producers but zero injectors; 1:1 balance required.",
                path="components",
                tier=4,
            )
        )
    elif producers and injectors and len(producers) != len(injectors):
        issues.append(
            ValidationIssue(
                code="physics.unbalanced_doublets",
                message=f"Producer count ({len(producers)}) does not equal injector count ({len(injectors)}).",
                path="components",
                tier=4,
            )
        )
    return issues


def _validate_component_flow_and_pumps(name: str, comp: ComponentSpec) -> list[ValidationIssue]:
    """Validate flow rate limits and pump efficiencies."""
    issues = []
    flow_cap = comp.parameters.get("max_flow_rate_m3h")
    if flow_cap is not None:
        if flow_cap > MAX_PRODUCTION_FLOW_M3_H:
            issues.append(
                ValidationIssue(
                    code="physics.flow_exceeds_cap",
                    message=f"Flow capacity {flow_cap} m3/h exceeds hard challenge cap of {MAX_PRODUCTION_FLOW_M3_H} m3/h per doublet.",
                    path=f"components.{name}.parameters.max_flow_rate_m3h",
                    tier=4,
                )
            )
        elif flow_cap < MIN_PRODUCTION_FLOW_M3_H:
            issues.append(
                ValidationIssue(
                    code="physics.flow_below_minimum",
                    message=f"Flow capacity {flow_cap} m3/h is below minimum operating flow of {MIN_PRODUCTION_FLOW_M3_H} m3/h per doublet.",
                    path=f"components.{name}.parameters.max_flow_rate_m3h",
                    tier=4,
                )
            )

    pump_eff = comp.parameters.get("pump_efficiency")
    if pump_eff is not None and pump_eff > 0.70:
        issues.append(
            ValidationIssue(
                code="physics.pump_efficiency_exceeds_cap",
                message=f"Pump efficiency {pump_eff:.2f} exceeds hard challenge cap of 0.70 (70%).",
                path=f"components.{name}.parameters.pump_efficiency",
                tier=4,
            )
        )

    inj_pump = comp.parameters.get("injector_pump")
    if isinstance(inj_pump, dict) and inj_pump.get("efficiency_factor", 0.0) > 0.70:
        eff = inj_pump.get("efficiency_factor")
        issues.append(
            ValidationIssue(
                code="physics.pump_efficiency_exceeds_cap",
                message=f"Injector pump efficiency {eff:.2f} exceeds hard challenge cap of 0.70 (70%).",
                path=f"components.{name}.parameters.injector_pump.efficiency_factor",
                tier=4,
            )
        )
    return issues


def _validate_component_temps_and_cop(name: str, comp: ComponentSpec) -> list[ValidationIssue]:
    """Validate temperature boundaries and COP values."""
    issues = []
    cooling_delta_t = comp.parameters.get("max_brine_cooling_c")
    if cooling_delta_t is not None and cooling_delta_t > MAX_BRINE_COOLING_DELTA_T_C:
        issues.append(
            ValidationIssue(
                code="physics.cooling_exceeds_cap",
                message=f"Brine cooling {cooling_delta_t} C exceeds hard challenge cap of {MAX_BRINE_COOLING_DELTA_T_C} C.",
                path=f"components.{name}.parameters.max_brine_cooling_c",
                tier=4,
            )
        )

    supply_t = comp.parameters.get("target_heating_supply_temp_c")
    if supply_t is not None and abs(supply_t - REQUIRED_HEATING_SUPPLY_TEMP_C) > 0.1:
        issues.append(
            ValidationIssue(
                code="physics.heating_supply_temp_mismatch",
                message=f"Heating supply temp {supply_t} C does not meet strict required {REQUIRED_HEATING_SUPPLY_TEMP_C} C.",
                path=f"components.{name}.parameters.target_heating_supply_temp_c",
                tier=4,
            )
        )

    cooling_supply_t = comp.parameters.get("target_cooling_supply_temp_c")
    if (
        cooling_supply_t is not None
        and abs(cooling_supply_t - REQUIRED_COOLING_SUPPLY_TEMP_C) > 0.1
    ):
        issues.append(
            ValidationIssue(
                code="physics.cooling_supply_temp_mismatch",
                message=f"Cooling supply temp {cooling_supply_t} C does not meet strict required {REQUIRED_COOLING_SUPPLY_TEMP_C} C.",
                path=f"components.{name}.parameters.target_cooling_supply_temp_c",
                tier=4,
            )
        )

    cop_val = comp.parameters.get("cop") if "cop" in comp.parameters else comp.parameters.get("COP")
    if cop_val is not None and isinstance(cop_val, (int, float)) and cop_val <= 0:
        issues.append(
            ValidationIssue(
                code="physics.invalid_cop",
                message=f"Component '{name}' COP must be positive, got {cop_val}.",
                path=f"components.{name}.parameters.cop",
                tier=4,
            )
        )
    return issues


def _validate_component_physics_caps(design: PlantDesign) -> list[ValidationIssue]:
    """Validate flow rate limits, pump efficiencies, and delivery temperature requirements."""
    issues = []
    for name, comp in design.components.items():
        issues.extend(_validate_component_flow_and_pumps(name, comp))
        issues.extend(_validate_component_temps_and_cop(name, comp))
    return issues


def _validate_boundary_physics(design: PlantDesign) -> list[ValidationIssue]:
    """Validate boundary inputs against challenge physics caps."""
    issues = []
    for index, b in enumerate(design.boundary_inputs):
        k_lower = b.key.lower()
        if any(w in k_lower for w in ("flow", "rate", "volume_flow", "q_prod")) and isinstance(
            b.value, (int, float)
        ):
            if b.value > MAX_PRODUCTION_FLOW_M3_H:
                issues.append(
                    ValidationIssue(
                        code="physics.boundary_flow_exceeds_cap",
                        message=f"Boundary flow {b.value} m3/h on '{b.component}' exceeds hard challenge cap of {MAX_PRODUCTION_FLOW_M3_H} m3/h per doublet.",
                        path=f"boundary_inputs[{index}].value",
                        tier=4,
                    )
                )
            elif b.value < 0:
                issues.append(
                    ValidationIssue(
                        code="physics.negative_flow",
                        message=f"Boundary flow cannot be negative: {b.value}",
                        path=f"boundary_inputs[{index}].value",
                        tier=4,
                    )
                )
    return issues


def _validate_tier4_physics(design: PlantDesign) -> list[ValidationIssue]:
    """Validate challenge physics constraints: doublet limits, flow caps, and cooling limits."""
    issues = []
    issues.extend(_validate_doublet_balance(design))
    issues.extend(_validate_component_physics_caps(design))
    issues.extend(_validate_boundary_physics(design))
    return issues
