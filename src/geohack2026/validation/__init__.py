"""Validation package for plant designs and physical constraints."""

from geohack2026.validation.plant import (
    KNOWN_GEMINI_COMPONENT_TYPES,
    MAX_BRINE_COOLING_DELTA_T_C,
    MAX_DOUBLETS,
    MAX_PRODUCTION_FLOW_M3_H,
    MIN_DOUBLETS,
    MIN_STABLE_FLOW_M3_H,
    REQUIRED_COOLING_SUPPLY_TEMP_C,
    REQUIRED_HEATING_SUPPLY_TEMP_C,
    ValidationIssue,
    ValidationReport,
    validate_design,
)

__all__ = [
    "KNOWN_GEMINI_COMPONENT_TYPES",
    "MAX_BRINE_COOLING_DELTA_T_C",
    "MAX_DOUBLETS",
    "MAX_PRODUCTION_FLOW_M3_H",
    "MIN_DOUBLETS",
    "MIN_STABLE_FLOW_M3_H",
    "REQUIRED_COOLING_SUPPLY_TEMP_C",
    "REQUIRED_HEATING_SUPPLY_TEMP_C",
    "ValidationIssue",
    "ValidationReport",
    "validate_design",
]
