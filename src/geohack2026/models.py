"""Core, simulator-independent project models."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ComponentSpec:
    """One named plant component from a design file."""

    name: str
    component_type: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class BoundaryInput:
    """A fixed input supplied to a component."""

    component: str
    key: str
    value: Any


@dataclass(frozen=True)
class PortConnection:
    """One explicitly mapped predecessor-output to successor-input port."""

    predecessor_output: str
    successor_input: str


@dataclass(frozen=True)
class ConnectionSpec:
    """An ordered connection between two named plant components."""

    predecessor: str
    successor: str
    ports: tuple[PortConnection, ...]


@dataclass(frozen=True)
class PlantDesign:
    """Parsed plant configuration independent of the GEMINI runtime."""

    metadata: dict[str, Any]
    components: dict[str, ComponentSpec]
    boundary_inputs: tuple[BoundaryInput, ...]
    connections: tuple[ConnectionSpec, ...]
    source_path: Path
