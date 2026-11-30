"""Plant-design configuration loading."""

import json
from pathlib import Path
from typing import Any

from geohack2026.models import (
    BoundaryInput,
    ComponentSpec,
    ConnectionSpec,
    PlantDesign,
    PortConnection,
)


def load_design(path: str | Path) -> PlantDesign:
    """Load a plant design from JSON."""
    source_path = Path(path)
    with source_path.open(encoding="utf-8") as stream:
        payload: dict[str, Any] = json.load(stream)

    components = {
        name: ComponentSpec(
            name=name,
            component_type=spec["type"],
            parameters=dict(spec.get("parameters", {})),
        )
        for name, spec in payload.get("components", {}).items()
    }
    boundary_inputs = tuple(
        BoundaryInput(component=item["component"], key=item["key"], value=item.get("value"))
        for item in payload.get("boundary_inputs", [])
    )
    connections = tuple(_connection_from_payload(item) for item in payload.get("connections", []))

    return PlantDesign(
        metadata=dict(payload.get("metadata", {})),
        components=components,
        boundary_inputs=boundary_inputs,
        connections=connections,
        source_path=source_path,
    )


def _connection_from_payload(item: dict[str, Any]) -> ConnectionSpec:
    if "ports" in item:
        ports = tuple(
            PortConnection(predecessor_output=pair[0], successor_input=pair[1])
            for pair in item["ports"]
        )
    else:
        ports = (
            PortConnection(
                predecessor_output=item["predecessor_output"],
                successor_input=item["successor_input"],
            ),
        )

    return ConnectionSpec(
        predecessor=item["predecessor"],
        successor=item["successor"],
        ports=ports,
    )
