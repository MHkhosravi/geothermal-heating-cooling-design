import json

from geohack2026.config import load_design


def test_load_design_preserves_component_names(tmp_path):
    path = tmp_path / "plant.json"
    path.write_text(
        json.dumps(
            {
                "metadata": {"name": "test", "units": {}},
                "components": {"source": {"type": "adder", "parameters": {}}},
                "boundary_inputs": [],
                "connections": [],
            }
        ),
        encoding="utf-8",
    )

    design = load_design(path)

    assert tuple(design.components) == ("source",)
    assert design.components["source"].component_type == "adder"
