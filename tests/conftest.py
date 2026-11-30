"""Skip tests that need the organizer demand files when those are not present."""

from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DEMAND_FILES = (
    "GEMINI_Heating_Demand_Daily_2027.csv",
    "GEMINI_Cooling_Demand_Daily_2027.csv",
)
NEEDS_DEMAND_DATA = {
    "test_agent_candidate_validation_and_simulation",
    "test_demand_profile_from_csv",
    "test_demand_operational_schedule",
    "test_demand_export_processed",
    "test_monte_carlo_simulation_execution",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if all((DATA_DIR / name).is_file() for name in DEMAND_FILES):
        return
    skip = pytest.mark.skip(reason="demand CSV files not found in data/raw/")
    for item in items:
        if item.name in NEEDS_DEMAND_DATA:
            item.add_marker(skip)
