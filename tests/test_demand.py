"""Tests for demand profile ingestion and processing."""

from pathlib import Path

import pandas as pd
import pytest

from geohack2026.demand import DemandProfile


@pytest.fixture
def raw_data_paths() -> tuple[Path, Path]:
    base_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    heat_path = base_dir / "GEMINI_Heating_Demand_Daily_2027.csv"
    cool_path = base_dir / "GEMINI_Cooling_Demand_Daily_2027.csv"
    return heat_path, cool_path


def test_demand_profile_from_csv(raw_data_paths):
    heat_path, cool_path = raw_data_paths
    profile = DemandProfile.from_csv(heat_path, cool_path)

    summary = profile.summary()
    assert summary.total_days == 365
    assert summary.operational_days == 330
    assert summary.maintenance_days == 35

    assert summary.heating_peak_mw == 30.0
    assert summary.heating_peak_date == "2027-01-28"
    assert summary.heating_total_gwh == 111.668

    assert summary.cooling_peak_mw == 10.0
    assert summary.cooling_peak_date == "2027-07-19"
    assert summary.cooling_total_gwh == 23.743

    assert round(summary.total_combined_gwh, 2) == 135.41


def test_demand_operational_schedule(raw_data_paths):
    heat_path, cool_path = raw_data_paths
    profile = DemandProfile.from_csv(heat_path, cool_path)

    operational_df, maintenance_df = profile.get_operational_schedule(330)
    assert len(operational_df) == 330
    assert len(maintenance_df) == 35
    assert len(operational_df) + len(maintenance_df) == 365

    all_op_df, empty_maint = profile.get_operational_schedule(365)
    assert len(all_op_df) == 365
    assert empty_maint.empty


def test_demand_export_processed(raw_data_paths, tmp_path):
    heat_path, cool_path = raw_data_paths
    profile = DemandProfile.from_csv(heat_path, cool_path)

    csv_out = profile.export_processed(tmp_path)
    assert csv_out.exists()
    assert (tmp_path / "demand_summary_2027.json").exists()


def test_demand_validation_errors(tmp_path):
    bad_heat = tmp_path / "bad_heat.csv"
    bad_heat.write_text("wrong_col,val\n2027-01-01,10\n", encoding="utf-8")
    dummy_cool = tmp_path / "cool.csv"
    dummy_cool.write_text("date,cooling_demand_MWcool\n2027-01-01,5\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected columns"):
        DemandProfile.from_csv(bad_heat, dummy_cool)

    # Test wrong day count
    short_heat = tmp_path / "short_heat.csv"
    short_heat.write_text("date,heating_demand_MWth\n2027-01-01,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 365 daily rows"):
        DemandProfile.from_csv(short_heat, dummy_cool)

    # Generate valid 365 dates
    dates = pd.date_range("2027-01-01", periods=365, freq="D").strftime("%Y-%m-%d")

    # Test negative heating
    neg_heat = tmp_path / "neg_heat.csv"
    heat_df = pd.DataFrame({"date": dates, "heating_demand_MWth": [10.0] * 365})
    heat_df.loc[0, "heating_demand_MWth"] = -5.0
    heat_df.to_csv(neg_heat, index=False)

    valid_cool = tmp_path / "valid_cool.csv"
    cool_df = pd.DataFrame({"date": dates, "cooling_demand_MWcool": [2.0] * 365})
    cool_df.to_csv(valid_cool, index=False)

    with pytest.raises(ValueError, match="Heating demand contains null or negative"):
        DemandProfile.from_csv(neg_heat, valid_cool)

    # Test negative cooling
    valid_heat = tmp_path / "valid_heat.csv"
    heat_df.loc[0, "heating_demand_MWth"] = 10.0
    heat_df.to_csv(valid_heat, index=False)

    neg_cool = tmp_path / "neg_cool.csv"
    cool_df.loc[0, "cooling_demand_MWcool"] = -2.0
    cool_df.to_csv(neg_cool, index=False)

    with pytest.raises(ValueError, match="Cooling demand contains null or negative"):
        DemandProfile.from_csv(valid_heat, neg_cool)
