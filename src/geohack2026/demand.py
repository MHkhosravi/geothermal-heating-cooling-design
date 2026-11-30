"""Load, check and summarise the 2027 demand profiles."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

DAYS_IN_YEAR = 365
DEFAULT_OPERATIONAL_DAYS = 330
HOURS_PER_DAY = 24.0
MWH_PER_GWH = 1000.0


@dataclass(frozen=True)
class DemandSummary:
    """Summary metrics for heating and cooling demand profiles."""

    total_days: int
    operational_days: int
    maintenance_days: int
    heating_peak_mw: float
    heating_peak_date: str
    heating_min_mw: float
    heating_mean_mw: float
    heating_total_gwh: float
    cooling_peak_mw: float
    cooling_peak_date: str
    cooling_min_mw: float
    cooling_mean_mw: float
    cooling_total_gwh: float
    total_combined_gwh: float


class DemandProfile:
    """Annual heating and cooling demand series with validation and operational windowing."""

    def __init__(self, df: pd.DataFrame) -> None:
        """Initialize demand profile with validated dataframe."""
        self.df = df

    @classmethod
    def from_csv(
        cls,
        heating_path: str | Path,
        cooling_path: str | Path,
    ) -> "DemandProfile":
        """Load and validate heating and cooling profiles from CSV files."""
        heat_df = pd.read_csv(heating_path)
        cool_df = pd.read_csv(cooling_path)

        for col, expected in (
            ("heating_demand_MWth", heat_df),
            ("cooling_demand_MWcool", cool_df),
        ):
            if "date" not in expected.columns or col not in expected.columns:
                msg = f"Expected columns 'date' and '{col}' in demand CSV."
                raise ValueError(msg)

        heat_df["date"] = pd.to_datetime(heat_df["date"])
        cool_df["date"] = pd.to_datetime(cool_df["date"])

        merged = heat_df.merge(cool_df, on="date", how="inner")
        if len(merged) != DAYS_IN_YEAR:
            msg = f"Expected {DAYS_IN_YEAR} daily rows for 2027, found {len(merged)}."
            raise ValueError(msg)

        heat_series = merged["heating_demand_MWth"]
        if heat_series.isna().any() or (heat_series < 0).any():
            msg = "Heating demand contains null or negative values."
            raise ValueError(msg)

        cool_series = merged["cooling_demand_MWcool"]
        if cool_series.isna().any() or (cool_series < 0).any():
            msg = "Cooling demand contains null or negative values."
            raise ValueError(msg)

        merged["heating_mwh"] = heat_series * HOURS_PER_DAY
        merged["cooling_mwh"] = cool_series * HOURS_PER_DAY
        merged["combined_mwh"] = merged["heating_mwh"] + merged["cooling_mwh"]

        return cls(merged)

    def summary(self, operational_days: int = DEFAULT_OPERATIONAL_DAYS) -> DemandSummary:
        """Compute statistical summary for annual profiles."""
        h_col = self.df["heating_demand_MWth"]
        c_col = self.df["cooling_demand_MWcool"]

        h_peak_idx = h_col.idxmax()
        c_peak_idx = c_col.idxmax()

        h_total_gwh = float(self.df["heating_mwh"].sum() / MWH_PER_GWH)
        c_total_gwh = float(self.df["cooling_mwh"].sum() / MWH_PER_GWH)

        return DemandSummary(
            total_days=len(self.df),
            operational_days=operational_days,
            maintenance_days=len(self.df) - operational_days,
            heating_peak_mw=round(float(h_col.max()), 3),
            heating_peak_date=str(self.df.loc[h_peak_idx, "date"].strftime("%Y-%m-%d")),
            heating_min_mw=round(float(h_col.min()), 3),
            heating_mean_mw=round(float(h_col.mean()), 3),
            heating_total_gwh=round(h_total_gwh, 3),
            cooling_peak_mw=round(float(c_col.max()), 3),
            cooling_peak_date=str(self.df.loc[c_peak_idx, "date"].strftime("%Y-%m-%d")),
            cooling_min_mw=round(float(c_col.min()), 3),
            cooling_mean_mw=round(float(c_col.mean()), 3),
            cooling_total_gwh=round(c_total_gwh, 3),
            total_combined_gwh=round(h_total_gwh + c_total_gwh, 3),
        )

    def get_operational_schedule(
        self, operational_days: int = DEFAULT_OPERATIONAL_DAYS
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split into operational days (330) and scheduled maintenance days (35).

        Maintenance is scheduled during contiguous lowest combined demand period in shoulder season.
        """
        if operational_days >= len(self.df):
            return self.df.copy(), pd.DataFrame()

        window_size = len(self.df) - operational_days
        rolling_load = self.df["combined_mwh"].rolling(window=window_size, center=False).sum()

        min_idx = rolling_load.idxmin()
        maint_start = int(min_idx - window_size + 1)
        maint_end = int(min_idx)

        maint_mask = (self.df.index >= maint_start) & (self.df.index <= maint_end)
        operational_df = self.df.loc[~maint_mask].copy().reset_index(drop=True)
        maintenance_df = self.df.loc[maint_mask].copy().reset_index(drop=True)

        return operational_df, maintenance_df

    def export_processed(self, output_dir: str | Path) -> Path:
        """Export cleaned operational and summary files to destination."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        csv_file = out_path / "demand_daily_2027.csv"
        self.df.to_csv(csv_file, index=False)

        summary_file = out_path / "demand_summary_2027.json"
        with summary_file.open("w", encoding="utf-8") as stream:
            json.dump(asdict(self.summary()), stream, indent=2)

        return csv_file
