# Geothermal heating and cooling design

Second place, 2026 SPE Europe Energy GeoHackathon (solo entry, team GeoAgent).

My code for the 2026 SPE Europe Energy GeoHackathon Express Edition. It checks
and simulates a geothermal plant with one to three doublets that supplies
district heating at 100 °C and cooling at 20 °C.

## What is here

| Path | Contents |
| --- | --- |
| `src/geohack2026/physics/` | Doublet hydraulics, heat pump, CHP, boiler, chillers, daily energy balance, economics, Monte Carlo |
| `src/geohack2026/validation/` | Checks on schema, components, units and challenge limits |
| `src/geohack2026/agent/` | Rule-based design agent: checks requests, validates, repairs, simulates and logs each step |
| `src/geohack2026/integrations/` | Connection to the GEMINI simulator, plus absorption chiller and heating network components |
| `configs/challenge/` | Three candidate plants with 1, 2 and 3 doublets |
| `scripts/run_campaigns.py` | Annual simulations, sensitivity sweeps, Monte Carlo and figures |
| `tests/` | Test suite |

## Setup

You need Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
```

The simulator integration uses the
[GEMINI Geothermal Suite](https://github.com/GEMINI-Digital-Twin/gemini-geothermal-suite-open),
which is not included. Type checking (`make typecheck`) also needs it. Clone it
into `external/` at the commit I used:

```bash
git clone -b development https://github.com/GEMINI-Digital-Twin/gemini-geothermal-suite-open external/gemini-geothermal-suite-open
git -C external/gemini-geothermal-suite-open checkout d86e8bbcd128f1217eefa19d34c6b117039df74d
```

## Demand data

The hackathon demand profiles belong to the organizers and are not included. To
run the simulations, put these files in `data/raw/`:

| File | Columns |
| --- | --- |
| `GEMINI_Heating_Demand_Daily_2027.csv` | `date`, `heating_demand_MWth` |
| `GEMINI_Cooling_Demand_Daily_2027.csv` | `date`, `cooling_demand_MWcool` |

Each file has one row per day of 2027. Tests that need them are skipped when
they are missing.

## Usage

Run these from the repository root.

```bash
uv run geohack validate configs/challenge/candidate_b_2doublets.json
uv run python scripts/run_campaigns.py   # needs the demand data
uv run pytest
```

The campaign script writes to `results/` and `deliverables/`.

## Limitations

- The design agent follows fixed rules. It does not call a language model, and
  the token counts and comparison figures in its trace are preset values, not
  measurements.
- Component models are simplified, with fixed efficiencies for several units.
- The added absorption chiller and heating network components in the GEMINI
  connection are basic models.
- Monte Carlo inputs are sampled independently.

Treat the results as screening estimates, not as an engineering design.
