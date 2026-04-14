"""Cross-pack dependencies: combining lattice-transforms with custom calcs.

Run: uv run python examples/cross_pack.py

This example shows how a custom calculation can depend on a calculation
from another pack. Here we define `deviation_from_mean` which uses
`rolling_mean` from lattice-transforms as an upstream dependency.

The engine resolves the full DAG across packs automatically. With
LocalTestRunner you just register both functions.
"""

import numpy as np
import pandas as pd

from lattice_sdk import Dep, Param, calculation
from lattice_sdk.testing import LocalTestRunner
from lattice_transforms import rolling_mean, rolling_std

# ---------------------------------------------------------------------------
# Define custom calculations that depend on lattice-transforms
# ---------------------------------------------------------------------------


@calculation(lookback=0, description="How far the current value deviates from its rolling mean")
def deviation_from_mean(
    data: pd.Series = Dep(source=Param("source")),
    smoothed: pd.Series = Dep(source="rolling_mean", window=Param("window")),
) -> pd.Series:
    return data - smoothed


@calculation(lookback=0, description="Normalized deviation: (value - mean) / std")
def normalized_deviation(
    deviation: pd.Series = Dep(source="deviation_from_mean"),
    volatility: pd.Series = Dep(source="rolling_std"),
) -> pd.Series:
    return deviation / volatility


# ---------------------------------------------------------------------------
# Run the examples
# ---------------------------------------------------------------------------

# Generate synthetic data — a signal with trend + noise.
np.random.seed(42)
dates = pd.bdate_range("2024-01-02", periods=200)
trend = np.linspace(50, 80, 200)
noise = np.random.randn(200) * 3
raw_data = pd.Series(trend + noise, index=dates, name="signal")

# Set up runner with calcs from both packs.
runner = LocalTestRunner()
runner.register_data("sensors:pressure", raw_data)

# From lattice-transforms (another pack):
runner.register_calculation(rolling_mean)
runner.register_calculation(rolling_std)

# Our custom calcs:
runner.register_calculation(deviation_from_mean)
runner.register_calculation(normalized_deviation)

# -- Deviation from mean ---------------------------------------------------
print("=== Deviation from Rolling Mean (20-day) ===")
print("Shows how far each value is from its 20-day moving average.\n")

result = runner.compute(
    deviation_from_mean,
    params={"source": "sensors:pressure", "window": 20},
    start_date="2024-06-01",
    end_date="2024-06-30",
)
print(result.head(10))
print()

# -- Normalized deviation (chains two cross-pack deps) ---------------------
print("=== Normalized Deviation (20-day) ===")
print("Deviation divided by rolling std — similar to a z-score,")
print("built by composing transforms from two different packs.\n")

result = runner.compute(
    normalized_deviation,
    params={"source": "sensors:pressure", "window": 20},
    start_date="2024-06-01",
    end_date="2024-06-30",
)
print(result.head(10))
print()

# -- Show the DAG structure ------------------------------------------------
print("=== Dependency Chain ===")
print("normalized_deviation")
print("  ├── deviation_from_mean        (custom)")
print("  │     ├── sensors:pressure      (raw data)")
print("  │     └── rolling_mean          (lattice-transforms)")
print("  │           └── sensors:pressure")
print("  └── rolling_std                (lattice-transforms)")
print("        └── sensors:pressure")
