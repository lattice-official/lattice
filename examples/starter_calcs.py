"""Using calculations from lattice-starter.

Run: uv run python examples/starter_calcs.py

This example shows how the starter calc pack works — simple calculations
that scale data and compute rolling changes, tested entirely in-process
with LocalTestRunner.
"""

import numpy as np
import pandas as pd

from lattice_sdk.testing import LocalTestRunner
from lattice_starter.calculations import rolling_change, scaled

# -- Generate synthetic data ------------------------------------------------
# A monotonically increasing series (like a cumulative counter).
dates = pd.bdate_range("2024-01-02", periods=100)
raw_data = pd.Series(np.arange(100, dtype="float64"), index=dates, name="counter")

# -- Set up the runner ------------------------------------------------------
runner = LocalTestRunner()
runner.register_data("metrics:counter", raw_data)
runner.register_calculation(scaled)
runner.register_calculation(rolling_change)

# -- Scaled: multiply by a constant factor ---------------------------------
print("=== Scaled (factor=2.5) ===")
result = runner.compute(
    scaled,
    params={"source": "metrics:counter", "factor": 2.5},
)
print(result.head(10))
print()

print("=== Scaled (factor=-1.0, inverted) ===")
result = runner.compute(
    scaled,
    params={"source": "metrics:counter", "factor": -1.0},
)
print(result.head(10))
print()

# -- Rolling Change: difference vs N days ago -------------------------------
print("=== Rolling Change (window=5) ===")
result = runner.compute(
    rolling_change,
    params={"source": "metrics:counter", "window": 5},
    start_date="2024-03-01",
    end_date="2024-04-30",
)
print(result.head(10))
print()

# With a monotonically increasing series [0, 1, 2, ...], a window of 1
# should always produce 1.0 (since each value is 1 more than the previous).
print("=== Rolling Change (window=1, expect all 1.0) ===")
result = runner.compute(
    rolling_change,
    params={"source": "metrics:counter", "window": 1},
    start_date="2024-03-01",
    end_date="2024-04-30",
)
print(result.head(10))
print(f"All values equal 1.0: {(result == 1.0).all()}")
