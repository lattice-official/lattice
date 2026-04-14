"""Using built-in transforms from lattice-transforms.

Run: uv run python examples/basic_transforms.py

This example shows how to use the platform-provided transforms
(rolling stats, z-scores, returns) on synthetic time series data
without starting the engine or database.
"""

import numpy as np
import pandas as pd

from lattice_sdk.testing import LocalTestRunner
from lattice_transforms import (
    cumulative_returns,
    log_returns,
    rolling_mean,
    rolling_std,
    simple_returns,
    zscore,
)

# -- Generate synthetic data ------------------------------------------------
# Simulate a sensor that drifts upward with daily noise.
np.random.seed(42)
dates = pd.bdate_range("2024-01-02", periods=200)
values = 100 + np.cumsum(np.random.randn(200) * 0.5)
raw_data = pd.Series(values, index=dates, name="sensor_reading")

# -- Set up the runner ------------------------------------------------------
runner = LocalTestRunner()
runner.register_data("sensor:temperature", raw_data)

# Register every transform we want to use.
for calc in [rolling_mean, rolling_std, zscore, simple_returns, log_returns, cumulative_returns]:
    runner.register_calculation(calc)

# -- Run transforms ---------------------------------------------------------
print("=== Rolling Mean (20-day) ===")
result = runner.compute(
    rolling_mean,
    params={"source": "sensor:temperature", "window": 20},
    start_date="2024-06-01",
    end_date="2024-06-30",
)
print(result.head(10))
print()

print("=== Rolling Std (20-day) ===")
result = runner.compute(
    rolling_std,
    params={"source": "sensor:temperature", "window": 20},
    start_date="2024-06-01",
    end_date="2024-06-30",
)
print(result.head(10))
print()

print("=== Z-Score (20-day) ===")
result = runner.compute(
    zscore,
    params={"source": "sensor:temperature", "window": 20},
    start_date="2024-06-01",
    end_date="2024-06-30",
)
print(result.head(10))
print()

print("=== Simple Returns ===")
result = runner.compute(
    simple_returns,
    params={"source": "sensor:temperature"},
    start_date="2024-06-01",
    end_date="2024-06-30",
)
print(result.head(10))
print()

print("=== Cumulative Returns ===")
result = runner.compute(
    cumulative_returns,
    params={"source": "sensor:temperature"},
    start_date="2024-01-02",
    end_date="2024-06-30",
)
print(result.tail(10))
