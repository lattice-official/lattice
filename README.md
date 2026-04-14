# Lattice

Lattice is a memoized computation graph engine for time series data. You define calculations as Python functions, declare their dependencies, and Lattice handles the rest — resolving the dependency graph, expanding lookback windows, caching results in PostgreSQL, and distributing work across isolated worker processes. Feed it any time series data (sensor readings, metrics, signals) and compose calculations into arbitrarily deep DAGs.

## Prerequisites

- **Python 3.13+**
- **Docker** (for PostgreSQL)
- **[uv](https://docs.astral.sh/uv/)** package manager

## Quick Start

```bash
# Start PostgreSQL
docker compose up -d

# Install all packages
uv sync

# Run the engine
python -m lattice_engine
# → http://localhost:8000
```

Verify it's running:

```bash
curl http://localhost:8000/health
```

## Project Structure

| Package | Purpose |
|---------|---------|
| `lattice-engine` | Core engine — API server, DAG resolver, cache, worker management |
| `lattice-sdk` | Lightweight SDK — `@calculation` decorator, `Dep()`, `Param()`, worker harness, `LocalTestRunner` |
| `lattice-transforms` | Built-in generic transforms (rolling stats, z-scores, returns) |
| `lattice-starter` | Minimal starter template for building your own calc pack |

## Loading Data

Lattice loads time series from data providers configured in `lattice_config.yaml`. The built-in CSV provider reads files from a directory:

```yaml
core_data:
  providers:
    - type: csv
      prefix: sensor_data
      params:
        data_dir: ./data/sensor_data
```

Each CSV file should have two columns — a date index and a value column:

```csv
date,value
2024-01-02,42.5
2024-01-03,43.1
2024-01-04,41.8
```

The data source name is `{prefix}:{filename_without_extension}`. For example, `./data/sensor_data/temperature.csv` becomes `sensor_data:temperature`.

## Running Calculations

### List available calculations

```bash
curl http://localhost:8000/calculations
```

### Execute a calculation

```bash
curl -X POST http://localhost:8000/calculate \
  -H "Content-Type: application/json" \
  -d '{
    "calc": "rolling_mean",
    "params": {"source": "sensor_data:temperature", "window": 20},
    "date_range": {"start": "2024-01-01", "end": "2024-12-31"},
    "mode": "eod"
  }'
```

**Fields:**
- `calc` — name of the calculation
- `params` — calculation parameters (data source, window size, etc.)
- `date_range` — start and end dates
- `mode` — `"eod"` (fully cached) or `"live"` (historical dates from cache, today's value recomputed fresh and never cached)

### View the dependency graph

```bash
curl "http://localhost:8000/calculations/rolling_mean/graph?start=2024-01-01&end=2024-12-31&params=%7B%22source%22:%22sensor_data:temperature%22,%22window%22:20%7D"
```

## Writing a Calc Pack

Use `lattice-starter` as a template. A calc pack has three parts:

### 1. Calculation functions

```python
# src/my_calcpack/calculations.py
import pandas as pd
from lattice_sdk import Dep, Param, calculation

@calculation(lookback=0, description="Multiply a series by a constant factor")
def scaled(
    data: pd.Series = Dep(source=Param("source")),
    factor: float = Param("factor"),
) -> pd.Series:
    return data * factor

@calculation(
    lookback_param="window",
    description="Difference between current value and value N days ago",
)
def rolling_change(
    data: pd.Series = Dep(source=Param("source")),
    window: int = Param("window"),
) -> pd.Series:
    return data - data.shift(window)
```

**Key concepts:**
- `@calculation` — registers a function as a Lattice calculation
- `Dep(source=...)` — declares an upstream dependency (another calculation or a data source)
- `Param("name")` — a parameter supplied at request time
- `lookback=N` — how many extra historical days the engine fetches to avoid leading NaNs
- `lookback_param="name"` — dynamic lookback derived from a parameter value

### 2. Manifest file

Every calc pack needs a `calc_manifest.yaml` that declares its calculations:

```yaml
calc_pack:
  name: my-calcpack
  package: my_calcpack
  version: "0.1.0"
  requires_python: ">=3.13"

calculations:
  - name: scaled
    description: "Multiply a series by a constant factor"
    lookback: 0
    dependencies:
      data:
        source: { param: source }
    parameters:
      source:
        type: string
        required: true
      factor:
        type: float
        required: true

  - name: rolling_change
    description: "Difference between current value and value N days ago"
    lookback_param: window
    dependencies:
      data:
        source: { param: source }
    parameters:
      source:
        type: string
        required: true
      window:
        type: int
        required: true
```

### 3. Register in engine config

Add your calc pack to `lattice_config.yaml`:

```yaml
calc_packs:
  - name: my-calcpack
    path: ./my-calcpack
    python: .venv/bin/python
    max_workers: 2
    restart_policy: always
```

## Cross-Pack Dependencies

Calculations can depend on calculations from other packs. The engine resolves the full DAG and dispatches each node to its owning pack's workers automatically.

For example, a calc in your pack that consumes `rolling_mean` from `lattice-transforms`:

```python
# src/my_calcpack/calculations.py
@calculation(lookback=0, description="How far the current value deviates from its rolling mean")
def deviation_from_mean(
    data: pd.Series = Dep(source=Param("source")),
    smoothed: pd.Series = Dep(source="rolling_mean", window=Param("window")),
) -> pd.Series:
    return data - smoothed
```

Here `smoothed` points to `rolling_mean` (owned by `lattice-transforms`) and forwards the `window` parameter to it. The engine builds a DAG across both packs:

```
sensor_data:temperature
    ├── deviation_from_mean  (my-calcpack)
    └── rolling_mean         (lattice-transforms)
            └── deviation_from_mean
```

Add it to your manifest:

```yaml
  - name: deviation_from_mean
    description: "How far the current value deviates from its rolling mean"
    lookback: 0
    dependencies:
      data:
        source: { param: source }
      smoothed:
        source: rolling_mean
        params:
          window: { param: window }
    parameters:
      source:
        type: string
        required: true
      window:
        type: int
        required: true
```

Call it via the API — the engine handles cross-pack orchestration transparently:

```bash
curl -X POST http://localhost:8000/calculate \
  -H "Content-Type: application/json" \
  -d '{
    "calc": "deviation_from_mean",
    "params": {"source": "sensor_data:temperature", "window": 20},
    "date_range": {"start": "2024-01-01", "end": "2024-12-31"},
    "mode": "eod"
  }'
```

You can test cross-pack chains locally too — just register both functions:

```python
from lattice_transforms.stats import rolling_mean
from my_calcpack.calculations import deviation_from_mean

runner = LocalTestRunner()
runner.register_data("test:data", my_series)
runner.register_calculation(rolling_mean)
runner.register_calculation(deviation_from_mean)

result = runner.compute(
    deviation_from_mean,
    params={"source": "test:data", "window": 20},
)
```

## Testing with LocalTestRunner

The SDK includes `LocalTestRunner` for testing calculations in-process without starting the engine or database.

```python
import numpy as np
import pandas as pd
import pytest
from lattice_sdk.testing import LocalTestRunner
from my_calcpack.calculations import scaled, rolling_change


def _make_series(n: int = 100, start: str = "2024-01-02") -> pd.Series:
    dates = pd.bdate_range(start, periods=n)
    return pd.Series(np.arange(n, dtype="float64"), index=dates, name="test")


@pytest.fixture()
def runner() -> LocalTestRunner:
    r = LocalTestRunner()
    r.register_data("test:data", _make_series())
    r.register_calculation(scaled)
    r.register_calculation(rolling_change)
    return r


class TestScaled:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            scaled, params={"source": "test:data", "factor": 2.0}
        )
        expected = _make_series() * 2.0
        pd.testing.assert_series_equal(result, expected, check_names=False)


class TestRollingChange:
    def test_lookback_prevents_leading_nans(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_change,
            params={"source": "test:data", "window": 10},
            start_date="2024-03-01",
            end_date="2024-06-30",
        )
        assert result.index[0] >= pd.Timestamp("2024-03-01")
        assert not pd.isna(result.iloc[0])
```

**LocalTestRunner methods:**
- `register_data(name, series)` — register a mock data source
- `register_calculation(fn)` — register a calculation for dependency resolution
- `compute(fn, params, start_date, end_date)` — execute a calculation in-process

Run tests:

```bash
uv run pytest
```

## Examples

The `examples/` folder has runnable scripts that work without the engine or database:

```bash
# Built-in transforms: rolling stats, z-scores, returns
uv run python examples/basic_transforms.py

# Starter calc pack: scaled, rolling_change
uv run python examples/starter_calcs.py

# Cross-pack: custom calcs that depend on lattice-transforms
uv run python examples/cross_pack.py
```

## Built-in Transforms

The `lattice-transforms` package provides generic calculations you can compose with your own:

| Calculation | Description | Parameters |
|-------------|-------------|------------|
| `rolling_mean` | Rolling arithmetic mean | `source`, `window` |
| `rolling_std` | Rolling standard deviation | `source`, `window` |
| `rolling_min` | Rolling minimum | `source`, `window` |
| `rolling_max` | Rolling maximum | `source`, `window` |
| `zscore` | Rolling z-score: (value - mean) / std | `source`, `window` |
| `percentile_rank` | Rolling percentile rank (0–100) | `source`, `window` |
| `simple_returns` | Simple daily returns (percentage change) | `source` |
| `log_returns` | Logarithmic daily returns | `source` |
| `cumulative_returns` | Cumulative returns from first date | `source` |

## Development

```bash
# Lint
uv run ruff check .

# Type check
uv run mypy .

# Run all tests
uv run pytest

# Format
uv run ruff format .
```

Pre-commit hooks are configured — install them with:

```bash
uv run pre-commit install
```
