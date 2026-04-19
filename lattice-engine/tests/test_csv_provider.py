"""Tests for CSVDataProvider."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from lattice_engine.core.csv_provider import CSVDataProvider
from lattice_engine.core.errors import (
    ConfigurationError,
    DataNotFoundError,
    VintageNotSupportedError,
)
from lattice_engine.core.provider import FetchResult


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Create a temp directory with sample CSV files."""
    d = tmp_path / "market_data"
    d.mkdir()

    dates = pd.bdate_range("2024-01-02", "2024-01-31")
    for name, base in [("rate_a", 4.0), ("rate_b", 2.0)]:
        df = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "value": [base + i * 0.01 for i in range(len(dates))],
        })
        df.to_csv(d / f"{name}.csv", index=False)

    return d


@pytest.fixture
def provider(data_dir: Path) -> CSVDataProvider:
    return CSVDataProvider(prefix="test_data", data_dir=data_dir)


class TestFetch:
    async def test_returns_fetchresult_with_series(
        self, provider: CSVDataProvider
    ) -> None:
        result = await provider.fetch("rate_a", date(2024, 1, 2), date(2024, 1, 31))
        assert isinstance(result, FetchResult)
        assert isinstance(result.data, pd.Series)
        assert isinstance(result.data.index, pd.DatetimeIndex)
        assert result.data.dtype == float
        assert len(result.data) > 0

    async def test_vintages_are_kd_equals_obs(
        self, provider: CSVDataProvider
    ) -> None:
        """CSV provider emits kd == obs for every row (append semantics)."""
        result = await provider.fetch("rate_a", date(2024, 1, 2), date(2024, 1, 10))
        assert result.vintages is not None
        assert len(result.vintages) == len(result.data)
        for obs, kd in result.vintages.items():
            assert obs == kd

    async def test_as_of_is_rejected(self, provider: CSVDataProvider) -> None:
        with pytest.raises(VintageNotSupportedError, match="does not support as_of"):
            await provider.fetch(
                "rate_a", date(2024, 1, 2), date(2024, 1, 31),
                as_of=date(2023, 12, 31),
            )

    async def test_supports_vintage_is_false(self, provider: CSVDataProvider) -> None:
        assert provider.supports_vintage() is False

    async def test_series_name_set_to_qualified_source(
        self, provider: CSVDataProvider
    ) -> None:
        result = await provider.fetch("rate_a", date(2024, 1, 2), date(2024, 1, 10))
        assert result.data.name == "test_data:rate_a"

    async def test_date_range_filtering_inclusive(
        self, provider: CSVDataProvider
    ) -> None:
        result = await provider.fetch("rate_a", date(2024, 1, 3), date(2024, 1, 10))
        assert result.data.index.min().date() >= date(2024, 1, 3)
        assert result.data.index.max().date() <= date(2024, 1, 10)

    async def test_full_range_returns_all_data(
        self, provider: CSVDataProvider
    ) -> None:
        result = await provider.fetch("rate_a", date(2024, 1, 1), date(2024, 12, 31))
        dates = pd.bdate_range("2024-01-02", "2024-01-31")
        assert len(result.data) == len(dates)

    async def test_out_of_range_returns_empty_series(
        self, provider: CSVDataProvider
    ) -> None:
        result = await provider.fetch("rate_a", date(2025, 1, 1), date(2025, 12, 31))
        assert len(result.data) == 0
        assert result.vintages == {}

    async def test_unknown_identifier_raises_data_not_found(
        self, provider: CSVDataProvider
    ) -> None:
        with pytest.raises(DataNotFoundError, match="no_such_thing"):
            await provider.fetch("no_such_thing", date(2024, 1, 2), date(2024, 1, 31))

    async def test_values_are_sorted_by_date(
        self, provider: CSVDataProvider
    ) -> None:
        result = await provider.fetch("rate_a", date(2024, 1, 2), date(2024, 1, 31))
        assert result.data.index.is_monotonic_increasing


class TestListIdentifiers:
    async def test_returns_csv_stems(self, provider: CSVDataProvider) -> None:
        ids = await provider.list_identifiers()
        assert sorted(ids) == ["rate_a", "rate_b"]

    async def test_empty_for_missing_directory(self, tmp_path: Path) -> None:
        p = CSVDataProvider(prefix="x", data_dir=tmp_path / "nonexistent")
        assert await p.list_identifiers() == []


class TestValidate:
    async def test_passes_with_valid_directory(
        self, provider: CSVDataProvider
    ) -> None:
        await provider.validate()  # should not raise

    async def test_raises_for_missing_directory(self, tmp_path: Path) -> None:
        p = CSVDataProvider(prefix="x", data_dir=tmp_path / "nonexistent")
        with pytest.raises(ConfigurationError, match="does not exist"):
            await p.validate()

    async def test_raises_for_empty_directory(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        p = CSVDataProvider(prefix="x", data_dir=empty)
        with pytest.raises(ConfigurationError, match="No CSV files"):
            await p.validate()


class TestPrefix:
    def test_prefix_property(self, provider: CSVDataProvider) -> None:
        assert provider.prefix == "test_data"
