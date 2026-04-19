"""Tests for CoreDataRegistry."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from lattice_engine.core.errors import (
    ConfigurationError,
    UnknownProviderError,
    VintageNotSupportedError,
)
from lattice_engine.core.provider import CoreDataProvider, FetchResult
from lattice_engine.core.registry import CoreDataRegistry


# ---------------------------------------------------------------------------
# Stub providers for unit testing (no filesystem dependency)
# ---------------------------------------------------------------------------

class StubProvider(CoreDataProvider):
    """Minimal non-vintage provider that returns canned data."""

    def __init__(self, prefix: str, data: dict[str, pd.Series] | None = None) -> None:
        self._prefix = prefix
        self._data = data or {}

    @property
    def prefix(self) -> str:
        return self._prefix

    async def fetch(
        self,
        identifier: str,
        start_date: date,
        end_date: date,
        as_of: date | None = None,
    ) -> FetchResult:
        if as_of is not None:
            raise VintageNotSupportedError(f"{self._prefix} does not support as_of")
        if identifier not in self._data:
            from lattice_engine.core.errors import DataNotFoundError
            raise DataNotFoundError(identifier)
        series = self._data[identifier]
        vintages = {idx.date(): idx.date() for idx in series.index}
        return FetchResult(data=series, vintages=vintages)

    async def list_identifiers(self) -> list[str]:
        return sorted(self._data)

    async def validate(self) -> None:
        pass


class VintageStubProvider(StubProvider):
    """Stub provider that reports it supports vintages."""

    def supports_vintage(self) -> bool:
        return True

    async def fetch(
        self,
        identifier: str,
        start_date: date,
        end_date: date,
        as_of: date | None = None,
    ) -> FetchResult:
        # Ignore as_of in this stub — we just prove the call is allowed.
        if identifier not in self._data:
            from lattice_engine.core.errors import DataNotFoundError
            raise DataNotFoundError(identifier)
        series = self._data[identifier]
        vintages = {idx.date(): idx.date() for idx in series.index}
        return FetchResult(data=series, vintages=vintages)


class FailingValidateProvider(StubProvider):
    """Provider whose validate() always raises."""

    async def validate(self) -> None:
        raise ConfigurationError("bad config")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_series() -> pd.Series:
    idx = pd.bdate_range("2024-01-02", periods=5)
    return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx)


@pytest.fixture
def registry(sample_series: pd.Series) -> CoreDataRegistry:
    reg = CoreDataRegistry()
    reg.register(StubProvider("market_data", {"rate_10y": sample_series}))
    return reg


class TestResolve:
    def test_splits_prefix_and_identifier(self, registry: CoreDataRegistry) -> None:
        provider, identifier = registry.resolve("market_data:rate_10y")
        assert provider.prefix == "market_data"
        assert identifier == "rate_10y"

    def test_unknown_prefix_raises(self, registry: CoreDataRegistry) -> None:
        with pytest.raises(UnknownProviderError, match="No provider for prefix"):
            registry.resolve("other:something")

    def test_malformed_no_colon_raises(self, registry: CoreDataRegistry) -> None:
        with pytest.raises(UnknownProviderError, match="Invalid source string"):
            registry.resolve("no_colon_here")

    def test_empty_identifier_raises(self, registry: CoreDataRegistry) -> None:
        with pytest.raises(UnknownProviderError, match="Invalid source string"):
            registry.resolve("market_data:")


class TestFetch:
    async def test_routes_to_correct_provider(
        self, registry: CoreDataRegistry, sample_series: pd.Series
    ) -> None:
        result = await registry.fetch(
            "market_data:rate_10y", date(2024, 1, 2), date(2024, 1, 8)
        )
        assert isinstance(result, FetchResult)
        pd.testing.assert_series_equal(result.data, sample_series)
        # CSV-style vintages: kd == obs for every row
        assert result.vintages is not None
        for obs, kd in result.vintages.items():
            assert obs == kd

    async def test_unknown_prefix_raises(self, registry: CoreDataRegistry) -> None:
        with pytest.raises(UnknownProviderError):
            await registry.fetch("other:x", date(2024, 1, 2), date(2024, 1, 8))

    async def test_as_of_rejected_on_non_vintage_provider(
        self, registry: CoreDataRegistry
    ) -> None:
        with pytest.raises(VintageNotSupportedError):
            await registry.fetch(
                "market_data:rate_10y",
                date(2024, 1, 2),
                date(2024, 1, 8),
                as_of=date(2023, 12, 31),
            )

    async def test_as_of_accepted_on_vintage_provider(
        self, sample_series: pd.Series
    ) -> None:
        reg = CoreDataRegistry()
        reg.register(VintageStubProvider("econ", {"cpi": sample_series}))
        result = await reg.fetch(
            "econ:cpi",
            date(2024, 1, 2),
            date(2024, 1, 8),
            as_of=date(2023, 12, 31),
        )
        assert isinstance(result, FetchResult)


class TestSupportsVintage:
    def test_non_vintage_returns_false(self, registry: CoreDataRegistry) -> None:
        assert registry.supports_vintage("market_data:rate_10y") is False

    def test_vintage_returns_true(self, sample_series: pd.Series) -> None:
        reg = CoreDataRegistry()
        reg.register(VintageStubProvider("econ", {"cpi": sample_series}))
        assert reg.supports_vintage("econ:cpi") is True


class TestRegister:
    def test_duplicate_prefix_raises(self, registry: CoreDataRegistry) -> None:
        with pytest.raises(ValueError, match="Duplicate provider prefix"):
            registry.register(StubProvider("market_data"))

    def test_multiple_prefixes(self) -> None:
        reg = CoreDataRegistry()
        reg.register(StubProvider("a"))
        reg.register(StubProvider("b"))
        assert sorted(reg.get_prefixes()) == ["a", "b"]


class TestGetPrefixes:
    def test_returns_registered_prefixes(self, registry: CoreDataRegistry) -> None:
        assert registry.get_prefixes() == ["market_data"]

    def test_empty_registry(self) -> None:
        assert CoreDataRegistry().get_prefixes() == []


class TestIsCoreData:
    def test_true_for_registered_prefix(self, registry: CoreDataRegistry) -> None:
        assert registry.is_core_data("market_data:rate_10y") is True

    def test_false_for_unknown_prefix(self, registry: CoreDataRegistry) -> None:
        assert registry.is_core_data("other:rate_10y") is False

    def test_false_for_bare_string(self, registry: CoreDataRegistry) -> None:
        assert registry.is_core_data("no_colon") is False


class TestValidateAll:
    async def test_passes_when_all_valid(self, registry: CoreDataRegistry) -> None:
        await registry.validate_all()  # should not raise

    async def test_raises_on_first_failure(self) -> None:
        reg = CoreDataRegistry()
        reg.register(StubProvider("good"))
        reg.register(FailingValidateProvider("bad"))
        with pytest.raises(ConfigurationError, match="bad config"):
            await reg.validate_all()
