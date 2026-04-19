"""CatalogService — CRUD + constraint coverage."""

from __future__ import annotations

import datetime

import pytest

from lattice_engine.catalog.errors import (
    CatalogEntryNotFoundError,
    DuplicateSymbolError,
    InvalidCatalogEntryError,
)
from lattice_engine.catalog.models import (
    CatalogEntryCreate,
    CatalogEntryUpdate,
)
from lattice_engine.catalog.service import CatalogService


def _derived(symbol: str, **overrides) -> CatalogEntryCreate:
    payload: dict = dict(
        symbol=symbol,
        kind="derived",
        calc="rolling_mean",
        params={"source": "market_data:rate", "window": 20},
        country="US",
        concept="RATE",
        frequency="D",
        unit="pct",
    )
    payload.update(overrides)
    return CatalogEntryCreate(**payload)


def _raw(symbol: str, **overrides) -> CatalogEntryCreate:
    payload: dict = dict(
        symbol=symbol,
        kind="raw",
        source="market_data:rate",
        country="US",
        concept="RATE_RAW",
        frequency="D",
    )
    payload.update(overrides)
    return CatalogEntryCreate(**payload)


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------


class TestCreate:
    async def test_derived_round_trip(self, catalog_service: CatalogService) -> None:
        created = await catalog_service.create(_derived("US.RATE.MEAN20"))
        assert created.symbol == "US.RATE.MEAN20"
        assert created.kind == "derived"
        assert created.calc == "rolling_mean"
        assert created.batch_enabled is False
        assert created.canonical is False
        assert created.tags == {}
        assert created.created_at is not None

    async def test_raw_round_trip(self, catalog_service: CatalogService) -> None:
        created = await catalog_service.create(_raw("US.RATE.RAW"))
        assert created.kind == "raw"
        assert created.source == "market_data:rate"
        assert created.calc is None and created.params is None

    async def test_duplicate_symbol_raises(
        self, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_derived("dupe"))
        with pytest.raises(DuplicateSymbolError):
            await catalog_service.create(_derived("dupe"))

    async def test_two_canonical_same_dims_rejected(
        self, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_derived("a", canonical=True))
        with pytest.raises(InvalidCatalogEntryError):
            await catalog_service.create(_derived("b", canonical=True))

    async def test_two_canonical_different_dims_ok(
        self, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_derived("a", canonical=True))
        # Different concept => different partial-unique tuple
        other = await catalog_service.create(
            _derived("b", canonical=True, concept="OTHER")
        )
        assert other.canonical is True


# ---------------------------------------------------------------------------
# Pydantic validation (mirrors CHECK constraints)
# ---------------------------------------------------------------------------


class TestPayloadValidation:
    def test_raw_with_calc_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not set calc or params"):
            CatalogEntryCreate(
                symbol="x", kind="raw", source="s", calc="bogus",
            )

    def test_derived_missing_calc_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires both calc and params"):
            CatalogEntryCreate(symbol="x", kind="derived", params={})

    def test_both_history_fields_rejected(self) -> None:
        with pytest.raises(ValueError, match="at most one"):
            CatalogEntryCreate(
                symbol="x", kind="derived", calc="c", params={},
                batch_history_depth=5,
                batch_history_start=datetime.date(2020, 1, 1),
            )

    def test_batch_enabled_without_history_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires batch_history"):
            CatalogEntryCreate(
                symbol="x", kind="derived", calc="c", params={},
                batch_enabled=True,
            )

    def test_raw_batch_enabled_rejected(self) -> None:
        with pytest.raises(ValueError, match="only valid for kind='derived'"):
            CatalogEntryCreate(
                symbol="x", kind="raw", source="s",
                batch_enabled=True, batch_history_depth=10,
            )


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


class TestRead:
    async def test_get_by_id(self, catalog_service: CatalogService) -> None:
        created = await catalog_service.create(_derived("a"))
        fetched = await catalog_service.get(created.id)
        assert fetched.symbol == "a"

    async def test_get_by_symbol(self, catalog_service: CatalogService) -> None:
        await catalog_service.create(_derived("a"))
        fetched = await catalog_service.get_by_symbol("a")
        assert fetched.symbol == "a"

    async def test_get_missing_raises(self, catalog_service: CatalogService) -> None:
        import uuid
        with pytest.raises(CatalogEntryNotFoundError):
            await catalog_service.get(uuid.uuid4())

    async def test_get_by_symbol_missing_raises(
        self, catalog_service: CatalogService
    ) -> None:
        with pytest.raises(CatalogEntryNotFoundError):
            await catalog_service.get_by_symbol("nope")

    async def test_list_filters_by_kind(
        self, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_derived("d1"))
        await catalog_service.create(_raw("r1"))
        derived_only = await catalog_service.list(kind="derived")
        assert {e.symbol for e in derived_only} == {"d1"}

    async def test_list_batch_enabled(
        self, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_derived("on", batch_enabled=True, batch_history_depth=30))
        await catalog_service.create(_derived("off", concept="OTHER"))
        enabled = await catalog_service.list_batch_enabled()
        assert {e.symbol for e in enabled} == {"on"}


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------


class TestUpdate:
    async def test_enable_batch(self, catalog_service: CatalogService) -> None:
        created = await catalog_service.create(_derived("a"))
        updated = await catalog_service.update(
            created.id,
            CatalogEntryUpdate(batch_enabled=True, batch_history_depth=365),
        )
        assert updated.batch_enabled is True
        assert updated.batch_history_depth == 365

    async def test_partial_update_keeps_other_fields(
        self, catalog_service: CatalogService
    ) -> None:
        created = await catalog_service.create(_derived("a"))
        updated = await catalog_service.update(
            created.id, CatalogEntryUpdate(description="new desc"),
        )
        assert updated.description == "new desc"
        assert updated.calc == created.calc

    async def test_update_violating_one_of_rejected(
        self, catalog_service: CatalogService
    ) -> None:
        created = await catalog_service.create(
            _derived("a", batch_enabled=True, batch_history_depth=30),
        )
        with pytest.raises(InvalidCatalogEntryError):
            await catalog_service.update(
                created.id,
                CatalogEntryUpdate(batch_history_start=datetime.date(2020, 1, 1)),
            )

    async def test_update_to_canonical_when_other_exists_rejected(
        self, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_derived("first", canonical=True))
        second = await catalog_service.create(_derived("second"))
        with pytest.raises(InvalidCatalogEntryError):
            await catalog_service.update(
                second.id, CatalogEntryUpdate(canonical=True),
            )


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


class TestDelete:
    async def test_delete_round_trip(self, catalog_service: CatalogService) -> None:
        created = await catalog_service.create(_derived("a"))
        await catalog_service.delete(created.id)
        with pytest.raises(CatalogEntryNotFoundError):
            await catalog_service.get(created.id)

    async def test_delete_missing_raises(
        self, catalog_service: CatalogService
    ) -> None:
        import uuid
        with pytest.raises(CatalogEntryNotFoundError):
            await catalog_service.delete(uuid.uuid4())


# ---------------------------------------------------------------------------
# record_run
# ---------------------------------------------------------------------------


class TestRecordRun:
    async def test_records_success(self, catalog_service: CatalogService) -> None:
        created = await catalog_service.create(
            _derived("a", batch_enabled=True, batch_history_depth=30),
        )
        ran_at = datetime.datetime(2026, 4, 19, 6, 0, tzinfo=datetime.timezone.utc)
        await catalog_service.record_run(created.id, status="success", ran_at=ran_at)
        fetched = await catalog_service.get(created.id)
        assert fetched.last_batch_run_status == "success"
        assert fetched.last_batch_run_at == ran_at
        assert fetched.last_batch_run_error is None

    async def test_records_error(self, catalog_service: CatalogService) -> None:
        created = await catalog_service.create(
            _derived("a", batch_enabled=True, batch_history_depth=30),
        )
        await catalog_service.record_run(
            created.id, status="error", error="WorkerTimeoutError: slow",
        )
        fetched = await catalog_service.get(created.id)
        assert fetched.last_batch_run_status == "error"
        assert fetched.last_batch_run_error == "WorkerTimeoutError: slow"

    async def test_record_for_deleted_entry_no_op(
        self, catalog_service: CatalogService
    ) -> None:
        import uuid
        # Should not raise, just silently skip.
        await catalog_service.record_run(uuid.uuid4(), status="success")
