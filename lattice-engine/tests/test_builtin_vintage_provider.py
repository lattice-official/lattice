"""Tests for :class:`BuiltinVintageProvider`.

Exercise vintage-aware queries against ``core_data_vintage``:
- Latest-view returns the most recent vintage per observation.
- ``as_of`` filters knowledge_date <= T.
- Multiple vintages for the same obs are collapsed correctly.
- Empty range returns empty FetchResult with vintages={}.
"""

from __future__ import annotations

import datetime as dt

import pytest
import pytest_asyncio
from sqlalchemy import text

from lattice_engine.core.builtin_vintage_provider import BuiltinVintageProvider
from lattice_engine.core.errors import DataNotFoundError
from lattice_engine.core.provider import FetchResult


async def _insert(session_factory, source, obs, kd, value):
    async with session_factory() as session:
        async with session.begin():
            await session.execute(text("""
                INSERT INTO core_data_vintage
                    (source, observation_date, knowledge_date, value)
                VALUES (:source, :obs, :kd, :value)
            """), {"source": source, "obs": obs, "kd": kd, "value": value})


@pytest_asyncio.fixture
async def provider(session_factory):
    return BuiltinVintageProvider(prefix="econ", session_factory=session_factory)


@pytest.mark.asyncio
async def test_supports_vintage_is_true(provider):
    assert provider.supports_vintage() is True


@pytest.mark.asyncio
async def test_fetch_empty_range(provider):
    result = await provider.fetch("CPI", dt.date(2026, 1, 1), dt.date(2026, 12, 31))
    assert isinstance(result, FetchResult)
    assert result.data.empty
    assert result.vintages == {}


@pytest.mark.asyncio
async def test_fetch_latest_single_vintage(provider, session_factory):
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15), 309.5)
    await _insert(session_factory, "econ:CPI", dt.date(2026, 2, 28), dt.date(2026, 3, 15), 310.2)

    result = await provider.fetch("CPI", dt.date(2026, 1, 1), dt.date(2026, 3, 31))
    assert len(result.data) == 2
    assert result.data.iloc[0] == 309.5
    assert result.data.iloc[1] == 310.2
    assert result.vintages[dt.date(2026, 1, 31)] == dt.date(2026, 2, 15)
    assert result.vintages[dt.date(2026, 2, 28)] == dt.date(2026, 3, 15)


@pytest.mark.asyncio
async def test_fetch_latest_picks_newest_vintage(provider, session_factory):
    """When multiple vintages exist, latest view picks max knowledge_date."""
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15), 309.5)
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 4, 10), 310.0)
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 3, 5), 309.9)

    result = await provider.fetch("CPI", dt.date(2026, 1, 1), dt.date(2026, 1, 31))
    assert len(result.data) == 1
    assert result.data.iloc[0] == 310.0
    assert result.vintages[dt.date(2026, 1, 31)] == dt.date(2026, 4, 10)


@pytest.mark.asyncio
async def test_fetch_with_as_of_filters(provider, session_factory):
    """``as_of`` must exclude vintages with knowledge_date > as_of."""
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15), 309.5)
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 4, 10), 310.0)
    await _insert(session_factory, "econ:CPI", dt.date(2026, 2, 28), dt.date(2026, 3, 15), 312.0)

    # as_of=2026-03-01: sees only 2026-02-15 vintage for Jan, no Feb yet
    result = await provider.fetch(
        "CPI", dt.date(2026, 1, 1), dt.date(2026, 3, 31),
        as_of=dt.date(2026, 3, 1),
    )
    assert len(result.data) == 1
    assert result.data.iloc[0] == 309.5
    assert result.vintages[dt.date(2026, 1, 31)] == dt.date(2026, 2, 15)


@pytest.mark.asyncio
async def test_fetch_as_of_picks_latest_eligible_vintage(provider, session_factory):
    """``as_of`` picks the newest kd that's still <= as_of."""
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15), 309.5)
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 3, 5), 309.9)
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 4, 10), 310.0)

    # as_of=2026-03-15: should see vintage from 2026-03-05 (not Feb, not April).
    result = await provider.fetch(
        "CPI", dt.date(2026, 1, 1), dt.date(2026, 1, 31),
        as_of=dt.date(2026, 3, 15),
    )
    assert result.data.iloc[0] == 309.9
    assert result.vintages[dt.date(2026, 1, 31)] == dt.date(2026, 3, 5)


@pytest.mark.asyncio
async def test_fetch_respects_date_range(provider, session_factory):
    """Rows outside [start, end] are excluded regardless of vintage."""
    for m in range(1, 13):
        await _insert(
            session_factory, "econ:CPI",
            dt.date(2026, m, 1), dt.date(2026, m, 15), 300.0 + m,
        )

    result = await provider.fetch(
        "CPI", dt.date(2026, 4, 1), dt.date(2026, 6, 30)
    )
    assert len(result.data) == 3
    assert list(result.data.values) == [304.0, 305.0, 306.0]


@pytest.mark.asyncio
async def test_fetch_series_name(provider, session_factory):
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15), 309.5)
    result = await provider.fetch("CPI", dt.date(2026, 1, 1), dt.date(2026, 1, 31))
    assert result.data.name == "econ:CPI"


@pytest.mark.asyncio
async def test_list_identifiers_strips_prefix(provider, session_factory):
    await _insert(session_factory, "econ:CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15), 309.5)
    await _insert(session_factory, "econ:GDP", dt.date(2025, 12, 31), dt.date(2026, 1, 28), 26.5)
    # Other prefix should NOT show up
    await _insert(session_factory, "market:SPX", dt.date(2026, 1, 2), dt.date(2026, 1, 2), 5000.0)

    ids = await provider.list_identifiers()
    assert ids == ["CPI", "GDP"]


@pytest.mark.asyncio
async def test_validate_does_not_raise(provider):
    await provider.validate()  # no data required
