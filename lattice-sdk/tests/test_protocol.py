"""Tests for Arrow IPC serialization and message framing."""

from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
import pytest

from lattice_sdk.protocol import (
    deserialize_json,
    deserialize_series,
    read_message,
    serialize_json,
    serialize_series,
    write_message,
)

# ---------------------------------------------------------------------------
# Message framing
# ---------------------------------------------------------------------------


class TestMessageFraming:
    def test_write_read_roundtrip(self) -> None:
        payload = b"hello world"
        buf = io.BytesIO()
        write_message(buf, payload)
        buf.seek(0)
        assert read_message(buf) == payload

    def test_empty_payload(self) -> None:
        buf = io.BytesIO()
        write_message(buf, b"")
        buf.seek(0)
        assert read_message(buf) == b""

    def test_large_payload(self) -> None:
        payload = b"x" * 100_000
        buf = io.BytesIO()
        write_message(buf, payload)
        buf.seek(0)
        assert read_message(buf) == payload

    def test_read_eof_on_header(self) -> None:
        buf = io.BytesIO(b"")
        with pytest.raises(EOFError):
            read_message(buf)

    def test_read_eof_on_payload(self) -> None:
        # Write a header claiming 100 bytes but only provide 5.
        buf = io.BytesIO(b"\x00\x00\x00\x64" + b"hello")
        with pytest.raises(EOFError):
            read_message(buf)

    def test_multiple_messages(self) -> None:
        payloads = [b"first", b"second", b"third"]
        buf = io.BytesIO()
        for p in payloads:
            write_message(buf, p)
        buf.seek(0)
        for p in payloads:
            assert read_message(buf) == p


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


class TestJson:
    def test_roundtrip(self) -> None:
        obj = {"type": "compute", "calc": "realized_vol", "params": {"window": 20}}
        assert deserialize_json(serialize_json(obj)) == obj

    def test_compact(self) -> None:
        raw = serialize_json({"a": 1, "b": 2})
        text = raw.decode("utf-8")
        assert " " not in text

    def test_nested(self) -> None:
        obj = {"data": [1, 2, 3], "meta": {"key": "value"}}
        assert deserialize_json(serialize_json(obj)) == obj


# ---------------------------------------------------------------------------
# Arrow IPC series serialization
# ---------------------------------------------------------------------------


def _make_daily_series(name: str = "test_series", n: int = 252) -> pd.Series:  # type: ignore[type-arg]
    """Create a sample daily Series for testing."""
    dates = pd.bdate_range("2024-01-02", periods=n)
    rng = np.random.default_rng(42)
    return pd.Series(rng.standard_normal(n), index=dates, name=name)


class TestSeriesSerialization:
    def test_roundtrip_values(self) -> None:
        original = _make_daily_series()
        restored = deserialize_series(serialize_series(original))
        # check_freq=False because Arrow IPC doesn't preserve pandas freq metadata.
        pd.testing.assert_series_equal(restored, original, check_freq=False)

    def test_preserves_name(self) -> None:
        original = _make_daily_series(name="aapl_close")
        restored = deserialize_series(serialize_series(original))
        assert restored.name == "aapl_close"

    def test_preserves_datetime_index(self) -> None:
        original = _make_daily_series()
        restored = deserialize_series(serialize_series(original))
        assert isinstance(restored.index, pd.DatetimeIndex)

    def test_preserves_dtype(self) -> None:
        original = _make_daily_series()
        restored = deserialize_series(serialize_series(original))
        assert restored.dtype == original.dtype

    def test_with_nans(self) -> None:
        s = _make_daily_series(n=10)
        s.iloc[3] = float("nan")
        s.iloc[7] = float("nan")
        restored = deserialize_series(serialize_series(s))
        assert math.isnan(restored.iloc[3])
        assert math.isnan(restored.iloc[7])
        # Non-NaN values match.
        mask = ~s.isna()
        pd.testing.assert_series_equal(restored[mask], s[mask])

    def test_empty_series(self) -> None:
        s = pd.Series([], dtype="float64", name="empty")
        s.index = pd.DatetimeIndex([], name=None)
        restored = deserialize_series(serialize_series(s))
        assert len(restored) == 0
        assert restored.name == "empty"

    def test_non_series_raises(self) -> None:
        with pytest.raises(TypeError, match="pandas Series"):
            serialize_series({"a": 1})


# ---------------------------------------------------------------------------
# Integration: framed series round-trip
# ---------------------------------------------------------------------------


class TestFramedSeriesRoundtrip:
    def test_end_to_end(self) -> None:
        original = _make_daily_series(name="rates")
        data = serialize_series(original)

        buf = io.BytesIO()
        write_message(buf, data)
        buf.seek(0)

        raw = read_message(buf)
        restored = deserialize_series(raw)
        pd.testing.assert_series_equal(restored, original, check_freq=False)
