"""Tests for the worker harness (message loop, discovery, compute protocol)."""

from __future__ import annotations

import io
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from lattice_sdk.decorators import calculation
from lattice_sdk.descriptors import Dep, Param
from lattice_sdk.harness import (
    _handle_compute,
    _message_loop,
    _resolve_call_args,
    discover_calculations,
)
from lattice_sdk.protocol import (
    deserialize_json,
    deserialize_series,
    read_message,
    serialize_json,
    serialize_series,
    write_message,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_test_series(
    name: str = "test", n: int = 10, start: str = "2024-01-02"
) -> pd.Series:  # type: ignore[type-arg]
    dates = pd.bdate_range(start, periods=n)
    return pd.Series(np.arange(n, dtype="float64"), index=dates, name=name)


def _write_control(buf: io.BytesIO, msg: dict[str, Any]) -> None:
    write_message(buf, serialize_json(msg))


def _write_series_frame(buf: io.BytesIO, series: pd.Series) -> None:  # type: ignore[type-arg]
    write_message(buf, serialize_series(series))


def _read_control(buf: io.BytesIO) -> dict[str, Any]:
    return deserialize_json(read_message(buf))


def _read_series_frame(buf: io.BytesIO) -> pd.Series:  # type: ignore[type-arg]
    return deserialize_series(read_message(buf))


# ---------------------------------------------------------------------------
# Sample calculations (used by multiple test classes)
# ---------------------------------------------------------------------------


@calculation
def _identity(data: object = Dep("market_data:test")) -> object:
    """Pass-through."""
    return data


@calculation(lookback_param="window")
def _rolling_mean(
    data: object = Dep(source=Param("source")),
    window: int = Param("window"),
) -> object:
    return data.rolling(window=window).mean()  # type: ignore[union-attr]


@calculation
def _failing_calc(data: object = Dep("market_data:test")) -> object:
    msg = "something went wrong"
    raise ValueError(msg)


@calculation
def _printing_calc(data: object = Dep("market_data:test")) -> object:
    print("debug noise")  # noqa: T201 — intentional for test
    return data


# ---------------------------------------------------------------------------
# discover_calculations
# ---------------------------------------------------------------------------


def _write_package(
    tmp_path: Path,
    pkg_name: str,
    modules: dict[str, str],
) -> str:
    """Create a temporary Python package and return the parent dir to add to sys.path."""
    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    for mod_name, source in modules.items():
        (pkg_dir / f"{mod_name}.py").write_text(textwrap.dedent(source))
    return str(tmp_path)


@pytest.fixture()
def _cleanup_modules() -> Any:
    """Remove test packages from sys.modules after test."""
    before = set(sys.modules.keys())
    yield
    for key in list(sys.modules.keys()):
        if key not in before:
            del sys.modules[key]


class TestDiscoverCalculations:
    def test_discovers_decorated_functions(
        self, tmp_path: Path, _cleanup_modules: Any
    ) -> None:
        parent = _write_package(
            tmp_path,
            "_test_pack_a",
            {
                "calcs": """\
                    from lattice_sdk.decorators import calculation
                    from lattice_sdk.descriptors import Dep

                    @calculation
                    def calc_one(data=Dep("src")):
                        return data

                    @calculation(name="calc_two")
                    def another(data=Dep("src")):
                        return data

                    def not_a_calc():
                        pass
                """,
            },
        )
        sys.path.insert(0, parent)
        try:
            registry = discover_calculations("_test_pack_a")
            assert set(registry.keys()) == {"calc_one", "calc_two"}
        finally:
            sys.path.remove(parent)

    def test_ignores_non_decorated_functions(
        self, tmp_path: Path, _cleanup_modules: Any
    ) -> None:
        parent = _write_package(
            tmp_path,
            "_test_pack_b",
            {
                "plain": """\
                    def regular_function():
                        pass
                """,
            },
        )
        sys.path.insert(0, parent)
        try:
            registry = discover_calculations("_test_pack_b")
            assert registry == {}
        finally:
            sys.path.remove(parent)

    def test_duplicate_name_raises(
        self, tmp_path: Path, _cleanup_modules: Any
    ) -> None:
        parent = _write_package(
            tmp_path,
            "_test_pack_c",
            {
                "mod_a": """\
                    from lattice_sdk.decorators import calculation
                    from lattice_sdk.descriptors import Dep

                    @calculation(name="dup_name")
                    def first(data=Dep("src")):
                        return data
                """,
                "mod_b": """\
                    from lattice_sdk.decorators import calculation
                    from lattice_sdk.descriptors import Dep

                    @calculation(name="dup_name")
                    def second(data=Dep("src")):
                        return data
                """,
            },
        )
        sys.path.insert(0, parent)
        try:
            with pytest.raises(ValueError, match="Duplicate"):
                discover_calculations("_test_pack_c")
        finally:
            sys.path.remove(parent)

    def test_not_a_package_raises(self) -> None:
        # `json` is a module, not a package with __path__ — but actually json
        # does have __path__.  Use a known plain module: `math`.
        with pytest.raises(ValueError, match="not a package"):
            discover_calculations("math")


# ---------------------------------------------------------------------------
# _resolve_call_args
# ---------------------------------------------------------------------------


class TestResolveCallArgs:
    def test_series_args_resolved(self) -> None:
        series = _make_test_series()
        kwargs = _resolve_call_args(_identity, {"data": series}, {})
        assert kwargs["data"] is series

    def test_param_args_resolved(self) -> None:
        series = _make_test_series()
        kwargs = _resolve_call_args(
            _rolling_mean, {"data": series}, {"source": "x", "window": 20}
        )
        assert kwargs["data"] is series
        assert kwargs["window"] == 20

    def test_missing_param_raises(self) -> None:
        series = _make_test_series()
        with pytest.raises(ValueError, match="Missing required parameter"):
            _resolve_call_args(_rolling_mean, {"data": series}, {"source": "x"})

    def test_mixed_series_and_params(self) -> None:
        series = _make_test_series()
        kwargs = _resolve_call_args(
            _rolling_mean, {"data": series}, {"source": "s", "window": 5}
        )
        assert "data" in kwargs
        assert "window" in kwargs
        assert len(kwargs) == 2


# ---------------------------------------------------------------------------
# _handle_compute
# ---------------------------------------------------------------------------


def _run_compute(
    registry: dict[str, Any],
    calc_name: str,
    input_names: list[str],
    input_series: list[pd.Series],  # type: ignore[type-arg]
    params: dict[str, Any] | None = None,
    request_id: str | None = None,
    input_frequencies: dict[str, str] | None = None,
) -> tuple[io.BytesIO, io.BytesIO]:
    """Helper: build stdin, run _handle_compute, return (stdin, protocol_out)."""
    stdin = io.BytesIO()
    control: dict[str, Any] = {
        "type": "compute",
        "calc": calc_name,
        "params": params or {},
        "inputs": input_names,
    }
    if input_frequencies is not None:
        control["input_frequencies"] = input_frequencies
    if request_id is not None:
        control["request_id"] = request_id

    _write_control(stdin, control)
    for s in input_series:
        _write_series_frame(stdin, s)
    stdin.seek(0)

    # Skip past the control frame — _handle_compute receives the parsed msg.
    msg = deserialize_json(read_message(stdin))

    protocol_out = io.BytesIO()
    _handle_compute(msg, registry, stdin, protocol_out)
    protocol_out.seek(0)
    return stdin, protocol_out


class TestHandleCompute:
    def test_compute_roundtrip(self) -> None:
        series = _make_test_series(name="data")
        registry = {"_identity": _identity}
        _, out = _run_compute(registry, "_identity", ["data"], [series])

        header = _read_control(out)
        assert header["type"] == "result"
        assert header["calc"] == "_identity"

        result = _read_series_frame(out)
        pd.testing.assert_series_equal(result, series, check_freq=False)

    def test_unknown_calc_returns_error_and_drains_frames(self) -> None:
        series = _make_test_series()
        registry: dict[str, Any] = {}
        _, out = _run_compute(registry, "nonexistent", ["data"], [series])

        header = _read_control(out)
        assert header["type"] == "error"
        assert header["error_type"] == "KeyError"
        assert "nonexistent" in header["message"]

        # No binary frame should follow an error.
        assert out.read() == b""

    def test_calc_exception_returns_error(self) -> None:
        series = _make_test_series()
        registry = {"_failing_calc": _failing_calc}
        _, out = _run_compute(registry, "_failing_calc", ["data"], [series])

        header = _read_control(out)
        assert header["type"] == "error"
        assert header["error_type"] == "ValueError"
        assert "something went wrong" in header["message"]
        assert "traceback" in header

    def test_request_id_echoed_in_result(self) -> None:
        series = _make_test_series()
        registry = {"_identity": _identity}
        _, out = _run_compute(
            registry, "_identity", ["data"], [series], request_id="req-42"
        )
        header = _read_control(out)
        assert header["request_id"] == "req-42"

    def test_request_id_echoed_in_error(self) -> None:
        series = _make_test_series()
        registry = {"_failing_calc": _failing_calc}
        _, out = _run_compute(
            registry, "_failing_calc", ["data"], [series], request_id="req-99"
        )
        header = _read_control(out)
        assert header["type"] == "error"
        assert header["request_id"] == "req-99"

    def test_request_id_absent_when_not_sent(self) -> None:
        series = _make_test_series()
        registry = {"_identity": _identity}
        _, out = _run_compute(registry, "_identity", ["data"], [series])
        header = _read_control(out)
        assert "request_id" not in header

    def test_param_resolution_in_compute(self) -> None:
        series = _make_test_series(name="data")
        registry = {"_rolling_mean": _rolling_mean}
        _, out = _run_compute(
            registry,
            "_rolling_mean",
            ["data"],
            [series],
            params={"source": "anything", "window": 3},
        )
        header = _read_control(out)
        assert header["type"] == "result"

        result = _read_series_frame(out)
        expected = series.rolling(window=3).mean()
        pd.testing.assert_series_equal(result, expected, check_freq=False)

    def test_input_frequencies_attach_to_series_attrs(self) -> None:
        """``input_frequencies`` from the control msg land in ``series.attrs``."""
        captured: dict[str, Any] = {}

        @calculation
        def _capture(data: object = Dep("market_data:test")) -> object:
            captured["freq"] = data.attrs.get("frequency")  # type: ignore[union-attr]
            return data

        series = _make_test_series(name="data")
        registry = {"_capture": _capture}
        _run_compute(
            registry,
            "_capture",
            ["data"],
            [series],
            input_frequencies={"data": "M"},
        )
        assert captured["freq"] == "M"

    def test_input_frequencies_optional(self) -> None:
        """Missing ``input_frequencies`` leaves ``attrs['frequency']`` unset."""
        captured: dict[str, Any] = {}

        @calculation
        def _capture2(data: object = Dep("market_data:test")) -> object:
            captured["freq"] = data.attrs.get("frequency")  # type: ignore[union-attr]
            return data

        series = _make_test_series(name="data")
        registry = {"_capture2": _capture2}
        _run_compute(registry, "_capture2", ["data"], [series])
        assert captured["freq"] is None


# ---------------------------------------------------------------------------
# _message_loop
# ---------------------------------------------------------------------------


def _run_loop(
    registry: dict[str, Any],
    messages: list[dict[str, Any] | tuple[dict[str, Any], list[pd.Series]]],  # type: ignore[type-arg]
) -> io.BytesIO:
    """Build a stdin buffer from messages and run the loop, returning protocol_out.

    Each element is either a plain dict (control-only) or a tuple of
    (control_dict, [series, ...]) for compute messages.
    """
    stdin = io.BytesIO()
    for item in messages:
        if isinstance(item, tuple):
            ctrl, series_list = item
            _write_control(stdin, ctrl)
            for s in series_list:
                _write_series_frame(stdin, s)
        else:
            _write_control(stdin, item)
    stdin.seek(0)

    protocol_out = io.BytesIO()
    _message_loop(registry, stdin, protocol_out)
    protocol_out.seek(0)
    return protocol_out


class TestMessageLoop:
    def test_heartbeat_returns_ack(self) -> None:
        out = _run_loop({}, [{"type": "heartbeat"}, {"type": "shutdown"}])
        msg = _read_control(out)
        assert msg == {"type": "heartbeat_ack"}

    def test_shutdown_exits_cleanly(self) -> None:
        out = _run_loop({}, [{"type": "shutdown"}])
        assert out.read() == b""

    def test_eof_exits_cleanly(self) -> None:
        # Empty stdin — immediate EOF.
        stdin = io.BytesIO(b"")
        protocol_out = io.BytesIO()
        _message_loop({}, stdin, protocol_out)
        assert protocol_out.getvalue() == b""

    def test_unknown_message_type_returns_error(self) -> None:
        out = _run_loop({}, [{"type": "foobar"}, {"type": "shutdown"}])
        msg = _read_control(out)
        assert msg["type"] == "error"
        assert msg["error_type"] == "UnknownMessageType"
        assert "foobar" in msg["message"]

    def test_multiple_requests_in_sequence(self) -> None:
        series = _make_test_series()
        compute_msg: dict[str, Any] = {
            "type": "compute",
            "calc": "_identity",
            "params": {},
            "inputs": ["data"],
        }
        out = _run_loop(
            {"_identity": _identity},
            [
                (compute_msg, [series]),
                {"type": "heartbeat"},
                (compute_msg, [series]),
                {"type": "shutdown"},
            ],
        )
        # First compute result.
        r1 = _read_control(out)
        assert r1["type"] == "result"
        _read_series_frame(out)
        # Heartbeat ack.
        r2 = _read_control(out)
        assert r2 == {"type": "heartbeat_ack"}
        # Second compute result.
        r3 = _read_control(out)
        assert r3["type"] == "result"
        _read_series_frame(out)

    def test_compute_error_worker_stays_alive(self) -> None:
        series = _make_test_series()
        fail_msg: dict[str, Any] = {
            "type": "compute",
            "calc": "_failing_calc",
            "params": {},
            "inputs": ["data"],
        }
        out = _run_loop(
            {"_failing_calc": _failing_calc, "_identity": _identity},
            [
                (fail_msg, [series]),
                {"type": "heartbeat"},
                {"type": "shutdown"},
            ],
        )
        # Error response from failing calc.
        r1 = _read_control(out)
        assert r1["type"] == "error"
        # Worker is still alive — heartbeat ack follows.
        r2 = _read_control(out)
        assert r2 == {"type": "heartbeat_ack"}


# ---------------------------------------------------------------------------
# Stdout isolation
# ---------------------------------------------------------------------------


class TestStdoutIsolation:
    def test_print_does_not_corrupt_protocol(self) -> None:
        """Verify that print() inside calc code doesn't leak into protocol_out."""
        series = _make_test_series()
        compute_msg: dict[str, Any] = {
            "type": "compute",
            "calc": "_printing_calc",
            "params": {},
            "inputs": ["data"],
        }

        # Redirect stdout the same way run_harness does.
        original_stdout = sys.stdout
        sys.stdout = sys.stderr  # type: ignore[assignment]
        try:
            out = _run_loop(
                {"_printing_calc": _printing_calc},
                [(compute_msg, [series]), {"type": "shutdown"}],
            )
        finally:
            sys.stdout = original_stdout

        # protocol_out should contain only valid framed messages.
        header = _read_control(out)
        assert header["type"] == "result"
        result = _read_series_frame(out)
        pd.testing.assert_series_equal(result, series, check_freq=False)
        # Nothing extra in the buffer.
        assert out.read() == b""
