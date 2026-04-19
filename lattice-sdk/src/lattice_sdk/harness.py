"""Worker harness — stdin/stdout message loop for calc pack subprocesses.

The harness is the entry point for a calc pack worker process.  It discovers
``@calculation``-decorated functions in the specified package, sends a ready
signal to the engine, and enters a length-prefixed message loop that handles
compute requests, heartbeats, and shutdown.

Protocol summary (Option A — separate binary frames)::

    Ready:      Worker → Engine  JSON {type: "ready", calculations: [...]}
    Compute:    Engine → Worker  JSON control + N Arrow IPC frames (one per input)
                Worker → Engine  JSON result  + 1 Arrow IPC frame (output)
    Error:      Worker → Engine  JSON error   (no binary frame)
    Heartbeat:  Engine → Worker  JSON {type: "heartbeat"}
                Worker → Engine  JSON {type: "heartbeat_ack"}
    Shutdown:   Engine → Worker  JSON {type: "shutdown"}  → exit 0
    EOF:        stdin closed                               → exit 0
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import sys
import traceback
from collections.abc import Callable
from typing import Any, BinaryIO

from lattice_sdk.descriptors import Param
from lattice_sdk.metadata import extract_metadata
from lattice_sdk.protocol import (
    deserialize_json,
    deserialize_series,
    read_message,
    serialize_json,
    serialize_series,
    write_message,
)

# ---------------------------------------------------------------------------
# Module discovery
# ---------------------------------------------------------------------------


def discover_calculations(package_name: str) -> dict[str, Callable[..., Any]]:
    """Import *package_name* and find all ``@calculation``-decorated functions.

    Returns a ``{calc_name: fn}`` registry.  Raises :class:`ValueError` if two
    distinct function objects register the same calculation name.
    """
    pkg = importlib.import_module(package_name)
    if not hasattr(pkg, "__path__"):
        raise ValueError(f"'{package_name}' is not a package (no __path__)")

    # Walk all submodules (including nested sub-packages).
    for _importer, modname, _ispkg in pkgutil.walk_packages(
        pkg.__path__, prefix=pkg.__name__ + "."
    ):
        try:
            importlib.import_module(modname)
        except Exception:  # noqa: BLE001 — don't let one bad module kill discovery
            print(f"Warning: failed to import {modname}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

    # Collect decorated functions from the top-level package and all submodules.
    registry: dict[str, Callable[..., Any]] = {}
    seen_ids: dict[str, int] = {}  # calc_name -> id(fn)

    for module in _iter_package_modules(package_name):
        for obj in vars(module).values():
            if not callable(obj) or not hasattr(obj, "__lattice__"):
                continue
            meta = extract_metadata(obj)
            name = meta.name
            obj_id = id(obj)

            if name in registry:
                if seen_ids[name] != obj_id:
                    raise ValueError(
                        f"Duplicate calculation name '{name}' registered by "
                        f"different functions"
                    )
                # Same function object seen via re-export — skip.
                continue

            registry[name] = obj
            seen_ids[name] = obj_id

    return registry


def _iter_package_modules(package_name: str) -> list[Any]:
    """Return all imported modules belonging to *package_name*."""
    prefix = package_name + "."
    return [
        mod
        for mod_name, mod in sys.modules.items()
        if (mod_name == package_name or mod_name.startswith(prefix)) and mod is not None
    ]


# ---------------------------------------------------------------------------
# Argument resolution
# ---------------------------------------------------------------------------


def _resolve_call_args(
    fn: Callable[..., Any],
    series_inputs: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    """Build the ``**kwargs`` for calling *fn*.

    *series_inputs* maps argument names to deserialized pandas Series (from
    ``Dep`` arguments).  *params* is the request-level parameter dict used to
    resolve ``Param`` argument defaults.
    """
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}

    for arg_name, p in sig.parameters.items():
        if arg_name in series_inputs:
            kwargs[arg_name] = series_inputs[arg_name]
        elif isinstance(p.default, Param):
            param_name = p.default.name
            if param_name not in params:
                raise ValueError(
                    f"Missing required parameter '{param_name}' "
                    f"for argument '{arg_name}'"
                )
            kwargs[arg_name] = params[param_name]

    return kwargs


# ---------------------------------------------------------------------------
# Compute handler
# ---------------------------------------------------------------------------


def _handle_compute(
    msg: dict[str, Any],
    registry: dict[str, Callable[..., Any]],
    stdin: BinaryIO,
    protocol_out: BinaryIO,
) -> None:
    """Process a single ``compute`` request.

    **Critical:** all expected binary input frames are read from *stdin* before
    any validation occurs.  This prevents protocol desynchronization when an
    error is detected (e.g. unknown calc name).
    """
    calc_name: str = msg["calc"]
    request_id: str | None = msg.get("request_id")
    input_names: list[str] = msg.get("inputs", [])
    input_frequencies: dict[str, str] = msg.get("input_frequencies", {})

    # Always drain the expected binary frames first.
    raw_frames: list[bytes] = [read_message(stdin) for _ in input_names]

    try:
        if calc_name not in registry:
            raise KeyError(f"Unknown calculation: '{calc_name}'")  # noqa: TRY301

        fn = registry[calc_name]

        # Deserialize Arrow IPC frames and attach frequency metadata.
        # ``series.attrs['frequency']`` lets calcs read the producer's declared
        # frequency (e.g. YoY picks shift=12 for 'M', 4 for 'Q') without adding
        # a runtime param every caller must pass.
        series_inputs: dict[str, Any] = {}
        for name, frame in zip(input_names, raw_frames, strict=True):
            series = deserialize_series(frame)
            freq = input_frequencies.get(name)
            if freq is not None:
                series.attrs["frequency"] = freq
            series_inputs[name] = series

        # Resolve scalar Param arguments.
        params: dict[str, Any] = msg.get("params", {})
        kwargs = _resolve_call_args(fn, series_inputs, params)

        # Invoke.
        result = fn(**kwargs)

        # Send result header + output frame.
        result_header: dict[str, Any] = {"type": "result", "calc": calc_name}
        if request_id is not None:
            result_header["request_id"] = request_id

        write_message(protocol_out, serialize_json(result_header))
        write_message(protocol_out, serialize_series(result))
        protocol_out.flush()

    except Exception as exc:
        error_response: dict[str, Any] = {
            "type": "error",
            "calc": calc_name,
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        if request_id is not None:
            error_response["request_id"] = request_id

        write_message(protocol_out, serialize_json(error_response))
        protocol_out.flush()


# ---------------------------------------------------------------------------
# Message loop
# ---------------------------------------------------------------------------


def _message_loop(
    registry: dict[str, Callable[..., Any]],
    stdin: BinaryIO,
    protocol_out: BinaryIO,
) -> None:
    """Read messages from *stdin* and dispatch until shutdown or EOF."""
    while True:
        try:
            raw = read_message(stdin)
        except EOFError:
            return  # Engine closed the pipe — exit cleanly.

        msg = deserialize_json(raw)
        msg_type = msg.get("type")

        if msg_type == "shutdown":
            return

        if msg_type == "heartbeat":
            write_message(protocol_out, serialize_json({"type": "heartbeat_ack"}))
            protocol_out.flush()

        elif msg_type == "compute":
            _handle_compute(msg, registry, stdin, protocol_out)

        else:
            error: dict[str, Any] = {
                "type": "error",
                "error_type": "UnknownMessageType",
                "message": f"Unknown message type: '{msg_type}'",
            }
            write_message(protocol_out, serialize_json(error))
            protocol_out.flush()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_harness(package_name: str) -> None:
    """Start the worker harness for *package_name*.

    1. Redirects ``sys.stdout`` to ``sys.stderr`` so that ``print()`` in calc
       code does not corrupt the binary protocol stream.
    2. Discovers all ``@calculation``-decorated functions in the package.
    3. Sends a ``ready`` message listing the discovered calculation names.
    4. Enters the message loop.
    """
    # Stdout isolation — must happen BEFORE importing calc code.
    protocol_out = sys.stdout.buffer
    sys.stdout = sys.stderr

    registry = discover_calculations(package_name)

    ready_msg: dict[str, Any] = {
        "type": "ready",
        "calculations": sorted(registry.keys()),
    }
    write_message(protocol_out, serialize_json(ready_msg))
    protocol_out.flush()

    _message_loop(registry, sys.stdin.buffer, protocol_out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point: ``python -m lattice_sdk.harness <package_name>``."""
    if len(sys.argv) != 2:
        print(
            "Usage: python -m lattice_sdk.harness <package_name>",
            file=sys.stderr,
        )
        sys.exit(1)

    run_harness(sys.argv[1])


if __name__ == "__main__":
    main()
