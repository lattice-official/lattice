"""Arrow IPC serialization and length-prefixed message framing.

Message framing uses a 4-byte big-endian unsigned integer length prefix followed
by the payload bytes.  Payloads are either Arrow IPC streams (for time series
data) or UTF-8 JSON (for metadata / control messages).

Note: ``serialize_series`` and ``deserialize_series`` import *pandas* lazily
at call time because pandas is not a declared dependency of ``lattice-sdk``.
``pyarrow`` is imported at module level (it is a hard dependency).
"""

from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.ipc  # type: ignore[import-untyped]

# ---------------------------------------------------------------------------
# Message framing
# ---------------------------------------------------------------------------


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    """Read exactly *n* bytes from *stream*, raising on premature EOF."""
    data = b""
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            raise EOFError(f"Expected {n} bytes, got {len(data)}")
        data += chunk
    return data


def write_message(stream: BinaryIO, payload: bytes) -> None:
    """Write a length-prefixed message to a binary stream."""
    header = struct.pack(">I", len(payload))
    stream.write(header)
    stream.write(payload)


def read_message(stream: BinaryIO) -> bytes:
    """Read a length-prefixed message from a binary stream.

    Raises:
        EOFError: If the stream ends before a complete message can be read.
    """
    header = _read_exact(stream, 4)
    (length,) = struct.unpack(">I", header)
    return _read_exact(stream, length)


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def serialize_json(obj: dict[str, Any]) -> bytes:
    """Serialize a dict to compact UTF-8 JSON bytes."""
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def deserialize_json(data: bytes) -> dict[str, Any]:
    """Deserialize UTF-8 JSON bytes to a dict."""
    return json.loads(data.decode("utf-8"))  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Arrow IPC serialization (pandas imported lazily)
# ---------------------------------------------------------------------------


def serialize_series(series: Any) -> bytes:
    """Serialize a pandas Series with DatetimeIndex to Arrow IPC bytes.

    The Series is converted to a single-column DataFrame so that both the
    ``Series.name`` and the ``DatetimeIndex`` are preserved in the Arrow
    table's embedded pandas metadata.

    Raises:
        TypeError: If *series* is not a ``pandas.Series``.
    """
    import pandas as pd  # type: ignore[import-untyped]

    if not isinstance(series, pd.Series):
        raise TypeError(f"Expected pandas Series, got {type(series).__name__}")

    table = pa.Table.from_pandas(series.to_frame())
    sink = pa.BufferOutputStream()
    writer = pyarrow.ipc.new_stream(sink, table.schema)
    writer.write_table(table)
    writer.close()
    return bytes(sink.getvalue())


def deserialize_series(data: bytes) -> Any:
    """Deserialize Arrow IPC bytes back to a pandas Series.

    Returns a ``pandas.Series`` with the original ``DatetimeIndex`` and name
    restored from the Arrow table's embedded metadata.
    """
    reader = pyarrow.ipc.open_stream(data)
    table = reader.read_all()
    df = table.to_pandas()
    return df.iloc[:, 0]
