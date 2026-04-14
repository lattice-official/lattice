"""Async message framing for engine-to-worker subprocess communication.

Provides async read/write over ``asyncio.StreamReader``/``StreamWriter`` using
the same 4-byte big-endian length-prefix protocol as
:mod:`lattice_sdk.protocol`, but non-blocking.

JSON serialization helpers are re-exported from the SDK since they are pure
byte-transform functions with no I/O.
"""

from __future__ import annotations

import asyncio
import struct

from lattice_sdk.protocol import deserialize_json, serialize_json

__all__ = [
    "async_read_message",
    "async_write_message",
    "deserialize_json",
    "serialize_json",
]


async def async_read_message(reader: asyncio.StreamReader) -> bytes:
    """Read a length-prefixed message from an async stream.

    Raises:
        asyncio.IncompleteReadError: If the stream closes before enough bytes
            are available (e.g. the subprocess crashed).
    """
    header = await reader.readexactly(4)
    (length,) = struct.unpack(">I", header)
    return await reader.readexactly(length)


async def async_write_message(
    writer: asyncio.StreamWriter, payload: bytes
) -> None:
    """Write a length-prefixed message and drain the transport buffer."""
    header = struct.pack(">I", len(payload))
    writer.write(header + payload)
    await writer.drain()
