"""Catalog-specific exceptions."""

from __future__ import annotations


class CatalogError(Exception):
    """Base for catalog errors."""


class CatalogEntryNotFoundError(CatalogError):
    """Lookup by id or symbol returned no row."""

    def __init__(self, identifier: str):
        super().__init__(f"Catalog entry not found: {identifier!r}")
        self.identifier = identifier


class DuplicateSymbolError(CatalogError):
    """Insert violates the ``UNIQUE(symbol)`` constraint."""

    def __init__(self, symbol: str):
        super().__init__(f"Catalog symbol already exists: {symbol!r}")
        self.symbol = symbol


class InvalidCatalogEntryError(CatalogError):
    """Entry payload violated a CHECK constraint or business rule."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message
