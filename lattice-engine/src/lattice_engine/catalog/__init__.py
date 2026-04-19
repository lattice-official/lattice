"""Catalog package — unified registry of derived series and raw sources.

Step 14 ships the table, ORM, CRUD service, and minimal REST surface needed
to drive the batch layer. Step 17 extends with dimensional search, query
resolver, lineage, SDK, and CLI on top of the same package.
"""

from lattice_engine.catalog.errors import (
    CatalogEntryNotFoundError,
    DuplicateSymbolError,
    InvalidCatalogEntryError,
)
from lattice_engine.catalog.service import CatalogService

__all__ = [
    "CatalogEntryNotFoundError",
    "CatalogService",
    "DuplicateSymbolError",
    "InvalidCatalogEntryError",
]
