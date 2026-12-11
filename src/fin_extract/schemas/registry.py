"""Schema registry for resolving financial document types by name."""

from __future__ import annotations

from typing import Type

from fin_extract.schemas.balance_sheet import BalanceSheet
from fin_extract.schemas.bank_statement import BankStatement
from fin_extract.schemas.base import BaseFinancialDocument
from fin_extract.schemas.pnl import ProfitAndLoss

SCHEMA_REGISTRY: dict[str, Type[BaseFinancialDocument]] = {
    "bank_statement": BankStatement,
    "pnl": ProfitAndLoss,
    "balance_sheet": BalanceSheet,
}


def get_schema(name: str) -> Type[BaseFinancialDocument]:
    """Return the Pydantic schema class for the given schema name."""
    key = name.strip().lower()
    if key not in SCHEMA_REGISTRY:
        valid = ", ".join(sorted(SCHEMA_REGISTRY.keys()))
        raise ValueError(f"Unknown schema {name!r}. Valid schemas: {valid}")
    return SCHEMA_REGISTRY[key]


def list_schemas() -> list[str]:
    return sorted(SCHEMA_REGISTRY.keys())
