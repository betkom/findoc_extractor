"""Base financial types, Decimal coercion, and accounting invariant results."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _parse_decimal(value: Any) -> Decimal | None:
    """Coerce formatted financial numbers into Decimal.

    Handles currency symbols ($, €, £), commas, whitespace, and accounting
    parentheses like "(1,250.50)" -> Decimal("-1250.50").
    """
    if value is None or value == "":
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid monetary amount")
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in {"null", "none", "n/a", "-", "—"}:
            return None
        negative = False
        if cleaned.startswith("(") and cleaned.endswith(")"):
            negative = True
            cleaned = cleaned[1:-1].strip()
        # Strip common currency symbols and thousand separators
        cleaned = re.sub(r"[$€£¥,\s]", "", cleaned)
        if cleaned.startswith("-"):
            negative = not negative
            cleaned = cleaned[1:]
        elif cleaned.startswith("+"):
            cleaned = cleaned[1:]
        try:
            result = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid decimal value: {value!r}") from exc
        return -result if negative else result
    raise ValueError(f"Unsupported decimal type: {type(value).__name__}")


Money = Annotated[Decimal, BeforeValidator(_parse_decimal)]
OptionalMoney = Annotated[Decimal | None, BeforeValidator(_parse_decimal)]


class UnitScale(str, Enum):
    ONES = "ones"
    THOUSANDS = "thousands"
    MILLIONS = "millions"
    BILLIONS = "billions"


class LineItem(BaseModel):
    """A labeled financial line item (used in P&L and Balance Sheet)."""

    model_config = ConfigDict(extra="ignore")

    label: str = Field(..., description="Line item name as shown in the statement")
    amount: Money = Field(..., description="Numeric value in the statement's unit scale")
    category: str | None = Field(
        default=None, description="Optional normalized or sub-section category"
    )


class InvariantCheck(BaseModel):
    """Result of a single accounting consistency check."""

    name: str
    passed: bool
    expected: str | None = None
    actual: str | None = None
    delta: str | None = None
    message: str


class BaseFinancialDocument(BaseModel):
    """Common interface for all extractable financial schemas."""

    model_config = ConfigDict(extra="ignore")

    currency: str = Field(default="USD", description="3-letter ISO currency code")

    def check_invariants(self, tolerance: Decimal = Decimal("0.01")) -> list[InvariantCheck]:
        """Run accounting consistency invariants. Subclasses override this."""
        return []


def check_sum_invariant(
    name: str,
    computed: Decimal,
    reported: Decimal | None,
    tolerance: Decimal = Decimal("0.01"),
) -> InvariantCheck | None:
    """Compare a computed Decimal sum against a reported total."""
    if reported is None:
        return None
    delta = computed - reported
    passed = abs(delta) <= tolerance
    return InvariantCheck(
        name=name,
        passed=passed,
        expected=str(reported),
        actual=str(computed),
        delta=str(delta),
        message=(
            f"{name} matches ({computed} == {reported})"
            if passed
            else f"{name} mismatch: computed {computed} vs reported {reported} (delta {delta})"
        ),
    )


def format_date_iso(value: date | None) -> str | None:
    return value.isoformat() if value else None
