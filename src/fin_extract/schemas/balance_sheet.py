"""Balance Sheet schema with accounting equation invariants."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import Field

from fin_extract.schemas.base import (
    BaseFinancialDocument,
    InvariantCheck,
    LineItem,
    OptionalMoney,
    UnitScale,
    check_sum_invariant,
)


class BalanceSheet(BaseFinancialDocument):
    """Structured representation of a Balance Sheet."""

    entity_name: str | None = Field(default=None, description="Company or business name")
    as_of_date: date | None = Field(default=None, description="Balance sheet snapshot date")
    unit_scale: UnitScale = Field(
        default=UnitScale.ONES,
        description="Unit scale of reported numbers (ones, thousands, millions, billions)",
    )

    current_assets: list[LineItem] = Field(
        default_factory=list, description="Current asset line items"
    )
    total_current_assets: OptionalMoney = Field(default=None, description="Total current assets")

    non_current_assets: list[LineItem] = Field(
        default_factory=list, description="Non-current / long-term asset line items"
    )
    total_non_current_assets: OptionalMoney = Field(
        default=None, description="Total non-current assets"
    )
    total_assets: OptionalMoney = Field(default=None, description="Total assets")

    current_liabilities: list[LineItem] = Field(
        default_factory=list, description="Current liability line items"
    )
    total_current_liabilities: OptionalMoney = Field(
        default=None, description="Total current liabilities"
    )

    non_current_liabilities: list[LineItem] = Field(
        default_factory=list, description="Non-current / long-term liability line items"
    )
    total_non_current_liabilities: OptionalMoney = Field(
        default=None, description="Total non-current liabilities"
    )
    total_liabilities: OptionalMoney = Field(default=None, description="Total liabilities")

    equity_items: list[LineItem] = Field(
        default_factory=list, description="Shareholders' / owners' equity line items"
    )
    total_equity: OptionalMoney = Field(default=None, description="Total equity")

    def check_invariants(self, tolerance: Decimal = Decimal("0.01")) -> list[InvariantCheck]:
        checks: list[InvariantCheck] = []

        if self.current_assets and self.total_current_assets is not None:
            chk = check_sum_invariant(
                "sum_current_assets",
                sum((i.amount for i in self.current_assets), Decimal("0")),
                self.total_current_assets,
                tolerance,
            )
            if chk:
                checks.append(chk)

        if self.non_current_assets and self.total_non_current_assets is not None:
            chk = check_sum_invariant(
                "sum_non_current_assets",
                sum((i.amount for i in self.non_current_assets), Decimal("0")),
                self.total_non_current_assets,
                tolerance,
            )
            if chk:
                checks.append(chk)

        if (
            self.total_current_assets is not None
            and self.total_non_current_assets is not None
            and self.total_assets is not None
        ):
            chk = check_sum_invariant(
                "current_plus_non_current_assets_eq_total_assets",
                self.total_current_assets + self.total_non_current_assets,
                self.total_assets,
                tolerance,
            )
            if chk:
                checks.append(chk)

        if self.current_liabilities and self.total_current_liabilities is not None:
            chk = check_sum_invariant(
                "sum_current_liabilities",
                sum((i.amount for i in self.current_liabilities), Decimal("0")),
                self.total_current_liabilities,
                tolerance,
            )
            if chk:
                checks.append(chk)

        if self.non_current_liabilities and self.total_non_current_liabilities is not None:
            chk = check_sum_invariant(
                "sum_non_current_liabilities",
                sum((i.amount for i in self.non_current_liabilities), Decimal("0")),
                self.total_non_current_liabilities,
                tolerance,
            )
            if chk:
                checks.append(chk)

        if (
            self.total_current_liabilities is not None
            and self.total_non_current_liabilities is not None
            and self.total_liabilities is not None
        ):
            chk = check_sum_invariant(
                "current_plus_non_current_liabilities_eq_total_liabilities",
                self.total_current_liabilities + self.total_non_current_liabilities,
                self.total_liabilities,
                tolerance,
            )
            if chk:
                checks.append(chk)

        if self.equity_items and self.total_equity is not None:
            chk = check_sum_invariant(
                "sum_equity_items",
                sum((i.amount for i in self.equity_items), Decimal("0")),
                self.total_equity,
                tolerance,
            )
            if chk:
                checks.append(chk)

        # Fundamental accounting equation: Assets = Liabilities + Equity
        if (
            self.total_assets is not None
            and self.total_liabilities is not None
            and self.total_equity is not None
        ):
            chk = check_sum_invariant(
                "assets_eq_liabilities_plus_equity",
                self.total_liabilities + self.total_equity,
                self.total_assets,
                tolerance,
            )
            if chk:
                checks.append(chk)

        return checks
