"""Profit & Loss (Income Statement) schema with accounting invariants."""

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


class ProfitAndLoss(BaseFinancialDocument):
    """Structured representation of a Profit & Loss / Income Statement."""

    entity_name: str | None = Field(default=None, description="Company or business name")
    period_label: str | None = Field(
        default=None, description="Human-readable period label (e.g. 'FY 2025' or 'Q4 2025')"
    )
    period_start: date | None = Field(default=None, description="Reporting period start date")
    period_end: date | None = Field(default=None, description="Reporting period end date")
    unit_scale: UnitScale = Field(
        default=UnitScale.ONES,
        description="Unit scale of reported numbers (ones, thousands, millions, billions)",
    )

    revenue_items: list[LineItem] = Field(
        default_factory=list, description="Individual revenue line items"
    )
    total_revenue: OptionalMoney = Field(default=None, description="Total revenue / sales")

    cogs_items: list[LineItem] = Field(
        default_factory=list, description="Cost of goods sold / cost of revenue line items"
    )
    total_cogs: OptionalMoney = Field(
        default=None, description="Total COGS (reported as positive cost magnitude or negative)"
    )

    gross_profit: OptionalMoney = Field(default=None, description="Gross profit")

    opex_items: list[LineItem] = Field(
        default_factory=list, description="Operating expense line items"
    )
    total_opex: OptionalMoney = Field(
        default=None, description="Total operating expenses"
    )

    operating_income: OptionalMoney = Field(
        default=None, description="Operating income / EBIT"
    )

    other_items: list[LineItem] = Field(
        default_factory=list,
        description="Non-operating income/expense and tax items (signed: positive income, negative expense)",
    )
    net_income: OptionalMoney = Field(default=None, description="Bottom-line net income / profit")

    def check_invariants(self, tolerance: Decimal = Decimal("0.01")) -> list[InvariantCheck]:
        checks: list[InvariantCheck] = []

        if self.revenue_items and self.total_revenue is not None:
            rev_sum = sum((i.amount for i in self.revenue_items), Decimal("0"))
            chk = check_sum_invariant("sum_revenue_eq_total_revenue", rev_sum, self.total_revenue, tolerance)
            if chk:
                checks.append(chk)

        if self.cogs_items and self.total_cogs is not None:
            cogs_sum = sum((abs(i.amount) for i in self.cogs_items), Decimal("0"))
            chk = check_sum_invariant("sum_cogs_eq_total_cogs", cogs_sum, abs(self.total_cogs), tolerance)
            if chk:
                checks.append(chk)

        if self.total_revenue is not None and self.total_cogs is not None and self.gross_profit is not None:
            computed_gp = self.total_revenue - abs(self.total_cogs)
            chk = check_sum_invariant("revenue_minus_cogs_eq_gross_profit", computed_gp, self.gross_profit, tolerance)
            if chk:
                checks.append(chk)

        if self.opex_items and self.total_opex is not None:
            opex_sum = sum((abs(i.amount) for i in self.opex_items), Decimal("0"))
            chk = check_sum_invariant("sum_opex_eq_total_opex", opex_sum, abs(self.total_opex), tolerance)
            if chk:
                checks.append(chk)

        if self.gross_profit is not None and self.total_opex is not None and self.operating_income is not None:
            computed_oi = self.gross_profit - abs(self.total_opex)
            chk = check_sum_invariant("gross_profit_minus_opex_eq_operating_income", computed_oi, self.operating_income, tolerance)
            if chk:
                checks.append(chk)

        if self.operating_income is not None and self.net_income is not None and self.other_items:
            other_sum = sum((i.amount for i in self.other_items), Decimal("0"))
            computed_ni = self.operating_income + other_sum
            chk = check_sum_invariant("operating_income_plus_other_eq_net_income", computed_ni, self.net_income, tolerance)
            if chk:
                checks.append(chk)

        return checks
