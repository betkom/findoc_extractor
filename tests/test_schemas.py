"""Unit tests for financial schemas, Decimal parsing, and accounting invariants."""

from datetime import date
from decimal import Decimal

import pytest

from fin_extract.schemas import (
    BalanceSheet,
    BankStatement,
    LineItem,
    ProfitAndLoss,
    Transaction,
    UnitScale,
    get_schema,
    list_schemas,
)


def test_registry():
    assert set(list_schemas()) == {"balance_sheet", "bank_statement", "pnl"}
    assert get_schema("pnl") is ProfitAndLoss
    with pytest.raises(ValueError, match="Unknown schema"):
        get_schema("invoice")


def test_decimal_coercion():
    item = LineItem(label="Loss", amount="($1,250.50)")
    assert item.amount == Decimal("-1250.50")

    item2 = LineItem(label="Revenue", amount="$45,000.00")
    assert item2.amount == Decimal("45000.00")


def test_bank_statement_invariants_pass_and_fail():
    stmt = BankStatement(
        institution="First Demo Bank",
        account_number_last4="4321",
        period_start=date(2025, 1, 1),
        period_end=date(2025, 1, 31),
        opening_balance=Decimal("1000.00"),
        closing_balance=Decimal("1350.00"),
        total_credits=Decimal("500.00"),
        total_debits=Decimal("150.00"),
        transactions=[
            Transaction(
                date=date(2025, 1, 5),
                description="Payroll",
                amount=Decimal("500.00"),
                running_balance=Decimal("1500.00"),
            ),
            Transaction(
                date=date(2025, 1, 12),
                description="Cloud Hosting",
                amount=Decimal("-150.00"),
                running_balance=Decimal("1350.00"),
            ),
        ],
    )
    checks = stmt.check_invariants()
    assert len(checks) == 4
    assert all(c.passed for c in checks)

    # Corrupt closing balance and verify failure is caught
    broken = stmt.model_copy(update={"closing_balance": Decimal("1400.00")})
    broken_checks = {c.name: c for c in broken.check_invariants()}
    assert broken_checks["opening_plus_transactions_eq_closing"].passed is False
    assert broken_checks["opening_plus_transactions_eq_closing"].delta == "-50.00"


def test_pnl_invariants():
    pnl = ProfitAndLoss(
        entity_name="Acme Corp",
        period_label="Q4 2025",
        unit_scale=UnitScale.THOUSANDS,
        revenue_items=[
            LineItem(label="Subscriptions", amount="800"),
            LineItem(label="Services", amount="200"),
        ],
        total_revenue="1000",
        cogs_items=[LineItem(label="Hosting", amount="250")],
        total_cogs="250",
        gross_profit="750",
        opex_items=[
            LineItem(label="R&D", amount="300"),
            LineItem(label="G&A", amount="150"),
        ],
        total_opex="450",
        operating_income="300",
        other_items=[LineItem(label="Taxes", amount="(60)")],
        net_income="240",
    )
    checks = pnl.check_invariants()
    assert len(checks) == 6
    assert all(c.passed for c in checks)


def test_balance_sheet_invariants():
    bs = BalanceSheet(
        entity_name="Acme Corp",
        as_of_date=date(2025, 12, 31),
        current_assets=[LineItem(label="Cash", amount="500"), LineItem(label="AR", amount="200")],
        total_current_assets="700",
        non_current_assets=[LineItem(label="Equipment", amount="300")],
        total_non_current_assets="300",
        total_assets="1000",
        current_liabilities=[LineItem(label="AP", amount="150")],
        total_current_liabilities="150",
        non_current_liabilities=[LineItem(label="Debt", amount="250")],
        total_non_current_liabilities="250",
        total_liabilities="400",
        equity_items=[LineItem(label="Common Stock", amount="100"), LineItem(label="Retained Earnings", amount="500")],
        total_equity="600",
    )
    checks = bs.check_invariants()
    assert len(checks) == 8
    assert all(c.passed for c in checks)

    # Break Assets = Liabilities + Equity
    broken = bs.model_copy(update={"total_equity": Decimal("550")})
    broken_checks = {c.name: c for c in broken.check_invariants()}
    assert broken_checks["assets_eq_liabilities_plus_equity"].passed is False
