"""Bank and credit card statement schema with reconciliation invariants."""

from __future__ import annotations

from datetime import date as Date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from fin_extract.schemas.base import (
    BaseFinancialDocument,
    InvariantCheck,
    Money,
    OptionalMoney,
    check_sum_invariant,
)


class StatementType(str, Enum):
    BANK = "bank"
    CREDIT_CARD = "credit_card"


class TransactionDirection(str, Enum):
    CREDIT = "credit"
    DEBIT = "debit"


class Transaction(BaseModel):
    """Single bank or credit card transaction."""

    model_config = ConfigDict(extra="ignore")

    date: Date = Field(..., description="Transaction date (YYYY-MM-DD)")
    posted_date: Date | None = Field(default=None, description="Posted date if different")
    description: str = Field(..., description="Merchant or transaction description")
    amount: Money = Field(
        ...,
        description="Signed transaction amount (positive for credits/inflows, negative for debits/outflows)",
    )
    direction: TransactionDirection | None = Field(
        default=None, description="credit or debit"
    )
    category: str | None = Field(default=None, description="Optional category")
    reference: str | None = Field(default=None, description="Check or reference number")
    running_balance: OptionalMoney = Field(
        default=None, description="Account balance after this transaction, if shown"
    )


class BankStatement(BaseFinancialDocument):
    """Structured representation of a bank or credit card statement."""

    institution: str | None = Field(default=None, description="Bank or card issuer name")
    account_name: str | None = Field(default=None, description="Account holder or product name")
    account_number_last4: str | None = Field(
        default=None, description="Last 4 digits of the account or card"
    )
    statement_type: StatementType = Field(
        default=StatementType.BANK, description="bank or credit_card"
    )
    period_start: Date | None = Field(default=None, description="Statement start date")
    period_end: Date | None = Field(default=None, description="Statement end date")
    opening_balance: OptionalMoney = Field(default=None, description="Beginning balance")
    closing_balance: OptionalMoney = Field(default=None, description="Ending balance")
    total_credits: OptionalMoney = Field(default=None, description="Reported total credits/deposits")
    total_debits: OptionalMoney = Field(
        default=None, description="Reported total debits/withdrawals (as positive or negative)"
    )
    transactions: list[Transaction] = Field(
        default_factory=list, description="All transactions listed on the statement"
    )

    def check_invariants(self, tolerance: Decimal = Decimal("0.01")) -> list[InvariantCheck]:
        checks: list[InvariantCheck] = []

        # 1. Opening balance + sum(transactions) == closing balance
        if self.opening_balance is not None and self.closing_balance is not None:
            tx_sum = sum((tx.amount for tx in self.transactions), Decimal("0"))
            expected_closing = self.opening_balance + tx_sum
            chk = check_sum_invariant(
                "opening_plus_transactions_eq_closing",
                expected_closing,
                self.closing_balance,
                tolerance,
            )
            if chk:
                checks.append(chk)

        # 2. Sum of positive transactions == total_credits (if reported)
        if self.total_credits is not None and self.transactions:
            credits_sum = sum(
                (tx.amount for tx in self.transactions if tx.amount > 0), Decimal("0")
            )
            chk = check_sum_invariant(
                "sum_credits_eq_total_credits",
                credits_sum,
                abs(self.total_credits),
                tolerance,
            )
            if chk:
                checks.append(chk)

        # 3. Sum of negative transactions == total_debits (if reported)
        if self.total_debits is not None and self.transactions:
            debits_sum = sum(
                (abs(tx.amount) for tx in self.transactions if tx.amount < 0), Decimal("0")
            )
            chk = check_sum_invariant(
                "sum_debits_eq_total_debits",
                debits_sum,
                abs(self.total_debits),
                tolerance,
            )
            if chk:
                checks.append(chk)

        # 4. Running balance continuity (when running_balance is populated on transactions)
        if self.opening_balance is not None:
            running = self.opening_balance
            mismatches: list[str] = []
            checked_any = False
            for idx, tx in enumerate(self.transactions):
                running += tx.amount
                if tx.running_balance is not None:
                    checked_any = True
                    if abs(running - tx.running_balance) > tolerance:
                        mismatches.append(
                            f"row {idx} ({tx.description}): computed {running} vs {tx.running_balance}"
                        )
            if checked_any:
                checks.append(
                    InvariantCheck(
                        name="running_balance_continuity",
                        passed=len(mismatches) == 0,
                        expected=str(self.closing_balance) if self.closing_balance is not None else None,
                        actual=str(running),
                        delta="0" if not mismatches else f"{len(mismatches)} mismatches",
                        message=(
                            "All transaction running balances are consistent"
                            if not mismatches
                            else "Running balance mismatches: " + "; ".join(mismatches[:3])
                        ),
                    )
                )

        return checks
