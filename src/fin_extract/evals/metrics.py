"""Financial-grade evaluation metrics: scalar accuracy, numeric tolerance, list F1, invariants."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from fin_extract.schemas.base import InvariantCheck, _parse_decimal


class FieldDiff(BaseModel):
    """Comparison result for a single scalar field."""

    field: str
    expected: Any
    actual: Any
    matched: bool
    reason: str = ""


class ListMetric(BaseModel):
    """Precision, recall, and F1 for an unordered list of financial items."""

    field: str
    precision: float
    recall: float
    f1: float
    matched_count: int
    expected_count: int
    predicted_count: int


class CaseScore(BaseModel):
    """Comprehensive score for one document extraction vs ground truth."""

    case_id: str
    schema_name: str
    schema_valid: bool
    scalar_accuracy: float
    list_f1: float
    invariant_pass_rate: float
    overall_score: float
    field_diffs: list[FieldDiff] = Field(default_factory=list)
    list_metrics: list[ListMetric] = Field(default_factory=list)
    invariants: list[InvariantCheck] = Field(default_factory=list)


def _norm_text(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _text_similar(a: Any, b: Any, threshold: float = 0.6) -> bool:
    na, nb = _norm_text(a), _norm_text(b)
    if na == nb:
        return True
    if not na or not nb:
        return False
    if na in nb or nb in na:
        return True
    ta, tb = set(na.split()), set(nb.split())
    if not ta or not tb:
        return False
    overlap = len(ta & tb) / max(len(ta), len(tb))
    return overlap >= threshold


def _try_decimal(val: Any) -> Decimal | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float, Decimal)):
        return Decimal(str(val))
    if isinstance(val, str):
        # Only treat as numeric if it looks like a number (not a date like 2025-01-01)
        if re.fullmatch(r"\s*\(?[+\-$€£¥]?\s*\d[\d,]*(?:\.\d+)?\)?\s*", val):
            try:
                return _parse_decimal(val)
            except ValueError:
                return None
    return None


def _compare_scalar(expected: Any, actual: Any, tolerance: Decimal = Decimal("0.01")) -> tuple[bool, str]:
    if expected is None and actual is None:
        return True, "both null"
    if expected is None or actual is None:
        return False, "missing value"

    exp_dec = _try_decimal(expected)
    act_dec = _try_decimal(actual)
    if exp_dec is not None and act_dec is not None:
        delta = abs(exp_dec - act_dec)
        if delta <= tolerance:
            return True, "exact numeric match" if delta == 0 else f"within tolerance (delta={delta})"
        return False, f"numeric mismatch (delta={act_dec - exp_dec})"

    if _norm_text(expected) == _norm_text(actual):
        return True, "exact text match"
    return False, "text mismatch"


def _item_matches(exp: dict[str, Any], pred: dict[str, Any], tolerance: Decimal = Decimal("0.01")) -> bool:
    """Order-independent match for either a Transaction or a LineItem dict."""
    # Amount must match within tolerance
    exp_amt = _try_decimal(exp.get("amount"))
    pred_amt = _try_decimal(pred.get("amount"))
    if exp_amt is None or pred_amt is None or abs(exp_amt - pred_amt) > tolerance:
        return False

    # Transaction: match date + description
    if "date" in exp or "description" in exp:
        if exp.get("date") and pred.get("date"):
            if str(exp["date"]).strip() != str(pred["date"]).strip():
                return False
        return _text_similar(exp.get("description"), pred.get("description"), threshold=0.5)

    # LineItem: match label
    if "label" in exp:
        return _text_similar(exp.get("label"), pred.get("label"), threshold=0.5)

    return True


def _score_list_field(
    field: str,
    expected_items: list[dict[str, Any]],
    predicted_items: list[dict[str, Any]],
    tolerance: Decimal = Decimal("0.01"),
) -> ListMetric:
    exp_count = len(expected_items)
    pred_count = len(predicted_items)
    if exp_count == 0 and pred_count == 0:
        return ListMetric(
            field=field,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            matched_count=0,
            expected_count=0,
            predicted_count=0,
        )
    if exp_count == 0 or pred_count == 0:
        return ListMetric(
            field=field,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            matched_count=0,
            expected_count=exp_count,
            predicted_count=pred_count,
        )

    used_pred: set[int] = set()
    matched = 0
    for exp_item in expected_items:
        for p_idx, pred_item in enumerate(predicted_items):
            if p_idx in used_pred:
                continue
            if isinstance(exp_item, dict) and isinstance(pred_item, dict) and _item_matches(exp_item, pred_item, tolerance):
                used_pred.add(p_idx)
                matched += 1
                break

    precision = matched / pred_count
    recall = matched / exp_count
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return ListMetric(
        field=field,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        matched_count=matched,
        expected_count=exp_count,
        predicted_count=pred_count,
    )


def score_extraction(
    case_id: str,
    schema_name: str,
    expected: dict[str, Any],
    predicted: dict[str, Any] | None,
    schema_valid: bool,
    invariants: list[InvariantCheck],
    tolerance: Decimal = Decimal("0.01"),
) -> CaseScore:
    """Compute scalar accuracy, list F1, invariant pass rate, and overall composite score."""
    pred = predicted or {}
    field_diffs: list[FieldDiff] = []
    list_metrics: list[ListMetric] = []

    if expected:
        for key, exp_val in expected.items():
            act_val = pred.get(key)
            if isinstance(exp_val, list):
                pred_list = act_val if isinstance(act_val, list) else []
                list_metrics.append(_score_list_field(key, exp_val, pred_list, tolerance))
            else:
                matched, reason = _compare_scalar(exp_val, act_val, tolerance)
                field_diffs.append(
                    FieldDiff(
                        field=key,
                        expected=exp_val,
                        actual=act_val,
                        matched=matched,
                        reason=reason,
                    )
                )
    else:
        # Unlabeled mode: populate Field / Expected / Predicted / Reason from predicted output
        for key, act_val in pred.items():
            if isinstance(act_val, list):
                list_metrics.append(
                    ListMetric(
                        field=key,
                        precision=1.0,
                        recall=1.0,
                        f1=1.0,
                        matched_count=len(act_val),
                        expected_count=0,
                        predicted_count=len(act_val),
                    )
                )
            else:
                field_diffs.append(
                    FieldDiff(
                        field=key,
                        expected="—",
                        actual=act_val,
                        matched=True,
                        reason="extracted (no expected JSON)" if act_val is not None else "null (no expected JSON)",
                    )
                )

    scalar_accuracy = (
        sum(1 for d in field_diffs if d.matched) / len(field_diffs) if field_diffs else 1.0
    )
    non_empty_lists = [m for m in list_metrics if m.expected_count > 0 or m.predicted_count > 0]
    list_f1 = (
        sum(m.f1 for m in non_empty_lists) / len(non_empty_lists) if non_empty_lists else 1.0
    )
    invariant_pass_rate = (
        sum(1 for c in invariants if c.passed) / len(invariants) if invariants else 1.0
    )

    if not schema_valid:
        overall = 0.0
    elif not expected:
        # Reference-free (unlabeled) scoring: rely on schema validity + accounting invariants
        overall = invariant_pass_rate
    else:
        overall = 0.40 * scalar_accuracy + 0.40 * list_f1 + 0.20 * invariant_pass_rate

    return CaseScore(
        case_id=case_id,
        schema_name=schema_name,
        schema_valid=schema_valid,
        scalar_accuracy=round(scalar_accuracy, 4),
        list_f1=round(list_f1, 4),
        invariant_pass_rate=round(invariant_pass_rate, 4),
        overall_score=round(overall, 4),
        field_diffs=field_diffs,
        list_metrics=list_metrics,
        invariants=invariants,
    )
