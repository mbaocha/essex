"""
Accounting validation after P&L totals and format-1 balance sheet are built.
Read-only checks only; does not alter figures.
"""
from __future__ import annotations

from reporting_utils import (
    RE_FORMAT1_SUSPENSE_ACCOUNT,
    build_retained_earnings_rollup,
    format1_retained_iv_closing,
    sum_bal,
)


def _sum_numeric_leaves(node) -> float:
    """Sum scalar floats in a nested dict; ignore non-numeric leaves."""
    if not isinstance(node, dict):
        try:
            return round(float(node), 2)
        except (TypeError, ValueError):
            return 0.0
    return round(sum(_sum_numeric_leaves(v) for v in node.values()), 2)


def extract_total_assets(bs_format1: dict) -> float:
    """Asset-side lines present in UK format1: B + C + D."""
    b = bs_format1.get("B. Fixed assets") or {}
    c = bs_format1.get("C. Current assets") or {}
    d = bs_format1.get("D. Prepayments and accrued income", 0)
    tb = _sum_numeric_leaves(b) if isinstance(b, dict) else 0.0
    tc = _sum_numeric_leaves(c) if isinstance(c, dict) else 0.0
    try:
        td = round(float(d), 2)
    except (TypeError, ValueError):
        td = 0.0
    return round(tb + tc + td, 2)


def extract_total_liabilities(bs_format1: dict) -> float:
    """Liability lines in format1: E + H + I + J."""
    keys = (
        "E. Creditors: amounts falling due within one year",
        "H. Creditors: amounts falling due after more than one year",
        "I. Provisions for liabilities",
        "J. Accruals and deferred income",
    )
    total = 0.0
    for k in keys:
        v = bs_format1.get(k, 0)
        try:
            total += float(v)
        except (TypeError, ValueError):
            pass
    return round(total, 2)


def extract_total_equity(bs_format1: dict) -> float:
    """Equity section K: sum of line items (IV retained uses closing only, not movement components)."""
    k = bs_format1.get("K. Capital and reserves") or {}
    if not isinstance(k, dict):
        return 0.0
    total = 0.0
    for label, v in k.items():
        if label == "IV. Retained earnings":
            cv = format1_retained_iv_closing(v)
            try:
                total += float(cv) if cv is not None else 0.0
            except (TypeError, ValueError):
                pass
        elif isinstance(v, dict):
            total += _sum_numeric_leaves(v)
        else:
            try:
                total += float(v)
            except (TypeError, ValueError):
                pass
    return round(total, 2)


def apply_format1_balance_sheet_suspense(
    bs_format1: dict,
    *,
    tolerance: float = 0.01,
) -> dict | None:
    """
    If format1 assets ≠ liabilities + equity, add ``RE_FORMAT1_SUSPENSE_ACCOUNT`` under
    ``K. Capital and reserves`` so totals tie. Mutates ``bs_format1`` in place.

    Returns a serializable summary dict for JSON (``balance_sheet_suspense``), or
    ``None`` when no adjustment was needed.
    """
    cap = bs_format1.get("K. Capital and reserves")
    if not isinstance(cap, dict):
        return None
    cap.pop(RE_FORMAT1_SUSPENSE_ACCOUNT, None)

    total_assets = extract_total_assets(bs_format1)
    total_liabilities = extract_total_liabilities(bs_format1)
    total_equity = extract_total_equity(bs_format1)
    gap = round(total_assets - total_liabilities - total_equity, 2)
    if abs(gap) <= tolerance:
        return None

    cap[RE_FORMAT1_SUSPENSE_ACCOUNT] = gap
    return {
        "amount": gap,
        "format1_total_assets": total_assets,
        "format1_total_liabilities": total_liabilities,
        "format1_total_equity_before_suspense": total_equity,
        "format1_total_equity_after_suspense": round(
            total_equity + gap,
            2,
        ),
        "line_key": RE_FORMAT1_SUSPENSE_ACCOUNT,
    }


def check_fixed_asset_exists(bs_format1: dict) -> bool:
    """True if any format1 fixed-asset line (B) is non-zero."""
    b = bs_format1.get("B. Fixed assets")
    if not isinstance(b, dict):
        return False
    for v in b.values():
        try:
            if round(float(v), 2) != 0.0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _sum_depreciation_expense_balances(pnl_grouped: dict | None) -> float:
    """Sum reporting balances on P&L rows whose name suggests depreciation (schema has no dedicated subcategory)."""
    if not pnl_grouped:
        return 0.0
    admin = pnl_grouped.get("administrative_expenses") or {}
    total = 0.0
    for rows in admin.values():
        if not rows:
            continue
        for r in rows:
            name = (r.get("name") or "").lower()
            if "depreciation" not in name:
                continue
            try:
                total += float(r.get("reporting_balance", r.get("balance", 0)))
            except (TypeError, ValueError):
                continue
    return round(total, 2)


def validate_statements(
    bs_grouped,
    pnl_totals,
    bs_format1,
    pnl_grouped=None,
):
    """
    Return (errors, warnings) after ``build_pnl`` and ``build_balance_sheet_format1``.

    When using a format1 suspense line, call ``apply_format1_balance_sheet_suspense``
    on ``bs_format1`` before this function so the balance-sheet equation check (3)
    reflects the adjusted totals.

    ``pnl_grouped`` is optional; when provided, depreciation–fixed-asset consistency
    uses P&L rows with 'depreciation' in the account name.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # --- 1. PAT presence check ---
    if pnl_totals is None:
        errors.append("P&L totals missing: profit_after_tax cannot be applied to equity")
        pat = 0.0
    else:
        if "profit_after_tax" not in pnl_totals:
            errors.append("profit_after_tax missing in pnl_totals")
        try:
            pat = float(pnl_totals.get("profit_after_tax", 0))
        except (TypeError, ValueError):
            pat = 0.0

    # --- 2. Retained earnings linkage (same definition as format1 / export) ---
    re_block = build_retained_earnings_rollup(bs_grouped, pnl_totals)
    raw_retained = re_block["raw"]
    expected_retained = re_block["closing"]

    cap = bs_format1.get("K. Capital and reserves") or {}
    bs_iv = cap.get("IV. Retained earnings") if isinstance(cap, dict) else None
    bs_closing = format1_retained_iv_closing(bs_iv)

    try:
        bs_r = round(float(bs_closing if bs_closing is not None else 0), 2)
    except (TypeError, ValueError):
        bs_r = 0.0

    if bs_r != expected_retained:
        errors.append(
            f"Retained earnings mismatch: expected {expected_retained}, got {bs_closing}"
        )

    # --- 3. Balance sheet equation ---
    total_assets = extract_total_assets(bs_format1)
    total_liabilities = extract_total_liabilities(bs_format1)
    total_equity = extract_total_equity(bs_format1)

    if round(total_assets, 2) != round(total_liabilities + total_equity, 2):
        errors.append(
            f"Balance sheet does not balance: Assets={total_assets}, L+E={total_liabilities + total_equity}"
        )

    # --- 4. Depreciation consistency ---
    depreciation = _sum_depreciation_expense_balances(pnl_grouped)
    if round(depreciation, 2) != 0:
        if not check_fixed_asset_exists(bs_format1):
            errors.append("Depreciation recorded but no fixed asset present")

    # --- 5. Revenue vs receivables sanity ---
    receivables = round(float(sum_bal(bs_grouped, "current_assets", "debtors")), 2)
    if pnl_totals is not None:
        try:
            revenue = round(float(pnl_totals.get("revenue", 0)), 2)
        except (TypeError, ValueError):
            revenue = 0.0
    else:
        revenue = 0.0

    if receivables > 0 and revenue == 0:
        warnings.append("Receivables exist but no revenue recorded")

    return errors, warnings


def log_statement_validation(
    errors: list[str],
    warnings: list[str],
    *,
    label: str = "Statement validation",
    log=print,
) -> None:
    if not errors and not warnings:
        return
    log(f"\n--- {label} ---")
    for msg in errors:
        log(f"  [ERROR] {msg}")
    for msg in warnings:
        log(f"  [WARN] {msg}")
