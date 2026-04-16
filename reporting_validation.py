"""
Presentation-time checks: P&L arithmetic, BS line consistency, row completeness.
Logs issues only; does not alter figures.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _r(x) -> float:
    return round(float(x), 2)


def validate_pnl_arithmetic(pnl: dict) -> list[str]:
    """Return human-readable issues if computed P&L lines disagree."""
    issues: list[str] = []
    rev = pnl.get("revenue", 0)
    cos = pnl.get("cost_of_sales", 0)
    gp = pnl.get("gross_profit", 0)
    if _r(rev - cos) != _r(gp):
        issues.append(
            f"P&L: gross_profit {_r(gp)} != revenue - cost_of_sales ({_r(rev - cos)})"
        )

    admin = pnl.get("administrative_expenses", 0)
    dist = pnl.get("distribution_costs", 0)
    oi = pnl.get("other_operating_income", 0)
    pension = pnl.get("pension_costs", 0)
    op = pnl.get("operating_profit", 0)
    if _r(gp - admin - dist + oi - pension) != _r(op):
        issues.append(
            f"P&L: operating_profit {_r(op)} != gross - admin - distribution + other_income - pension_costs "
            f"(expected {_r(gp - admin - dist + oi - pension)})"
        )

    intr = pnl.get("interest", 0)
    tax = pnl.get("tax", 0)
    pbt = pnl.get("profit_before_tax", 0)
    pat = pnl.get("profit_after_tax", 0)
    if _r(op - intr) != _r(pbt):
        issues.append(
            f"P&L: profit_before_tax {_r(pbt)} != operating_profit - interest "
            f"(expected {_r(op - intr)})"
        )
    if _r(pbt - tax) != _r(pat):
        issues.append(
            f"P&L: profit_after_tax {_r(pat)} != profit_before_tax - tax "
            f"(expected {_r(pbt - tax)})"
        )
    return issues


def validate_bs_net_current(grouped, bs_format1: dict) -> list[str]:
    """Cross-check net current assets line vs asset/liability sums."""
    from reporting_utils import sum_cat

    issues: list[str] = []
    ca = sum_cat(grouped, "current_assets")
    cl = sum_cat(grouped, "current_liabilities")
    expected = _r(ca - cl)
    fkey = "F. Net current assets (liabilities)"
    if fkey in bs_format1:
        reported = _r(bs_format1[fkey])
        if reported != expected:
            issues.append(
                f"Balance sheet: {fkey} is {reported} but current_assets - current_liabilities = {expected}"
            )
    return issues


def _count_grouped_rows(grouped: dict) -> int:
    n = 0
    for subs in grouped.values():
        for lst in subs.values():
            n += len(lst)
    return n


def validate_classification_completeness(rows: list, pnl_grouped: dict, bs_grouped: dict) -> list[str]:
    """Every classified row should appear exactly once across P&L and BS buckets."""
    issues: list[str] = []
    n_in = len(rows)
    n_out = _count_grouped_rows(pnl_grouped) + _count_grouped_rows(bs_grouped)
    if n_in != n_out:
        issues.append(
            f"Completeness: {n_in} trial balance rows vs {n_out} rows in P&L + BS groupings"
        )
    return issues


def log_reporting_warnings(
    issues: list[str],
    *,
    label: str = "Reporting validation",
    log=print,
) -> None:
    if not issues:
        return
    log(f"\n--- WARNING: {label} ---")
    for msg in issues:
        log(f"  [WARN] {msg}")


def balance_sheet_equation_delta(bs_grouped: dict, pnl: dict) -> tuple[float, dict]:
    """
    Assets - (Liabilities + Equity) using reporting-normalized balances.
    PAT from P&L is added to equity only when it is not already reflected in equity
    TB lines (see ``infer_pat_already_in_tb_retained``).
    """
    from reporting_utils import (
        infer_pat_already_in_tb_retained,
        profit_after_tax_added_to_equity_total,
        sum_cat,
    )

    try:
        pat = float(pnl.get("profit_after_tax", 0))
    except (TypeError, ValueError):
        pat = 0.0

    assets = (
        sum_cat(bs_grouped, "fixed_assets")
        + sum_cat(bs_grouped, "current_assets")
        + sum_cat(bs_grouped, "prepayments_accrued_income")
        + sum_cat(bs_grouped, "called_up_share_capital_not_paid")
    )
    liabilities = (
        sum_cat(bs_grouped, "current_liabilities")
        + sum_cat(bs_grouped, "noncurrent_liabilities")
        + sum_cat(bs_grouped, "provisions")
        + sum_cat(bs_grouped, "pensions")
        + sum_cat(bs_grouped, "accruals_deferred_income")
    )
    equity_tb = sum_cat(bs_grouped, "equity")
    pat_in_tb = infer_pat_already_in_tb_retained(bs_grouped, pat)
    pat_addon = profit_after_tax_added_to_equity_total(bs_grouped, pat)
    equity_total = equity_tb + pat_addon
    delta = _r(assets - (liabilities + equity_total))
    detail = {
        "assets_total": assets,
        "liabilities_total": liabilities,
        "equity_tb": equity_tb,
        "profit_after_tax": pat,
        "profit_after_tax_added_to_equity": pat_addon,
        "pat_already_in_tb_retained": pat_in_tb,
        "equity_total": equity_total,
        "delta": delta,
    }
    return delta, detail


def log_balance_sheet_balance_status(
    bs_grouped: dict,
    pnl: dict,
    *,
    log=print,
    compact: bool = True,
) -> None:
    """Print BS equation check after linking PAT into equity."""
    delta, d = balance_sheet_equation_delta(bs_grouped, pnl)
    if compact:
        bal = "balanced" if abs(delta) < 0.01 else "NOT balanced"
        log(
            "[6] bs_equation    | "
            f"assets={d['assets_total']:.2f} | "
            f"liabilities={d['liabilities_total']:.2f} | "
            f"equity_tb={d['equity_tb']:.2f} | "
            f"PAT={d['profit_after_tax']:.2f} | "
            f"equity_total={d['equity_total']:.2f} | "
            f"delta={d['delta']:.2f} | {bal}"
        )
        return

    log(
        "\n--- Balance sheet equation (PAT in equity) ---\n"
        f"  assets_total = {d['assets_total']:.2f}\n"
        f"  liabilities_total = {d['liabilities_total']:.2f}\n"
        f"  equity (trial balance accounts) = {d['equity_tb']:.2f}\n"
        f"  profit_after_tax = {d['profit_after_tax']:.2f}\n"
        f"  PAT already in TB retained (inferred) = {d['pat_already_in_tb_retained']}\n"
        f"  PAT added to equity for A=L+E = {d['profit_after_tax_added_to_equity']:.2f}\n"
        f"  equity_total = {d['equity_total']:.2f}\n"
        f"  BALANCE CHECK DELTA = {d['delta']:.2f}"
    )
    if abs(delta) < 0.01:
        log("  Balance sheet balanced")
    else:
        log(f"  Still not balanced: {delta:.2f}")


def _format1_float(bs_format1: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(bs_format1.get(key, default))
    except (TypeError, ValueError):
        return default


def log_extended_balance_sheet_debug(
    bs_grouped: dict,
    pnl: dict,
    bs_format1: dict,
    rows: list,
    *,
    verbose: bool = False,
    log=print,
) -> None:
    """
    Extra DEBUG lines for pipeline.log: TB vs format1 totals, retained/PAT, fallback BS rows.
    ``sum_cat`` applies to ``bs_grouped`` only; format1 uses validation extractors / section keys.
    When ``verbose`` is False, emit one summary line only.
    """
    from reporting_utils import split_rows, sum_bal, sum_cat

    from validation import (
        _sum_numeric_leaves,
        extract_total_assets,
        extract_total_equity,
        extract_total_liabilities,
    )

    tb_fixed = sum_cat(bs_grouped, "fixed_assets")
    tb_current = sum_cat(bs_grouped, "current_assets")
    tb_prep = sum_cat(bs_grouped, "prepayments_accrued_income")
    tb_called_up = sum_cat(bs_grouped, "called_up_share_capital_not_paid")
    tb_assets_full = tb_fixed + tb_current + tb_prep + tb_called_up

    if not verbose:
        _, d_eq = balance_sheet_equation_delta(bs_grouped, pnl)
        f1_assets = extract_total_assets(bs_format1)
        f1_liab = extract_total_liabilities(bs_format1)
        f1_eq = extract_total_equity(bs_format1)
        f1_l_plus_e = _r(f1_liab + f1_eq)
        fb_sum = 0.0
        _, bs_only = split_rows(rows)
        for r in bs_only:
            if r.get("classification_type") == "fallback":
                try:
                    fb_sum += float(r.get("balance", 0))
                except (TypeError, ValueError):
                    pass
        log(
            "[detail] TB vs format1 | "
            f"TB_assets={_r(tb_assets_full)} | "
            f"format1_A={_r(f1_assets)} | "
            f"format1_L+E={_r(f1_l_plus_e)} | "
            f"format1_(L+E-A)={_r(f1_l_plus_e - f1_assets)} | "
            f"fallback_bs_sum={_r(fb_sum)} | "
            f"equity_for_equation={_r(d_eq['equity_total'])}"
        )
        return

    logger.debug(
        "Trial Balance Total Assets (fixed+current+prep+called_up): %s",
        _r(tb_assets_full),
    )
    logger.debug("Trial Balance current_assets only: %s", _r(tb_current))
    logger.debug(
        "Trial Balance Called-up Share Capital Not Paid: %s",
        _r(tb_called_up),
    )
    logger.debug("Trial Balance Pensions: %s", _r(sum_cat(bs_grouped, "pensions")))

    try:
        pat = float(pnl.get("profit_after_tax", 0))
    except (TypeError, ValueError):
        pat = 0.0
    logger.debug("Profit After Tax (PAT): %s", _r(pat))
    logger.debug(
        "Raw Retained Earnings in Trial Balance: %s",
        _r(sum_bal(bs_grouped, "equity", "retained_earnings")),
    )

    tb_cl = sum_cat(bs_grouped, "current_liabilities")
    tb_ncl = sum_cat(bs_grouped, "noncurrent_liabilities")
    tb_prov = sum_cat(bs_grouped, "provisions")
    tb_pens = sum_cat(bs_grouped, "pensions")
    tb_acc = sum_cat(bs_grouped, "accruals_deferred_income")
    tb_equity = sum_cat(bs_grouped, "equity")
    tb_partial_l_plus_eq = _r(tb_cl + tb_ncl + tb_prov + tb_equity)
    logger.debug(
        "Trial Balance (partial) CL+NCL+Prov+Equity TB: %s",
        tb_partial_l_plus_eq,
    )
    tb_full_liab = _r(tb_cl + tb_ncl + tb_prov + tb_pens + tb_acc)
    logger.debug(
        "Trial Balance liabilities (full CL+NCL+Prov+Pensions+Accruals): %s",
        tb_full_liab,
    )

    _, d_eq = balance_sheet_equation_delta(bs_grouped, pnl)
    logger.debug(
        "Trial Balance equity for A=L+E (TB equity + PAT add-on): %s",
        _r(d_eq["equity_total"]),
    )
    logger.debug(
        "Trial Balance Liabilities + Equity (full, for equation): %s",
        _r(d_eq["liabilities_total"] + d_eq["equity_total"]),
    )

    f1_assets = extract_total_assets(bs_format1)
    f1_liab = extract_total_liabilities(bs_format1)
    f1_eq = extract_total_equity(bs_format1)
    f1_l_plus_e = _r(f1_liab + f1_eq)
    logger.debug("Format1 Total Assets (B+C+D): %s", f1_assets)
    logger.debug("Format1 Total Liabilities (E+H+I+J): %s", f1_liab)
    logger.debug("Format1 Total Equity (K): %s", f1_eq)
    logger.debug(
        "Format1 Liabilities + Equity (E+H+I+J+K): %s",
        f1_l_plus_e,
    )

    e_key = "E. Creditors: amounts falling due within one year"
    h_key = "H. Creditors: amounts falling due after more than one year"
    i_key = "I. Provisions for liabilities"
    f1_e_h_i_k = _r(
        _format1_float(bs_format1, e_key)
        + _format1_float(bs_format1, h_key)
        + _format1_float(bs_format1, i_key)
        + f1_eq
    )
    logger.debug(
        "Format1 (E+H+I+K only, omits J accruals): %s",
        f1_e_h_i_k,
    )

    logger.debug(
        "Balance Sheet Discrepancy Format1 (L+E - A): %s",
        _r(f1_l_plus_e - f1_assets),
    )

    _, bs_only = split_rows(rows)
    fb_sum = 0.0
    for r in bs_only:
        if r.get("classification_type") == "fallback":
            try:
                fb_sum += float(r.get("balance", 0))
            except (TypeError, ValueError):
                pass
    logger.debug(
        "Fallback rows on balance sheet (sum of balances): %s",
        _r(fb_sum),
    )

    b_block = bs_format1.get("B. Fixed assets") or {}
    f1_b_total = (
        _sum_numeric_leaves(b_block) if isinstance(b_block, dict) else 0.0
    )
    logger.debug("Format1 section B (Fixed assets) total: %s", _r(f1_b_total))
    logger.debug(
        "Format1 line E (creditors within one year): %s",
        _format1_float(bs_format1, e_key),
    )
    logger.debug(
        "Called-up share capital not paid is in TB asset total above; "
        "format1 embeds in B+C+D as applicable (no separate line).",
    )
