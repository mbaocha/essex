"""
Reporting layer: P&L and simplified Balance Sheet from classified trial balance rows.
"""
from reporting_utils import (
    build_retained_earnings_rollup,
    group_balance_sheet_rows,
    group_rows,
    normalize_for_reporting,
    split_rows,
)


def _r2(value):
    return round(float(value), 2)


def aggregate_group(grouped):
    totals = {}

    for cat, subcats in grouped.items():
        totals[cat] = {}
        for sub, items in subcats.items():
            totals[cat][sub] = sum(i["balance"] for i in items)

    return totals


def build_pnl(pnl_grouped):
    totals = aggregate_group(pnl_grouped)

    # Turnover = sum of every subcategory under revenue (all category=="revenue" lines).
    revenue = sum(totals.get("revenue", {}).values())
    cost_of_sales = sum(totals.get("cost_of_sales", {}).values())
    gross_profit = revenue - cost_of_sales

    admin = sum(totals.get("administrative_expenses", {}).values())
    distribution = sum(totals.get("distribution_costs", {}).values())
    other_income = sum(totals.get("other_operating_income", {}).values())
    pension = sum(totals.get("pension_costs", {}).values())

    operating_profit = gross_profit - admin - distribution + other_income - pension

    interest = sum(totals.get("interest", {}).values())
    tax = sum(totals.get("tax", {}).values())
    dividends = sum(totals.get("dividends", {}).values())

    profit_before_tax = operating_profit - interest
    profit_after_tax = profit_before_tax - tax

    return {
        "revenue": _r2(revenue),
        "cost_of_sales": _r2(cost_of_sales),
        "gross_profit": _r2(gross_profit),
        "administrative_expenses": _r2(admin),
        "distribution_costs": _r2(distribution),
        "other_operating_income": _r2(other_income),
        "pension_costs": _r2(pension),
        "operating_profit": _r2(operating_profit),
        "interest": _r2(interest),
        "profit_before_tax": _r2(profit_before_tax),
        "tax": _r2(tax),
        "profit_after_tax": _r2(profit_after_tax),
        "dividends": _r2(dividends),
    }


def build_balance_sheet(bs_grouped, pnl=None):
    totals = aggregate_group(bs_grouped)

    def _round_sub(d):
        return {k: _r2(v) for k, v in d.items()}

    equity = dict(_round_sub(totals.get("equity", {})))
    if pnl is not None and "retained_earnings" in equity:
        re = build_retained_earnings_rollup(bs_grouped, pnl)
        equity["retained_earnings"] = _r2(re["closing"])

    return {
        "fixed_assets": _round_sub(totals.get("fixed_assets", {})),
        "current_assets": _round_sub(totals.get("current_assets", {})),
        "prepayments": _round_sub(totals.get("prepayments_accrued_income", {})),
        "current_liabilities": _round_sub(totals.get("current_liabilities", {})),
        "noncurrent_liabilities": _round_sub(totals.get("noncurrent_liabilities", {})),
        "provisions": _round_sub(totals.get("provisions", {})),
        "equity": equity,
    }


def build_statements(rows):
    pnl_rows, bs_rows = split_rows(rows)

    pnl_grouped = normalize_for_reporting(group_rows(pnl_rows))
    bs_grouped = normalize_for_reporting(group_balance_sheet_rows(bs_rows))

    pnl = build_pnl(pnl_grouped)
    balance_sheet = build_balance_sheet(bs_grouped, pnl=pnl)

    return {
        "profit_and_loss": pnl,
        "balance_sheet": balance_sheet,
    }
