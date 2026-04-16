"""
Split and group classified trial balance rows for P&L vs Balance Sheet reporting.
"""
import copy
import logging
import re
from collections import defaultdict

logger = logging.getLogger(__name__)

from financial_schema import BALANCE_SHEET_STRUCTURE, PROFIT_AND_LOSS_STRUCTURE

# QBO / trial balance sign convention: flip credit-nature categories so balances aggregate consistently.
SIGN_RULES = {
    "revenue": -1,
    "equity": -1,
    "current_liabilities": -1,
    "noncurrent_liabilities": -1,
    "provisions": -1,
    "pensions": -1,
    "cost_of_sales": 1,
    "administrative_expenses": 1,
    "distribution_costs": 1,
    "other_operating_income": 1,
    "interest": 1,
    "tax": 1,
    "pension_costs": 1,
    "current_assets": 1,
    "fixed_assets": 1,
    "prepayments_accrued_income": 1,
    "accruals_deferred_income": -1,
}


def normalize_sign(row):
    cat = row["classification"].get("category")
    sign = SIGN_RULES.get(cat, 1)
    row["balance"] = row["balance"] * sign
    return row


def sum_bal(grouped, cat, sub):
    return sum(r["balance"] for r in grouped.get(cat, {}).get(sub, []))


def sum_cat(grouped, cat):
    total = 0
    for sub in grouped.get(cat, {}).values():
        total += sum(r["balance"] for r in sub)
    return total


def _r(value):
    return round(float(value), 2)


# When |A - L - equity_tb| <= this, treat PAT as already reflected in equity TB lines.
_SURPLUS_TOL = 0.02


def bs_surplus_before_pat_equity_addon(grouped) -> float:
    """
    Assets − Liabilities − Equity using **reporting** balances on ``grouped`` rows.

    ``grouped`` should be output of ``normalize_for_reporting`` so liabilities and
    equity use signed ``raw_balance`` conventions (not per-row ``abs``), preserving
    offsetting entries and the trial-balance identity in display space.

    If this is ~0, PAT is already reflected in equity TB lines. If it is ~PAT, PAT
    from the P&L must be added once to retained (legacy roll-up).
    """
    assets = (
        sum_cat(grouped, "fixed_assets")
        + sum_cat(grouped, "current_assets")
        + sum_cat(grouped, "prepayments_accrued_income")
        + sum_cat(grouped, "called_up_share_capital_not_paid")
    )
    liabilities = (
        sum_cat(grouped, "current_liabilities")
        + sum_cat(grouped, "noncurrent_liabilities")
        + sum_cat(grouped, "provisions")
        + sum_cat(grouped, "pensions")
        + sum_cat(grouped, "accruals_deferred_income")
    )
    equity_tb = sum_cat(grouped, "equity")
    return _r(assets - liabilities - equity_tb)


def infer_pat_already_in_tb_retained(grouped, pat: float) -> bool:
    """
    Infer whether current-year PAT is already included in the retained earnings TB line.

    Uses ``bs_surplus_before_pat_equity_addon``, which aggregates **reporting** balances
    built from signed trial-balance ``raw_balance`` (credit-style BS categories use ``-raw``,
    assets use ``raw``, contra-assets use ``-abs(raw)``). That preserves economic netting
    (e.g. offsetting equity legs, creditor debits vs credits) so surplus is not distorted
    by per-row ``abs``.

    When PAT is negligible, always False (additive model). Otherwise: surplus ~0 => in TB;
    surplus ~PAT => add PAT once. If neither matches within tolerance, default False.
    """
    pat = _r(float(pat))
    if abs(pat) <= _SURPLUS_TOL:
        return False
    surplus = bs_surplus_before_pat_equity_addon(grouped)
    if abs(surplus) <= _SURPLUS_TOL:
        return True
    if abs(surplus - pat) <= _SURPLUS_TOL:
        return False
    return False


def profit_after_tax_added_to_equity_total(grouped, pat: float) -> float:
    """Amount of PAT to add to equity_tb for A = L + E (0 when PAT already in TB retained)."""
    if infer_pat_already_in_tb_retained(grouped, pat):
        return 0.0
    return _r(pat)


# Keys under ``IV. Retained earnings`` in format-1 BS (PDF / validation must match).
RE_FORMAT1_RETAINED_BROUGHT_FORWARD = "Retained earnings brought forward"
RE_FORMAT1_RETAINED_PL_FOR_YEAR = "Profit / (Loss) for the year"
RE_FORMAT1_RETAINED_CLOSING = "Closing retained earnings"
# Synthetic format-1 line under K. Capital and reserves when A ≠ L + E (within tolerance).
RE_FORMAT1_SUSPENSE_ACCOUNT = "V. Suspense account"


def format1_retained_iv_closing(iv_or_scalar):
    """Closing retained figure from format-1 ``IV`` node (dict with breakdown or legacy scalar)."""
    if isinstance(iv_or_scalar, dict):
        v = iv_or_scalar.get(RE_FORMAT1_RETAINED_CLOSING)
        return v
    return iv_or_scalar


# Contra-asset / netting lines only appear under these BS categories.
_CONTRA_ACCOUNT_CATEGORIES = frozenset(
    {
        "fixed_assets",
        "current_assets",
        "provisions",
    }
)

# Phrases in the account name (normalized) that identify contra / allowance lines.
_CONTRA_NAME_MARKERS = (
    "accumulated depreciation",
    "less depreciation",
    "less accumulated depreciation",
    "provision",
    "allowance",
)


def _normalize_account_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", "", (name or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def is_contra_account_row(name: str, category: str) -> bool:
    """True when this row nets against assets (contra) rather than stand-alone liability."""
    if category not in _CONTRA_ACCOUNT_CATEGORIES:
        return False
    n = _normalize_account_name(name)
    return any(marker in n for marker in _CONTRA_NAME_MARKERS)


# Balance-sheet categories where credits are stored as negative raw balances (QBO-style).
# Presentation uses ``-raw`` so credit balances become positive magnitudes and offsetting
# debits/credits net correctly (unlike per-row ``abs``, which inflates both legs).
_BS_CREDIT_PRESENTATION_CATEGORIES = frozenset(
    {
        "current_liabilities",
        "noncurrent_liabilities",
        "provisions",
        "pensions",
        "accruals_deferred_income",
        "equity",
    }
)


def _reporting_balance_from_raw(
    raw: float, is_contra: bool, category: str | None = None
) -> float:
    r = float(raw)
    if is_contra:
        return _r(-abs(r))
    cat = category or ""
    if cat in _BS_CREDIT_PRESENTATION_CATEGORIES:
        return _r(-r)
    if cat in BALANCE_SHEET_CATEGORIES:
        return _r(r)
    return _r(abs(r))


def normalize_for_reporting(grouped_data: dict) -> dict:
    """
    Return a new grouped structure with presentation ``balance`` on row copies.
    ``raw_balance`` on each copy is preserved from the source row; original row
    dicts are not mutated.

    Balance sheet: debit-nature categories (e.g. assets) keep signed ``raw``;
    credit-nature categories (liabilities, equity, provisions, …) use ``-raw`` so
    totals match the trial-balance identity in UK-style display space. Contra-asset
    rows still use ``-abs(raw)``. P&L categories continue to use magnitudes (``abs``).
    """
    out: dict = {}
    for cat, subs in grouped_data.items():
        out[cat] = {}
        for sub, rows in subs.items():
            norm_rows = []
            for r in rows:
                row_copy = copy.copy(r)
                raw = r.get("raw_balance", r.get("balance", 0))
                row_copy["raw_balance"] = raw
                name = r.get("name") or ""
                is_contra = is_contra_account_row(name, cat)
                row_copy["is_contra_account"] = is_contra
                nb = _reporting_balance_from_raw(raw, is_contra, cat)
                row_copy["balance"] = nb
                row_copy["reporting_balance"] = nb
                norm_rows.append(row_copy)
            out[cat][sub] = norm_rows
    return out


def build_retained_earnings_rollup(grouped, pnl_totals=None):
    """
    Single definition of retained earnings for reporting, P&L linkage, and exports.

    ``raw`` is the sum of reporting-normalized ``balance`` for ``equity`` /
    ``retained_earnings``. When current-year PAT is **not** already in that TB line,
    ``closing`` = raw + PAT. When PAT **is** already included in TB retained (inferred
    from A − L − equity_tb ≈ 0), ``closing`` = raw and ``brought_forward`` = raw − PAT
    so the movement still ties out.

    Returns dict: ``raw``, ``profit_after_tax``, ``closing``, ``brought_forward``,
    ``pat_already_in_tb_retained`` (all monetary values rounded to 2 dp).
    """
    raw = _r(sum_bal(grouped, "equity", "retained_earnings"))
    if pnl_totals is None:
        return {
            "raw": raw,
            "profit_after_tax": 0.0,
            "closing": raw,
            "brought_forward": raw,
            "pat_already_in_tb_retained": False,
        }
    try:
        pat = float(pnl_totals.get("profit_after_tax", 0))
    except (TypeError, ValueError):
        pat = 0.0
    pat = _r(pat)
    in_tb = infer_pat_already_in_tb_retained(grouped, pat)
    if in_tb:
        closing = raw
        brought_forward = _r(raw - pat)
    else:
        closing = _r(raw + pat)
        brought_forward = raw
    logger.debug(
        "Profit After Tax: %s | Raw retained earnings (TB line): %s | "
        "pat_already_in_tb_retained: %s | Brought forward (display): %s | "
        "Closing retained earnings: %s",
        pat,
        raw,
        in_tb,
        brought_forward,
        closing,
    )
    return {
        "raw": raw,
        "profit_after_tax": pat,
        "closing": closing,
        "brought_forward": brought_forward,
        "pat_already_in_tb_retained": in_tb,
    }


def build_balance_sheet_format1(grouped, pnl=None):
    """
    UK-style balance sheet layout. If ``pnl`` is provided, current-year
    ``profit_after_tax`` is linked into IV. Retained earnings: either added to the
    TB retained line (when PAT is not already in that line) or shown as movement
    only (when PAT is already in TB retained; see ``build_retained_earnings_rollup``).
    """
    fixed_assets_total = sum_cat(grouped, "fixed_assets")
    current_assets_total = sum_cat(grouped, "current_assets")
    current_liabilities_total = sum_cat(grouped, "current_liabilities")
    net_current_assets = _r(current_assets_total - current_liabilities_total)
    total_assets_less_current_liabilities = _r(
        fixed_assets_total + current_assets_total - current_liabilities_total
    )

    re = build_retained_earnings_rollup(grouped, pnl)
    opening_retained = re["brought_forward"]
    profit_after_tax = re["profit_after_tax"]
    closing_retained = re["closing"]
    assert round(opening_retained + profit_after_tax, 2) == round(closing_retained, 2)
    retained_iv = {
        RE_FORMAT1_RETAINED_BROUGHT_FORWARD: opening_retained,
        RE_FORMAT1_RETAINED_PL_FOR_YEAR: profit_after_tax,
        RE_FORMAT1_RETAINED_CLOSING: closing_retained,
    }

    return {
        "B. Fixed assets": {
            "I. Intangible assets": _r(sum_bal(grouped, "fixed_assets", "intangible_assets")),
            "II. Tangible assets": _r(sum_bal(grouped, "fixed_assets", "tangible_assets")),
            "III. Investments": _r(sum_bal(grouped, "fixed_assets", "investments")),
        },
        "C. Current assets": {
            "I. Stocks": _r(sum_bal(grouped, "current_assets", "stocks")),
            "II. Debtors": _r(sum_bal(grouped, "current_assets", "debtors")),
            "III. Investments": _r(sum_bal(grouped, "current_assets", "investments")),
            "IV. Cash at bank and in hand": _r(
                sum_bal(grouped, "current_assets", "cash")
            ),
            "V. Other current assets": _r(sum_bal(grouped, "current_assets", "other")),
        },
        "D. Prepayments and accrued income": _r(
            sum_cat(grouped, "prepayments_accrued_income")
        ),
        "E. Creditors: amounts falling due within one year": _r(
            sum_cat(grouped, "current_liabilities")
        ),
        "F. Net current assets (liabilities)": net_current_assets,
        "G. Total assets less current liabilities": total_assets_less_current_liabilities,
        "H. Creditors: amounts falling due after more than one year": _r(
            sum_cat(grouped, "noncurrent_liabilities")
        ),
        "I. Provisions for liabilities": _r(abs(sum_cat(grouped, "provisions"))),
        "J. Accruals and deferred income": _r(
            sum_cat(grouped, "accruals_deferred_income")
        ),
        "K. Capital and reserves": {
            "I. Share capital": _r(sum_bal(grouped, "equity", "share_capital")),
            "II. Share premium account": _r(sum_bal(grouped, "equity", "share_premium")),
            "III. Reserves": _r(sum_bal(grouped, "equity", "reserves")),
            "IV. Retained earnings": retained_iv,
        },
    }


def build_pnl_format1(pnl):
    """
    Ordered UK-style P&L lines for PDF. Keys match ``pdf_report`` presentation mapping.

    Computed-only lines (no TB detail) are: Gross profit, Operating profit,
    Profit before tax, Profit after tax. All other keys map to grouped P&L categories.
    """
    return {
        "Turnover": pnl.get("revenue", 0),
        "Cost of sales": pnl.get("cost_of_sales", 0),
        "Gross profit": pnl.get("gross_profit", 0),
        "Administrative expenses": pnl.get("administrative_expenses", 0),
        "Distribution costs": pnl.get("distribution_costs", 0),
        "Other operating income": pnl.get("other_operating_income", 0),
        "Pension costs": pnl.get("pension_costs", 0),
        "Operating profit": pnl.get("operating_profit", 0),
        "Interest": pnl.get("interest", 0),
        "Profit before tax": pnl.get("profit_before_tax", 0),
        "Tax": pnl.get("tax", 0),
        "Profit after tax": pnl.get("profit_after_tax", 0),
        "Dividends": pnl.get("dividends", 0),
    }


# Every P&L / BS schema category must appear in exactly one of these sets (completeness).
P_AND_L_CATEGORIES = frozenset(PROFIT_AND_LOSS_STRUCTURE.keys())
BALANCE_SHEET_CATEGORIES = frozenset(BALANCE_SHEET_STRUCTURE.keys())


def split_rows(rows):
    """
    Split classified rows into P&L and Balance Sheet buckets.
    """
    pnl_rows = []
    bs_rows = []

    for r in rows:
        classification = r.get("classification", {})
        category = classification.get("category")

        if category in P_AND_L_CATEGORIES:
            pnl_rows.append(r)
        elif category in BALANCE_SHEET_CATEGORIES:
            bs_rows.append(r)

    return pnl_rows, bs_rows


def group_rows(rows):
    """
    Group rows into:
    {
        category: {
            subcategory: [rows]
        }
    }
    """
    grouped = defaultdict(lambda: defaultdict(list))

    for r in rows:
        classification = r.get("classification", {})
        category = classification.get("category")
        subcategory = classification.get("subcategory", "other")

        if not category:
            continue

        grouped[category][subcategory].append(r)

    return grouped


def _is_bad_debt_provision_name(name: str) -> bool:
    """True for allowance lines we net against trade debtors (matches prior PDF logic)."""
    return "bad debt" in (name or "").lower()


def reclassify_bad_debt_provision_to_debtors(grouped: dict) -> dict:
    """
    Move bad-debt provision rows from ``provisions`` to ``current_assets`` / ``debtors``
    so aggregates and format-1 use net debtors. Mutates ``grouped`` and row
    ``classification`` dicts (same objects as trial balance rows).
    """
    prov = grouped.get("provisions")
    if not prov:
        return grouped

    moved: list = []
    for sub in list(prov.keys()):
        rows = prov.get(sub) or []
        keep = []
        for r in rows:
            if _is_bad_debt_provision_name(r.get("name") or ""):
                moved.append(r)
            else:
                keep.append(r)
        if keep:
            prov[sub] = keep
        else:
            del prov[sub]

    for r in moved:
        cls = r.setdefault("classification", {})
        cls["category"] = "current_assets"
        cls["subcategory"] = "debtors"
        grouped.setdefault("current_assets", {}).setdefault("debtors", []).append(r)

    if prov is not None and len(prov) == 0:
        del grouped["provisions"]

    return grouped


def group_balance_sheet_rows(rows):
    """Like ``group_rows`` for balance-sheet rows, then net bad-debt provisions into debtors."""
    grouped = group_rows(rows)
    return reclassify_bad_debt_provision_to_debtors(grouped)


def trial_balance_export_payload(
    rows: list,
    metadata: dict,
    retained_earnings: dict | None = None,
    balance_sheet_suspense: dict | None = None,
) -> dict:
    """
    Build JSON-serializable output: ``metadata`` from the PDF header and
    ``trial_balance`` row dicts without ``state`` (classification fields preserved).

    When ``retained_earnings`` is provided, it should be the dict from
    ``build_retained_earnings_rollup`` (``raw`` / ``profit_after_tax`` / ``closing``)
    so exports align with format-1 / PDF retained earnings.

    When ``balance_sheet_suspense`` is provided (from ``apply_format1_balance_sheet_suspense``),
    a synthetic trial-balance row is appended and a ``balance_sheet_suspense`` summary object
    is included for audit.
    """
    export_rows = [{k: v for k, v in r.items() if k != "state"} for r in rows]
    out: dict = {
        "metadata": metadata,
        "trial_balance": export_rows,
    }
    if retained_earnings is not None:
        out["retained_earnings"] = retained_earnings
    if balance_sheet_suspense is not None:
        out["balance_sheet_suspense"] = balance_sheet_suspense
        try:
            amt = round(float(balance_sheet_suspense.get("amount", 0)), 2)
        except (TypeError, ValueError):
            amt = 0.0
        if abs(amt) > 0.005:
            synth = {
                "code": "SUSPENSE_ACCOUNT",
                "name": "Suspense adjustment",
                "debit": max(amt, 0.0),
                "credit": max(-amt, 0.0),
                "balance": amt,
                "raw_balance": amt,
                "classification": {
                    "category": "equity",
                    "subcategory": "suspense",
                },
                "classification_type": "synthetic",
                "confidence": 1.0,
                "reason": "Format1 balance sheet A vs L+E discrepancy",
                "synthetic": True,
                "suspense": True,
            }
            export_rows.append(synth)
    return out
