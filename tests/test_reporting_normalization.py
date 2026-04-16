"""Unit tests for reporting presentation normalization (deterministic)."""

import json
import sys
from pathlib import Path

import pytest

# Project root (parent of tests/)
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from metadata import EMPTY_METADATA
from reporting import build_pnl
from reporting_utils import (
    RE_FORMAT1_RETAINED_BROUGHT_FORWARD,
    RE_FORMAT1_RETAINED_CLOSING,
    RE_FORMAT1_RETAINED_PL_FOR_YEAR,
    RE_FORMAT1_SUSPENSE_ACCOUNT,
    build_balance_sheet_format1,
    build_retained_earnings_rollup,
    group_balance_sheet_rows,
    group_rows,
    infer_pat_already_in_tb_retained,
    normalize_for_reporting,
    reclassify_bad_debt_provision_to_debtors,
    split_rows,
    sum_bal,
    sum_cat,
    trial_balance_export_payload,
)
from validation import (
    apply_format1_balance_sheet_suspense,
    extract_total_assets,
    extract_total_equity,
    extract_total_liabilities,
)


def test_normalize_positive_revenue_liabilities_and_pnl_math():
    """Negative credit-style revenue and liabilities become positive magnitudes; P&L ties out."""
    pnl_grouped = {
        "revenue": {
            "turnover": [
                {"name": "Sales", "balance": -1000.0, "raw_balance": -1000.0},
            ],
        },
        "cost_of_sales": {
            "direct_costs": [
                {"name": "Materials", "balance": 300.0, "raw_balance": 300.0},
            ],
        },
        "administrative_expenses": {
            "operating_expenses": [
                {"name": "Rent", "balance": 200.0, "raw_balance": 200.0},
            ],
        },
        "distribution_costs": {"_FLAT": []},
        "other_operating_income": {"_FLAT": []},
        "interest": {"interest_payable": []},
        "tax": {"corporation_tax": []},
        "pension_costs": {"pension_costs": []},
    }

    bs_grouped = {
        "current_liabilities": {
            "other": [
                {"name": "Creditors", "balance": -500.0, "raw_balance": -500.0},
            ],
        },
        "current_assets": {
            "cash": [
                {"name": "Bank", "balance": 1200.0, "raw_balance": 1200.0},
            ],
        },
    }

    n_pnl = normalize_for_reporting(pnl_grouped)
    n_bs = normalize_for_reporting(bs_grouped)

    rev_row = n_pnl["revenue"]["turnover"][0]
    assert rev_row["raw_balance"] == -1000.0
    assert rev_row["balance"] == 1000.0
    assert rev_row["reporting_balance"] == 1000.0
    assert rev_row.get("is_contra_account") is False

    lia_row = n_bs["current_liabilities"]["other"][0]
    assert lia_row["raw_balance"] == -500.0
    assert lia_row["balance"] == 500.0
    assert lia_row.get("is_contra_account") is False

    cash_row = n_bs["current_assets"]["cash"][0]
    assert cash_row["balance"] == 1200.0

    pnl = build_pnl(n_pnl)
    assert pnl["revenue"] == 1000.0
    assert pnl["cost_of_sales"] == 300.0
    assert pnl["gross_profit"] == 700.0
    assert pnl["administrative_expenses"] == 200.0
    assert pnl["operating_profit"] == 500.0
    assert pnl["profit_after_tax"] == 500.0

    for k, v in pnl.items():
        assert round(v, 2) == v, f"{k} should be rounded to 2 dp"


def test_trial_balance_export_payload_strips_state_and_summary():
    rows = [
        {
            "name": "A",
            "balance": 1.0,
            "classification_type": "deterministic",
            "confidence": 1.0,
            "reason": "x",
            "state": {"current_stage": "finalized", "history": ["parsed"]},
        },
        {
            "name": "B",
            "balance": -1.0,
            "classification_type": "llm",
            "confidence": 0.9,
            "reason": "y",
            "state": {"current_stage": "finalized", "history": ["parsed"]},
        },
    ]
    payload = trial_balance_export_payload(rows, EMPTY_METADATA)
    assert "state" not in payload["trial_balance"][0]
    assert len(payload["trial_balance"]) == 2
    assert payload["metadata"] == EMPTY_METADATA
    assert payload["trial_balance"][0]["reason"] == "x"
    assert "retained_earnings" not in payload


def test_trial_balance_export_payload_includes_retained_earnings():
    rows = [
        {
            "name": "A",
            "balance": 1.0,
            "classification_type": "deterministic",
            "confidence": 1.0,
            "reason": "x",
        },
    ]
    re = {"raw": 100.0, "profit_after_tax": 25.5, "closing": 125.5}
    payload = trial_balance_export_payload(rows, EMPTY_METADATA, retained_earnings=re)
    assert payload["retained_earnings"] == re


def test_build_retained_earnings_rollup_adds_pat():
    grouped = {
        "equity": {
            "retained_earnings": [
                {"name": "Retained", "balance": 1000.0, "raw_balance": -1000.0},
            ],
        },
    }
    pnl = {"profit_after_tax": 200.0}
    r = build_retained_earnings_rollup(grouped, pnl)
    assert r["raw"] == 1000.0
    assert r["profit_after_tax"] == 200.0
    assert r["closing"] == 1200.0
    assert r["brought_forward"] == 1000.0
    assert r["pat_already_in_tb_retained"] is False


def test_format1_iv_retained_breakdown_and_equity_total():
    grouped = {
        "equity": {
            "share_capital": [
                {"name": "Ordinary shares", "balance": 10.0, "raw_balance": -10.0},
            ],
            "retained_earnings": [
                {"name": "Retained", "balance": 100.0, "raw_balance": -100.0},
            ],
        },
    }
    pnl = {"profit_after_tax": 25.0}
    bs = build_balance_sheet_format1(grouped, pnl)
    iv = bs["K. Capital and reserves"]["IV. Retained earnings"]
    assert isinstance(iv, dict)
    assert iv[RE_FORMAT1_RETAINED_BROUGHT_FORWARD] == 100.0
    assert iv[RE_FORMAT1_RETAINED_PL_FOR_YEAR] == 25.0
    assert iv[RE_FORMAT1_RETAINED_CLOSING] == 125.0
    assert round(
        iv[RE_FORMAT1_RETAINED_BROUGHT_FORWARD] + iv[RE_FORMAT1_RETAINED_PL_FOR_YEAR],
        2,
    ) == round(iv[RE_FORMAT1_RETAINED_CLOSING], 2)
    # Equity total must count IV closing once, not sum movement lines
    assert extract_total_equity(bs) == round(10.0 + 125.0, 2)


def test_build_retained_earnings_rollup_without_pnl():
    grouped = {
        "equity": {
            "retained_earnings": [
                {"name": "Retained", "balance": 50.0, "raw_balance": -50.0},
            ],
        },
    }
    r = build_retained_earnings_rollup(grouped, None)
    assert r["raw"] == 50.0
    assert r["profit_after_tax"] == 0.0
    assert r["closing"] == 50.0
    assert r["brought_forward"] == 50.0
    assert r["pat_already_in_tb_retained"] is False


def test_pat_already_in_tb_retained_avoids_double_count():
    """When A − L − equity_tb ≈ 0, TB retained already includes PAT; do not add PAT again."""
    grouped = {
        "current_assets": {
            "cash": [
                {"name": "Cash", "balance": 1000.0, "raw_balance": 1000.0},
            ],
        },
        "current_liabilities": {
            "creditors": [
                {"name": "Creditors", "balance": 400.0, "raw_balance": -400.0},
            ],
        },
        "equity": {
            "retained_earnings": [
                {"name": "Retained earnings", "balance": 600.0, "raw_balance": -600.0},
            ],
        },
    }
    n = normalize_for_reporting(grouped)
    pat = 100.0
    pnl = {"profit_after_tax": pat}
    r = build_retained_earnings_rollup(n, pnl)
    assert r["pat_already_in_tb_retained"] is True
    assert r["raw"] == 600.0
    assert r["closing"] == 600.0
    assert r["brought_forward"] == 500.0
    assert r["profit_after_tax"] == pat
    bs = build_balance_sheet_format1(n, pnl)
    iv = bs["K. Capital and reserves"]["IV. Retained earnings"]
    assert iv[RE_FORMAT1_RETAINED_BROUGHT_FORWARD] == 500.0
    assert iv[RE_FORMAT1_RETAINED_PL_FOR_YEAR] == pat
    assert iv[RE_FORMAT1_RETAINED_CLOSING] == 600.0


def test_contra_accumulated_depreciation_nets_fixed_assets():
    """Gross asset + accumulated depreciation (contra) = net fixed assets."""
    grouped = {
        "fixed_assets": {
            "tangible_assets": [
                {
                    "name": "Plant and Machinery",
                    "balance": 15000.0,
                    "raw_balance": 15000.0,
                },
                {
                    "name": "Less Accumulated Depreciation on Plant and Machinery",
                    "balance": -3750.0,
                    "raw_balance": -3750.0,
                },
            ],
        },
    }
    n = normalize_for_reporting(grouped)
    gross = n["fixed_assets"]["tangible_assets"][0]
    dep = n["fixed_assets"]["tangible_assets"][1]
    assert gross["is_contra_account"] is False
    assert gross["balance"] == 15000.0
    assert dep["is_contra_account"] is True
    assert dep["raw_balance"] == -3750.0
    assert dep["reporting_balance"] == -3750.0
    assert sum_cat(n, "fixed_assets") == 11250.0


def test_bad_debt_provision_reclassified_to_debtors_nets_receivables():
    """Bad-debt lines move from provisions to debtors; subtotal matches net debtors."""
    grouped = {
        "current_assets": {
            "debtors": [
                {
                    "name": "Trade Debtors",
                    "balance": 10000.0,
                    "raw_balance": 10000.0,
                    "classification": {
                        "category": "current_assets",
                        "subcategory": "debtors",
                    },
                },
            ],
        },
        "provisions": {
            "_FLAT": [
                {
                    "name": "Bad debt provision",
                    "balance": -2000.0,
                    "raw_balance": -2000.0,
                    "classification": {"category": "provisions", "subcategory": "_FLAT"},
                },
            ],
        },
    }
    reclassify_bad_debt_provision_to_debtors(grouped)
    assert "provisions" not in grouped
    n = normalize_for_reporting(grouped)
    assert sum_bal(n, "current_assets", "debtors") == 8000.0
    bs = build_balance_sheet_format1(n, None)
    assert bs["C. Current assets"]["II. Debtors"] == 8000.0


def test_apply_format1_balance_sheet_suspense_closes_gap():
    ret_iv = {
        RE_FORMAT1_RETAINED_BROUGHT_FORWARD: 0.0,
        RE_FORMAT1_RETAINED_PL_FOR_YEAR: 0.0,
        RE_FORMAT1_RETAINED_CLOSING: 0.0,
    }
    bs_format1 = {
        "B. Fixed assets": {
            "I. Intangible assets": 0.0,
            "II. Tangible assets": 100.0,
            "III. Investments": 0.0,
        },
        "C. Current assets": {
            "I. Stocks": 0.0,
            "II. Debtors": 0.0,
            "III. Investments": 0.0,
            "IV. Cash at bank and in hand": 0.0,
            "V. Other current assets": 0.0,
        },
        "D. Prepayments and accrued income": 0.0,
        "E. Creditors: amounts falling due within one year": 0.0,
        "F. Net current assets (liabilities)": 0.0,
        "G. Total assets less current liabilities": 0.0,
        "H. Creditors: amounts falling due after more than one year": 0.0,
        "I. Provisions for liabilities": 0.0,
        "J. Accruals and deferred income": 0.0,
        "K. Capital and reserves": {
            "I. Share capital": 0.0,
            "II. Share premium account": 0.0,
            "III. Reserves": 0.0,
            "IV. Retained earnings": ret_iv,
        },
    }
    assert extract_total_assets(bs_format1) == 100.0
    info = apply_format1_balance_sheet_suspense(bs_format1)
    assert info is not None
    assert info["amount"] == 100.0
    assert bs_format1["K. Capital and reserves"][RE_FORMAT1_SUSPENSE_ACCOUNT] == 100.0
    assert (
        round(
            extract_total_assets(bs_format1)
            - extract_total_liabilities(bs_format1)
            - extract_total_equity(bs_format1),
            2,
        )
        == 0.0
    )


def test_offsetting_equity_debit_credit_nets_to_zero_not_abs_inflated():
    """
    QBO-style offsetting equity (e.g. reserve debit vs retained credit) must net in
    reporting totals, not sum as two positive abs() legs.
    """
    grouped = {
        "equity": {
            "reserves": [
                {
                    "name": "Opening balance / clearing",
                    "balance": 10000.0,
                    "raw_balance": 10000.0,
                },
            ],
            "retained_earnings": [
                {
                    "name": "Retained profit balance forward account",
                    "balance": -10000.0,
                    "raw_balance": -10000.0,
                },
            ],
        },
    }
    n = normalize_for_reporting(grouped)
    assert sum_cat(n, "equity") == 0.0
    assert sum_bal(n, "equity", "reserves") == -10000.0
    assert sum_bal(n, "equity", "retained_earnings") == 10000.0


def test_infer_pat_true_when_retained_tb_includes_pat_not_double_counted():
    """Surplus ~0 with non-zero PAT ⇒ retained TB line already includes PAT."""
    grouped = {
        "current_assets": {
            "cash": [{"name": "Cash", "balance": 1200.0, "raw_balance": 1200.0}],
        },
        "current_liabilities": {
            "creditors": [
                {"name": "Creditors", "balance": -400.0, "raw_balance": -400.0},
            ],
        },
        "equity": {
            "retained_earnings": [
                {
                    "name": "Retained Earnings",
                    "balance": -800.0,
                    "raw_balance": -800.0,
                },
            ],
        },
    }
    n = normalize_for_reporting(grouped)
    pat = 200.0
    assert infer_pat_already_in_tb_retained(n, pat) is True
    r = build_retained_earnings_rollup(n, {"profit_after_tax": pat})
    assert r["pat_already_in_tb_retained"] is True
    assert r["closing"] == 800.0
    assert r["brought_forward"] == 600.0
    bs = build_balance_sheet_format1(n, {"profit_after_tax": pat})
    assert extract_total_equity(bs) == 800.0
    assert apply_format1_balance_sheet_suspense(bs) is None


def test_qbo_2025_sample_no_format1_suspense_when_tb_balanced():
    """Regression: balanced QBO-style TB must not emit format-1 suspense (equity netting)."""
    path = _ROOT / "output" / "QBO_2025.json"
    if not path.is_file():
        pytest.skip("output/QBO_2025.json not present")
    with path.open(encoding="utf-8") as f:
        rows = [r for r in json.load(f)["trial_balance"] if not r.get("synthetic")]
    from reporting import build_pnl

    pnl_rows, bs_rows = split_rows(rows)
    bs_g = normalize_for_reporting(group_balance_sheet_rows(bs_rows))
    pnl_g = normalize_for_reporting(group_rows(pnl_rows))
    pnl = build_pnl(pnl_g)
    bs = build_balance_sheet_format1(bs_g, pnl)
    assert apply_format1_balance_sheet_suspense(bs) is None
    assert RE_FORMAT1_SUSPENSE_ACCOUNT not in (bs.get("K. Capital and reserves") or {})


def test_trial_balance_export_payload_includes_balance_sheet_suspense():
    rows = [{"name": "X", "balance": 0.0, "classification_type": "deterministic"}]
    sp = {"amount": 42.5, "line_key": RE_FORMAT1_SUSPENSE_ACCOUNT}
    payload = trial_balance_export_payload(
        rows, EMPTY_METADATA, balance_sheet_suspense=sp
    )
    assert payload["balance_sheet_suspense"] == sp
    assert len(payload["trial_balance"]) == 2
    synth = payload["trial_balance"][1]
    assert synth["classification_type"] == "synthetic"
    assert synth["synthetic"] is True
    assert synth.get("suspense") is True
    assert synth["balance"] == 42.5


if __name__ == "__main__":
    test_normalize_positive_revenue_liabilities_and_pnl_math()
    test_trial_balance_export_payload_strips_state_and_summary()
    test_trial_balance_export_payload_includes_retained_earnings()
    test_build_retained_earnings_rollup_adds_pat()
    test_format1_iv_retained_breakdown_and_equity_total()
    test_build_retained_earnings_rollup_without_pnl()
    test_contra_accumulated_depreciation_nets_fixed_assets()
    test_bad_debt_provision_reclassified_to_debtors_nets_receivables()
    test_apply_format1_balance_sheet_suspense_closes_gap()
    test_trial_balance_export_payload_includes_balance_sheet_suspense()
    print("ok")
