"""
PDF financial report (ReportLab platypus).
Presentation only: UK-style hierarchy, rules, alignment, metadata.
"""
from __future__ import annotations

import datetime
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from reporting_utils import (
    RE_FORMAT1_RETAINED_BROUGHT_FORWARD,
    RE_FORMAT1_RETAINED_CLOSING,
    RE_FORMAT1_RETAINED_PL_FOR_YEAR,
    RE_FORMAT1_SUSPENSE_ACCOUNT,
    format1_retained_iv_closing,
)

# Schema keys that never have source trial-balance lines (presentation subtotals only).
_PNL_SCHEMA_COMPUTED_ONLY_KEYS = frozenset(
    {
        "gross_profit",
        "operating_profit",
        "profit_before_tax",
        "profit_after_tax",
        "retained_profit",
    }
)

# --- Balance sheet: format1 keys → grouped buckets (unchanged mapping) ---

_FIXED_SUB = {
    "I. Intangible assets": "intangible_assets",
    "II. Tangible assets": "tangible_assets",
    "III. Investments": "investments",
}

_CURRENT_SUB = {
    "I. Stocks": "stocks",
    "II. Debtors": "debtors",
    "III. Investments": "investments",
    "IV. Cash at bank and in hand": "cash",
    "V. Other current assets": "other",
}

_EQUITY_SUB = {
    "I. Share capital": "share_capital",
    "II. Share premium account": "share_premium",
    "III. Reserves": "reserves",
    "IV. Retained earnings": "retained_earnings",
}

_FLAT_BS_CATEGORY = {
    "D. Prepayments and accrued income": "prepayments_accrued_income",
    "E. Creditors: amounts falling due within one year": "current_liabilities",
    "H. Creditors: amounts falling due after more than one year": "noncurrent_liabilities",
    "I. Provisions for liabilities": "provisions",
    "J. Accruals and deferred income": "accruals_deferred_income",
}

_BS_COMPUTED_ONLY = frozenset(
    {
        "F. Net current assets (liabilities)",
        "G. Total assets less current liabilities",
    }
)

# Format-1 P&L heading → ``group_rows`` / ``pnl_grouped`` top-level category (detail lines).
_PNL_FORMAT1_TO_GROUPED_CATEGORY = {
    "Turnover": "revenue",
    "Cost of sales": "cost_of_sales",
    "Administrative expenses": "administrative_expenses",
    "Distribution costs": "distribution_costs",
    "Other operating income": "other_operating_income",
    "Pension costs": "pension_costs",
    "Interest": "interest",
    "Tax": "tax",
    "Dividends": "dividends",
}

# Thick rule + extra space before row
_BS_THICK_LABELS = frozenset(
    {
        "net current assets (liabilities)",
        "total assets less current liabilities",
    }
)

_PNL_THICK_LABELS = frozenset(
    {
        "operating profit",
        "profit after tax",
    }
)

# Thin rule above (subtotals / section lines)
_PNL_THIN_SUBTOTAL_LABELS = frozenset(
    {
        "turnover",
        "cost of sales",
        "gross profit",
        "administrative expenses",
        "distribution costs",
        "other operating income",
        "pension costs",
        "profit before tax",
    }
)  # thin rule above; bold row

# P&L lines with no TB detail: computed subtotals (always shown when the row exists in format1).
_PNL_ALWAYS_SHOW_LABELS = frozenset(
    {
        "gross profit",
        "operating profit",
        "profit before tax",
        "profit after tax",
    }
)

_BS_FLAT_ALWAYS_SHOW_KEYS = frozenset(
    {
        "F. Net current assets (liabilities)",
        "G. Total assets less current liabilities",
    }
)

_ROMAN_PREFIX = re.compile(r"^[IVXLCDM]+\.\s+")
_LETTER_PREFIX = re.compile(r"^[A-Z]\.\s+")

# Indentation (points): level 0–3
_INDENT = {0: 0, 1: 0, 2: 22, 3: 44}


def format_currency(value) -> str:
    """Thousands separator, 2 dp; negatives in parentheses."""
    if value is None:
        return "—"
    try:
        n = float(value)
    except (TypeError, ValueError):
        return str(value)
    if n < 0:
        return f"({abs(n):,.2f})"
    return f"{n:,.2f}"


def pretty_line_label(text: str) -> str:
    s = (text or "").strip()
    s = _LETTER_PREFIX.sub("", s)
    s = _ROMAN_PREFIX.sub("", s)
    return s.strip()


def _row_reporting_balance(row: dict) -> float:
    if "reporting_balance" in row:
        return float(row["reporting_balance"])
    return float(row.get("balance", 0))


def _is_zero_display(val) -> bool:
    """Presentation-only zero check (matches monetary rounding)."""
    try:
        return round(float(val), 2) == 0.0
    except (TypeError, ValueError):
        return True


def _all_detail_rows(rows: list | None) -> list:
    """All classified account rows for PDF detail (include zero reporting_balance)."""
    if not rows:
        return []
    return _sorted_account_rows(rows)


def _sorted_account_rows(rows: list) -> list:
    return sorted(rows, key=lambda r: (r.get("name") or "").lower())


def _account_label_for_row(row: dict) -> str:
    name = str(row.get("name") or "").strip()
    if row.get("is_contra_account"):
        return f"Less: {name}"
    return name


def _rows_for_sub(grouped: dict, cat: str, sub: str) -> list:
    return list((grouped.get(cat) or {}).get(sub) or [])


def _rows_for_category(grouped: dict, cat: str) -> list:
    out = []
    subs = grouped.get(cat) or {}
    for sub in sorted(subs.keys()):
        out.extend(subs[sub])
    return out


def _bs_nested_bucket(parent_key: str, child_key: str):
    if parent_key == "B. Fixed assets":
        sub = _FIXED_SUB.get(child_key)
        return ("fixed_assets", sub) if sub else (None, None)
    if parent_key == "C. Current assets":
        sub = _CURRENT_SUB.get(child_key)
        return ("current_assets", sub) if sub else (None, None)
    if parent_key == "K. Capital and reserves":
        sub = _EQUITY_SUB.get(child_key)
        return ("equity", sub) if sub else (None, None)
    return (None, None)


def _col_widths():
    w = letter[0] - 2 * inch
    return [w * 0.66, w * 0.34]


def _build_styles():
    base = getSampleStyleSheet()
    font = "Helvetica"
    font_bold = "Helvetica-Bold"

    def lvl_style(name: str, size: float, bold: bool, indent_pt: float, lead: float, space_after: float):
        return ParagraphStyle(
            name,
            parent=base["Normal"],
            fontName=font_bold if bold else font,
            fontSize=size,
            leading=lead,
            leftIndent=indent_pt,
            alignment=TA_LEFT,
            spaceAfter=space_after,
            spaceBefore=0,
        )

    # Metadata (company first, then title — UK-style header)
    meta_company = ParagraphStyle(
        "MetaCo",
        parent=base["Normal"],
        fontName=font_bold,
        fontSize=14,
        leading=18,
        spaceAfter=8,
        alignment=TA_LEFT,
    )
    meta_title = ParagraphStyle(
        "MetaTitle",
        parent=base["Normal"],
        fontName=font_bold,
        fontSize=12,
        leading=15,
        spaceAfter=6,
        alignment=TA_LEFT,
    )
    meta_line = ParagraphStyle(
        "MetaLine",
        parent=base["Normal"],
        fontName=font,
        fontSize=10.5,
        leading=13,
        spaceAfter=4,
        alignment=TA_LEFT,
    )
    meta_gen = ParagraphStyle(
        "MetaGen",
        parent=base["Normal"],
        fontName=font,
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#555555"),
        spaceAfter=0,
        alignment=TA_LEFT,
    )

    # Major section (BALANCE SHEET / PROFIT & LOSS)
    section_major = ParagraphStyle(
        "SecMajor",
        parent=base["Normal"],
        fontName=font_bold,
        fontSize=17,
        leading=21,
        spaceBefore=22,
        spaceAfter=14,
        alignment=TA_LEFT,
    )

    # Level 1: group (Fixed assets)
    g1 = lvl_style("L1Group", 13.5, True, _INDENT[1], 17, 6)
    # Level 2: subcategory (Intangible assets) — medium emphasis
    g2 = lvl_style("L2Sub", 11.5, True, _INDENT[2], 14, 4)
    # Level 3: line items
    g3 = lvl_style("L3Line", 10, False, _INDENT[3], 13, 3)

    # Flat BS/P&L body rows (level 1 indent for statement lines without group header)
    body_flat = lvl_style("BodyFlat", 10, False, _INDENT[1], 13, 4)
    body_flat_bold = lvl_style("BodyFlatBd", 10, True, _INDENT[1], 13, 4)

    amt = ParagraphStyle(
        "Amt",
        parent=base["Normal"],
        fontName=font,
        fontSize=10,
        leading=13,
        alignment=TA_RIGHT,
    )
    amt_bold = ParagraphStyle(
        "AmtBd",
        parent=amt,
        fontName=font_bold,
    )
    # Format-1 suspense line (temporary A vs L+E balancing) — PDF emphasis only
    g2_suspense = ParagraphStyle(
        "L2Suspense",
        parent=base["Normal"],
        fontName=font_bold,
        fontSize=11.5,
        leading=14,
        leftIndent=_INDENT[2],
        textColor=colors.HexColor("#b00020"),
        spaceAfter=2,
        spaceBefore=0,
        alignment=TA_LEFT,
    )
    amt_bold_suspense = ParagraphStyle(
        "AmtBdSuspense",
        parent=amt_bold,
        textColor=colors.HexColor("#b00020"),
    )
    suspense_note = ParagraphStyle(
        "SuspenseNote",
        parent=base["Normal"],
        fontName=font,
        fontSize=9,
        leading=12,
        leftIndent=_INDENT[2],
        textColor=colors.HexColor("#444444"),
        spaceAfter=10,
        alignment=TA_LEFT,
    )
    suspense_review_banner = ParagraphStyle(
        "SuspenseReviewBanner",
        parent=base["Normal"],
        fontName=font_bold,
        fontSize=9,
        leading=12,
        leftIndent=_INDENT[2],
        textColor=colors.HexColor("#8b0000"),
        spaceAfter=3,
        alignment=TA_LEFT,
    )
    suspense_sheet_banner = ParagraphStyle(
        "SuspenseSheetBanner",
        parent=base["Normal"],
        fontName=font,
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#1a1a1a"),
        spaceAfter=0,
        alignment=TA_LEFT,
    )

    return {
        "meta_company": meta_company,
        "meta_title": meta_title,
        "meta_line": meta_line,
        "meta_gen": meta_gen,
        "section_major": section_major,
        "g1": g1,
        "g2": g2,
        "g3": g3,
        "body_flat": body_flat,
        "body_flat_bold": body_flat_bold,
        "amt": amt,
        "amt_bold": amt_bold,
        "g2_suspense": g2_suspense,
        "amt_bold_suspense": amt_bold_suspense,
        "suspense_note": suspense_note,
        "suspense_review_banner": suspense_review_banner,
        "suspense_sheet_banner": suspense_sheet_banner,
    }


def _rule_line(thick: bool = False) -> Table:
    cw = sum(_col_widths())
    w = 2.0 if thick else 0.5
    c = colors.HexColor("#333333") if thick else colors.HexColor("#bbbbbb")
    return Table(
        [[""]],
        colWidths=[cw],
        style=TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, -1), w, c),
                ("TOPPADDING", (0, 0), (-1, -1), 3 if thick else 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3 if thick else 2),
            ]
        ),
    )


def _format1_suspense_amount_row(styles: dict, label_xml: str, amount_str: str) -> Table:
    """Bold amount row for format-1 suspense line: red text + light border/shade."""
    cw = _col_widths()
    lbl_st = styles["g2_suspense"]
    amt_st = styles["amt_bold_suspense"]
    data = [[Paragraph(label_xml, lbl_st), Paragraph(escape(amount_str), amt_st)]]
    return Table(
        data,
        colWidths=cw,
        style=TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff4f4")),
                ("BOX", (0, 0), (-1, -1), 0.85, colors.HexColor("#d08080")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        ),
    )


def _append_suspense_line_footnotes(story, styles) -> None:
    """Explanatory text after the suspense amount (pending human review)."""
    story.append(Spacer(1, 0.05 * inch))
    story.append(
        Paragraph(
            "<b>Pending human review</b> &mdash; suspense / balancing line",
            styles["suspense_review_banner"],
        )
    )
    story.append(
        Paragraph(
            "This is a <b>temporary adjustment</b> because Total Assets did not match "
            "Liabilities plus Equity in the format-1 balance sheet. "
            "It will be cleared or reclassified after review.",
            styles["suspense_note"],
        )
    )


def _format1_nonzero_suspense_amount(bs_format1: dict) -> float | None:
    """Return suspense amount if present and non-zero; else None."""
    cap = bs_format1.get("K. Capital and reserves")
    if not isinstance(cap, dict):
        return None
    raw = cap.get(RE_FORMAT1_SUSPENSE_ACCOUNT)
    if raw is None:
        return None
    try:
        v = round(float(raw), 2)
    except (TypeError, ValueError):
        return None
    if abs(v) < 0.005:
        return None
    return v


def _append_balance_sheet_suspense_banner_if_needed(
    story, styles, bs_format1: dict
) -> None:
    """Prominent notice at top of balance sheet when a suspense line is present."""
    if _format1_nonzero_suspense_amount(bs_format1) is None:
        return
    cw = sum(_col_widths())
    txt = (
        "<b>Suspense adjustment on this statement</b> &mdash; a "
        "<font color=\"#8b0000\">temporary suspense line</font> appears below under "
        "<i>Capital and reserves</i>. It is <b>not</b> from the source trial balance; "
        "it balances format-1 totals pending human review."
    )
    cell = Paragraph(txt, styles["suspense_sheet_banner"])
    banner = Table(
        [[cell]],
        colWidths=[cw],
        style=TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ffe8e8")),
                ("BOX", (0, 0), (-1, -1), 0.85, colors.HexColor("#c06060")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        ),
    )
    story.append(banner)
    story.append(Spacer(1, 0.12 * inch))


def _amount_row(label_style, label_xml: str, amount_str: str, styles: dict, bold_amt: bool = False) -> Table:
    cw = _col_widths()
    ast = styles["amt_bold"] if bold_amt else styles["amt"]
    data = [[Paragraph(label_xml, label_style), Paragraph(escape(amount_str), ast)]]
    return Table(
        data,
        colWidths=cw,
        style=TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        ),
    )


def _lbl_bold_xml(plain: str) -> str:
    return f"<b>{escape(plain)}</b>"


def _emit_detail_lines(story, styles, rows: list) -> None:
    for row in _all_detail_rows(rows):
        label = _account_label_for_row(row)
        rb = _row_reporting_balance(row)
        story.append(
            _amount_row(
                styles["g3"],
                escape(label),
                format_currency(rb),
                styles,
            )
        )


def _emit_bs_subcategory_with_total(
    story,
    styles,
    sk: str,
    ck: str,
    child_val,
    grouped: dict,
    bs_format1: dict | None,
) -> None:
    """Subcategory line: header + detail + Total (source TB lines always listed when present)."""
    cat, sub = _bs_nested_bucket(sk, ck)
    if (
        cat == "equity"
        and sub == "retained_earnings"
        and bs_format1
        and isinstance(bs_format1.get("K. Capital and reserves"), dict)
    ):
        cap = bs_format1["K. Capital and reserves"]
        if "IV. Retained earnings" in cap:
            child_val = format1_retained_iv_closing(cap["IV. Retained earnings"])
    pl_sub = pretty_line_label(ck)
    is_suspense = str(ck).strip() == RE_FORMAT1_SUSPENSE_ACCOUNT
    amt_s = format_currency(child_val)
    rows = _rows_for_sub(grouped, cat, sub) if cat and sub else []
    detail = _all_detail_rows(rows)

    force_other_breakdown = (
        cat == "current_assets" and sub == "other" and bool(detail)
    )
    show_breakdown = (bool(detail) and not is_suspense) or force_other_breakdown

    story.append(_rule_line(thick=False))

    if show_breakdown:
        story.append(
            _amount_row(
                styles["g2"],
                _lbl_bold_xml(pl_sub),
                "\u2014",
                styles,
                bold_amt=False,
            )
        )
        _emit_detail_lines(story, styles, detail)
        story.append(
            _amount_row(
                styles["g2"],
                _lbl_bold_xml(f"Total {pl_sub}"),
                amt_s,
                styles,
                bold_amt=True,
            )
        )
        return

    if is_suspense:
        story.append(
            _format1_suspense_amount_row(
                styles,
                _lbl_bold_xml(pl_sub),
                amt_s,
            )
        )
        _append_suspense_line_footnotes(story, styles)
    else:
        story.append(
            _amount_row(
                styles["g2"],
                _lbl_bold_xml(pl_sub),
                amt_s,
                styles,
                bold_amt=True,
            )
        )
    if detail and not is_suspense:
        _emit_detail_lines(story, styles, detail)


def _is_retained_earnings_iv_block(section_key: str, child_key: str, child_val) -> bool:
    if str(section_key) != "K. Capital and reserves" or str(child_key) != "IV. Retained earnings":
        return False
    if not isinstance(child_val, dict):
        return False
    return (
        RE_FORMAT1_RETAINED_BROUGHT_FORWARD in child_val
        and RE_FORMAT1_RETAINED_PL_FOR_YEAR in child_val
        and RE_FORMAT1_RETAINED_CLOSING in child_val
    )


def _emit_retained_earnings_movement(story, styles, iv_dict: dict) -> None:
    """Movement lines + bold closing (format-1 IV breakdown; amounts not recomputed)."""
    story.append(_rule_line(thick=False))
    for label_key in (
        RE_FORMAT1_RETAINED_BROUGHT_FORWARD,
        RE_FORMAT1_RETAINED_PL_FOR_YEAR,
    ):
        v = iv_dict.get(label_key)
        pl = pretty_line_label(str(label_key))
        story.append(
            _amount_row(
                styles["g3"],
                escape(pl),
                format_currency(v),
                styles,
                bold_amt=False,
            )
        )
    story.append(_rule_line(thick=True))
    closing_v = iv_dict.get(RE_FORMAT1_RETAINED_CLOSING)
    pl_close = pretty_line_label(str(RE_FORMAT1_RETAINED_CLOSING))
    story.append(
        _amount_row(
            styles["g2"],
            _lbl_bold_xml(pl_close),
            format_currency(closing_v),
            styles,
            bold_amt=True,
        )
    )


def _nested_format_subtree_visible(node) -> bool:
    """True if any leaf amount in a format1 nested dict is non-zero (PDF visibility)."""
    if not isinstance(node, dict):
        return False
    for val in node.values():
        if isinstance(val, dict):
            if _nested_format_subtree_visible(val):
                return True
        elif not _is_zero_display(val):
            return True
    return False


def _walk_nested_bs(node, story, styles):
    if not isinstance(node, dict):
        return
    for key, val in node.items():
        pl = pretty_line_label(str(key))
        if isinstance(val, dict):
            if not _nested_format_subtree_visible(val):
                continue
            story.append(Paragraph(_lbl_bold_xml(pl), styles["g2"]))
            _walk_nested_bs(val, story, styles)
        else:
            if _is_zero_display(val):
                continue
            story.append(
                _amount_row(
                    styles["g2"],
                    _lbl_bold_xml(pl),
                    format_currency(val),
                    styles,
                    bold_amt=True,
                )
            )


def _append_metadata_header(story, styles, metadata: dict | None) -> None:
    md = metadata or {}
    company = md.get("company_name") or "—"
    period = md.get("period") or md.get("report_date") or "—"
    today = datetime.date.today().strftime("%d %B %Y")

    story.append(Paragraph(escape(str(company)), styles["meta_company"]))
    story.append(Paragraph("<b>Financial Report</b>", styles["meta_title"]))
    story.append(Paragraph(escape(str(period)), styles["meta_line"]))
    story.append(Spacer(1, 0.04 * inch))
    story.append(
        Paragraph(
            f"<i>Generated: {escape(today)}</i>",
            styles["meta_gen"],
        )
    )
    story.append(Spacer(1, 0.26 * inch))


def _bs_flat_is_thick(sk: str) -> bool:
    return pretty_line_label(sk).lower() in _BS_THICK_LABELS


def _pnl_line_kind(lk: str) -> str:
    """Return 'thick', 'thin', or 'plain'."""
    k = lk.strip().lower()
    if k in _PNL_THICK_LABELS:
        return "thick"
    if k in _PNL_THIN_SUBTOTAL_LABELS:
        return "thin"
    return "plain"


def _should_show_bs_scalar_subcategory(
    section_key: str, child_key: str, child_val, grouped: dict
) -> bool:
    """PDF visibility for a BS subcategory row plus its account detail."""
    sk = str(section_key)
    ck = str(child_key)
    cat, sub = _bs_nested_bucket(sk, ck)
    amt_f = float(child_val) if child_val is not None else 0.0
    rows = _rows_for_sub(grouped, cat, sub) if cat and sub else []
    if rows:
        return True
    return not _is_zero_display(amt_f)


def _visible_bs_dict_children(section_val: dict, section_key: str, grouped: dict) -> list:
    """(child_key, child_val) pairs to render for B/C/K-style sections after zero filtering."""
    out = []
    for child_key, child_val in section_val.items():
        ck = str(child_key)
        if isinstance(child_val, dict):
            if _nested_format_subtree_visible(child_val):
                out.append((ck, child_val))
        elif _should_show_bs_scalar_subcategory(section_key, ck, child_val, grouped):
            out.append((ck, child_val))
    return out


def _should_show_bs_flat_line(sk: str, section_val, grouped: dict) -> bool:
    """Flat BS lines: show when any source account maps here, or when the line is non-zero."""
    if sk in _BS_FLAT_ALWAYS_SHOW_KEYS:
        return True
    cat = _FLAT_BS_CATEGORY.get(sk)
    if cat and _rows_for_category(grouped, cat):
        return True
    return not _is_zero_display(section_val)


def _should_show_pnl_line(
    lk: str,
    line_amt: float,
    pnl_grouped: dict | None,
    format1_key: str,
) -> bool:
    k = lk.strip().lower()
    if k in _PNL_ALWAYS_SHOW_LABELS:
        return True
    cat = _PNL_FORMAT1_TO_GROUPED_CATEGORY.get(format1_key)
    if cat and _rows_for_category(pnl_grouped or {}, cat):
        return True
    return not _is_zero_display(line_amt)


def _append_balance_sheet(story, styles, bs_format1: dict, bs_grouped: dict | None) -> None:
    story.append(Paragraph("BALANCE SHEET", styles["section_major"]))
    story.append(Spacer(1, 0.1 * inch))
    _append_balance_sheet_suspense_banner_if_needed(story, styles, bs_format1)

    if not bs_format1:
        story.append(Paragraph("<i>No balance sheet data.</i>", styles["body_flat"]))
        return

    grouped = bs_grouped if bs_grouped is not None else {}
    first_dict_section = True

    for section_key, section_val in bs_format1.items():
        sk = str(section_key)

        if isinstance(section_val, dict):
            visible_children = _visible_bs_dict_children(section_val, section_key, grouped)
            if not visible_children:
                continue
            if not first_dict_section:
                story.append(Spacer(1, 0.14 * inch))
            first_dict_section = False
            pl_cat = pretty_line_label(sk)
            story.append(Paragraph(_lbl_bold_xml(pl_cat), styles["g1"]))

            prev_sub = False
            for ck, child_val in visible_children:

                if isinstance(child_val, dict):
                    story.append(Spacer(1, 0.08 * inch))
                    story.append(
                        Paragraph(_lbl_bold_xml(pretty_line_label(ck)), styles["g2"])
                    )
                    if _is_retained_earnings_iv_block(sk, ck, child_val):
                        re_tb = _rows_for_sub(grouped, "equity", "retained_earnings")
                        if re_tb:
                            story.append(Spacer(1, 0.04 * inch))
                            _emit_detail_lines(story, styles, re_tb)
                        _emit_retained_earnings_movement(story, styles, child_val)
                    else:
                        _walk_nested_bs(child_val, story, styles)
                    prev_sub = True
                    continue

                if prev_sub:
                    story.append(Spacer(1, 0.06 * inch))
                prev_sub = True

                _emit_bs_subcategory_with_total(
                    story, styles, sk, ck, child_val, grouped, bs_format1
                )
            continue

        # Flat statement line
        if not _should_show_bs_flat_line(sk, section_val, grouped):
            continue

        pl = pretty_line_label(sk)
        thick = _bs_flat_is_thick(sk)
        cat_flat = _FLAT_BS_CATEGORY.get(sk)
        rows_flat = _rows_for_category(grouped, cat_flat) if cat_flat else []
        amt_s = format_currency(section_val)
        detail_flat = _all_detail_rows(rows_flat)
        use_flat_breakdown = bool(
            cat_flat
            and rows_flat
            and detail_flat
            and sk not in _BS_COMPUTED_ONLY
        )

        story.append(Spacer(1, 0.1 * inch))

        if use_flat_breakdown:
            if thick:
                story.append(Spacer(1, 0.12 * inch))
                story.append(_rule_line(thick=True))
            else:
                story.append(_rule_line(thick=False))
            story.append(
                _amount_row(
                    styles["body_flat_bold"],
                    _lbl_bold_xml(pl),
                    "\u2014",
                    styles,
                    bold_amt=False,
                )
            )
            _emit_detail_lines(story, styles, detail_flat)
            story.append(
                _amount_row(
                    styles["body_flat_bold"],
                    _lbl_bold_xml(f"Total {pl}"),
                    amt_s,
                    styles,
                    bold_amt=True,
                )
            )
            continue

        if thick:
            story.append(Spacer(1, 0.12 * inch))
            story.append(_rule_line(thick=True))
            story.append(
                _amount_row(
                    styles["body_flat_bold"],
                    _lbl_bold_xml(pl),
                    amt_s,
                    styles,
                    bold_amt=True,
                )
            )
        else:
            story.append(_rule_line(thick=False))
            story.append(
                _amount_row(
                    styles["body_flat_bold"],
                    _lbl_bold_xml(pl),
                    amt_s,
                    styles,
                    bold_amt=True,
                )
            )

        if sk in _BS_COMPUTED_ONLY:
            continue

        if cat_flat and rows_flat:
            _emit_detail_lines(story, styles, rows_flat)


def _append_profit_loss(
    story,
    styles,
    pl_format1: dict,
    pnl_grouped: dict | None,
) -> None:
    story.append(Spacer(1, 0.32 * inch))
    story.append(Paragraph("PROFIT &amp; LOSS", styles["section_major"]))
    story.append(Spacer(1, 0.12 * inch))

    if not pl_format1:
        story.append(Paragraph("<i>No profit &amp; loss data.</i>", styles["body_flat"]))
        return

    grouped = pnl_grouped if pnl_grouped is not None else {}

    prev_emitted = False
    for line_key, line_val in pl_format1.items():
        lk = str(line_key)
        try:
            line_amt = float(line_val)
        except (TypeError, ValueError):
            line_amt = 0.0

        if not _should_show_pnl_line(lk, line_amt, grouped, lk):
            continue

        pl = pretty_line_label(lk)
        amt_s = format_currency(line_val)

        kind = _pnl_line_kind(lk)
        cat = _PNL_FORMAT1_TO_GROUPED_CATEGORY.get(lk)
        rows = _rows_for_category(grouped, cat) if cat else []
        detail = _all_detail_rows(rows)
        use_breakdown = bool(cat and detail)

        if prev_emitted:
            story.append(Spacer(1, 0.06 * inch))
        prev_emitted = True

        if use_breakdown:
            if kind == "thick":
                story.append(Spacer(1, 0.1 * inch))
                story.append(_rule_line(thick=True))
            elif kind == "thin":
                story.append(_rule_line(thick=False))
            story.append(
                _amount_row(
                    styles["body_flat_bold"],
                    _lbl_bold_xml(pl),
                    "\u2014",
                    styles,
                    bold_amt=False,
                )
            )
            _emit_detail_lines(story, styles, detail)
            story.append(
                _amount_row(
                    styles["body_flat_bold"],
                    _lbl_bold_xml(f"Total {pl}"),
                    amt_s,
                    styles,
                    bold_amt=True,
                )
            )
            continue

        if kind == "thick":
            story.append(Spacer(1, 0.1 * inch))
            story.append(_rule_line(thick=True))
            story.append(
                _amount_row(
                    styles["body_flat_bold"],
                    _lbl_bold_xml(pl),
                    amt_s,
                    styles,
                    bold_amt=True,
                )
            )
        elif kind == "thin":
            story.append(_rule_line(thick=False))
            story.append(
                _amount_row(
                    styles["body_flat_bold"],
                    _lbl_bold_xml(pl),
                    amt_s,
                    styles,
                    bold_amt=True,
                )
            )
        else:
            story.append(
                _amount_row(
                    styles["body_flat"],
                    escape(pl),
                    amt_s,
                    styles,
                )
            )


def _record_pdf_row_labels(sink: list[str], rows: list | None) -> None:
    for row in _all_detail_rows(rows or []):
        sink.append(_account_label_for_row(row))


def _collect_labels_bs_subcategory(
    sk: str,
    ck: str,
    child_val,
    grouped: dict,
    bs_format1: dict | None,
    sink: list[str],
) -> None:
    """Record TB labels for one BS Roman/letter line; must stay aligned with ``_emit_bs_subcategory_with_total``."""
    cat, sub = _bs_nested_bucket(sk, ck)
    if (
        cat == "equity"
        and sub == "retained_earnings"
        and bs_format1
        and isinstance(bs_format1.get("K. Capital and reserves"), dict)
    ):
        cap = bs_format1["K. Capital and reserves"]
        if "IV. Retained earnings" in cap:
            child_val = format1_retained_iv_closing(cap["IV. Retained earnings"])
    is_suspense = str(ck).strip() == RE_FORMAT1_SUSPENSE_ACCOUNT
    rows = _rows_for_sub(grouped, cat, sub) if cat and sub else []
    detail = _all_detail_rows(rows)
    force_other_breakdown = (
        cat == "current_assets" and sub == "other" and bool(detail)
    )
    show_breakdown = (bool(detail) and not is_suspense) or force_other_breakdown

    if show_breakdown:
        _record_pdf_row_labels(sink, detail)
        return

    if is_suspense:
        return

    _record_pdf_row_labels(sink, detail)


def collect_pdf_emitted_tb_labels(
    bs_format1: dict | None,
    pl_format1: dict | None,
    bs_grouped: dict | None,
    pnl_grouped: dict | None,
) -> list[str]:
    """
    Simulate which source trial-balance account labels the PDF body would list
    (multiset: duplicate names appear once per emitted line).
    Keep in sync with ``_append_balance_sheet`` / ``_append_profit_loss``.
    """
    sink: list[str] = []
    grouped = bs_grouped if bs_grouped is not None else {}
    pg = pnl_grouped if pnl_grouped is not None else {}
    bs = bs_format1 if bs_format1 is not None else {}
    pl = pl_format1 if pl_format1 is not None else {}

    for section_key, section_val in bs.items():
        sk = str(section_key)
        if isinstance(section_val, dict):
            visible_children = _visible_bs_dict_children(section_val, section_key, grouped)
            for ck, child_val in visible_children:
                if isinstance(child_val, dict):
                    if _is_retained_earnings_iv_block(sk, ck, child_val):
                        _record_pdf_row_labels(
                            sink,
                            _rows_for_sub(grouped, "equity", "retained_earnings"),
                        )
                    continue
                _collect_labels_bs_subcategory(
                    sk, ck, child_val, grouped, bs_format1, sink
                )
            continue

        if not _should_show_bs_flat_line(sk, section_val, grouped):
            continue

        cat_flat = _FLAT_BS_CATEGORY.get(sk)
        rows_flat = _rows_for_category(grouped, cat_flat) if cat_flat else []
        detail_flat = _all_detail_rows(rows_flat)
        use_flat_breakdown = bool(
            cat_flat
            and rows_flat
            and detail_flat
            and sk not in _BS_COMPUTED_ONLY
        )

        if use_flat_breakdown:
            _record_pdf_row_labels(sink, detail_flat)
            continue

        if sk in _BS_COMPUTED_ONLY:
            continue

        if cat_flat and rows_flat:
            _record_pdf_row_labels(sink, rows_flat)

    for line_key, line_val in pl.items():
        lk = str(line_key)
        try:
            line_amt = float(line_val)
        except (TypeError, ValueError):
            line_amt = 0.0
        if not _should_show_pnl_line(lk, line_amt, pg, lk):
            continue
        cat = _PNL_FORMAT1_TO_GROUPED_CATEGORY.get(lk)
        rows = _rows_for_category(pg, cat) if cat else []
        detail = _all_detail_rows(rows)
        use_breakdown = bool(cat and detail)
        if use_breakdown:
            _record_pdf_row_labels(sink, detail)
            continue

    return sink


def validate_pdf_tb_source_coverage(
    rows: list,
    bs_grouped: dict | None,
    pnl_grouped: dict | None,
    bs_format1: dict | None,
    pl_format1: dict | None,
) -> list[str]:
    """
    Compare classified source trial-balance rows to labels simulated for the PDF.
    Excludes synthetic rows and schema-only computed headings (no TB accounts).
    """
    issues: list[str] = []
    bg = bs_grouped if bs_grouped is not None else {}
    pg = pnl_grouped if pnl_grouped is not None else {}

    expected: list[str] = []
    for g in (pg, bg):
        for subs in g.values():
            for lst in subs.values():
                for r in lst:
                    if r.get("synthetic"):
                        continue
                    if r.get("classification_type") == "synthetic":
                        continue
                    cat = (r.get("classification") or {}).get("category")
                    if cat in _PNL_SCHEMA_COMPUTED_ONLY_KEYS:
                        continue
                    expected.append(_account_label_for_row(r))

    emitted = collect_pdf_emitted_tb_labels(bs_format1, pl_format1, bg, pg)

    from collections import Counter

    exp_counts = Counter(expected)
    em_counts = Counter(emitted)
    for label, n in sorted(exp_counts.items()):
        if em_counts[label] < n:
            issues.append(
                f"PDF would omit source account line {label!r} "
                f"({n - em_counts[label]} of {n} not covered)"
            )
        elif em_counts[label] > n:
            issues.append(
                f"PDF duplicate label {label!r} (emitted {em_counts[label]}, expected {n})"
            )

    return issues


def generate_pdf(
    bs_format1,
    pl_format1,
    output_file,
    *,
    metadata=None,
    bs_grouped=None,
    pnl_grouped=None,
):
    """
    Write a financial PDF: metadata header, Balance Sheet, Profit & Loss.

    When ``bs_grouped`` / ``pnl_grouped`` are provided, every classified
    trial-balance account is listed under its section using ``reporting_balance``
    (including zero-balance lines). Subtotals may precede detail where a heading
    maps to a grouped category.
    """
    out = Path(output_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    styles = _build_styles()

    story = []
    _append_metadata_header(story, styles, metadata)
    _append_balance_sheet(
        story,
        styles,
        bs_format1 if bs_format1 is not None else {},
        bs_grouped,
    )
    _append_profit_loss(
        story,
        styles,
        pl_format1 if pl_format1 is not None else {},
        pnl_grouped,
    )

    doc = SimpleDocTemplate(
        str(out),
        pagesize=letter,
        rightMargin=inch,
        leftMargin=inch,
        topMargin=inch,
        bottomMargin=inch,
    )
    doc.build(story)
