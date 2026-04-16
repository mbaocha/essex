import json
import logging
import os
import re
from collections import Counter
from pathlib import Path

import fitz  # pip install pymupdf

from classification_overrides import normalize_account_key
from financial_schema import CLASSIFICATION_SCHEMA, classify_rows
from metadata import extract_metadata
from reporting import build_pnl, build_statements
from pdf_report import generate_pdf, validate_pdf_tb_source_coverage
from reporting_validation import (
    log_balance_sheet_balance_status,
    log_extended_balance_sheet_debug,
    log_reporting_warnings,
    validate_bs_net_current,
    validate_classification_completeness,
    validate_pnl_arithmetic,
)
from validation import (
    apply_format1_balance_sheet_suspense,
    log_statement_validation,
    validate_statements,
)
from reporting_utils import (
    build_balance_sheet_format1,
    build_pnl_format1,
    build_retained_earnings_rollup,
    group_balance_sheet_rows,
    group_rows,
    normalize_for_reporting,
    split_rows,
    trial_balance_export_payload,
)

_INPUT_DIR = Path(__file__).resolve().parent / "input"
_OUTPUT_DIR = Path(__file__).resolve().parent / "output"

DEBUG_QBO_PARSE = os.environ.get(
    "DEBUG_QBO_PARSE", "").strip() in ("1", "true", "yes")

_PIPELINE_LOG_CONFIGURED = False
_PIPELINE_LINE_LOGGER = logging.getLogger("essex.pipeline")

PIPELINE_VERBOSE = os.environ.get("PIPELINE_VERBOSE", "").strip().lower() in (
    "1",
    "true",
    "yes",
)


def _debug_zero_balances_for_named_accounts(rows: list) -> None:
    """
    Temporary debugging: set balance and raw_balance to 0 for account names listed in
    DEBUG_ZERO_BALANCE_ACCOUNTS (comma-separated env). Names use normalize_account_key
    (same as overrides.json). Does not remove rows.

    The initial trial-balance sum check has already passed; after zeroing, the TB
    may no longer sum to zero unless you add compensating entries elsewhere.
    """
    raw = os.environ.get("DEBUG_ZERO_BALANCE_ACCOUNTS", "").strip()
    if not raw:
        return
    targets = {normalize_account_key(x) for x in raw.split(",") if x.strip()}
    if not targets:
        return
    n = 0
    for r in rows:
        key = normalize_account_key(r.get("name") or "")
        if key in targets:
            r["balance"] = 0.0
            r["raw_balance"] = 0.0
            n += 1
    if n:
        print(
            f"\n[DEBUG_ZERO_BALANCE_ACCOUNTS] Zeroed {n} row(s); "
            f"targets={sorted(targets)!r}"
        )


def _configure_pipeline_file_logging() -> Path:
    """
    Append structured pipeline stages to output/pipeline.log, plus DEBUG from
    reporting_validation when PIPELINE_VERBOSE is enabled.
    """
    global _PIPELINE_LOG_CONFIGURED
    log_path = _OUTPUT_DIR / "pipeline.log"
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rv = logging.getLogger("reporting_validation")
    rv.setLevel(logging.DEBUG)
    pl = _PIPELINE_LINE_LOGGER
    pl.setLevel(logging.INFO)
    pl.propagate = False
    if not _PIPELINE_LOG_CONFIGURED:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        fh = logging.FileHandler(log_path, encoding="utf-8", mode="a")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        rv.addHandler(fh)
        fh_pl = logging.FileHandler(log_path, encoding="utf-8", mode="a")
        fh_pl.setLevel(logging.INFO)
        fh_pl.setFormatter(fmt)
        pl.addHandler(fh_pl)
        _PIPELINE_LOG_CONFIGURED = True
    return log_path


def _pipeline_line(msg: str) -> None:
    """Echo to stdout and append one INFO line to pipeline.log."""
    print(msg)
    _PIPELINE_LINE_LOGGER.info(msg)


def _count_grouped_accounts(grouped: dict) -> int:
    n = 0
    for subs in grouped.values():
        for lst in subs.values():
            n += len(lst)
    return n


def _classification_counts(rows: list) -> dict[str, int]:
    c = Counter((r.get("classification_type") or "unknown") for r in rows)
    return dict(sorted(c.items()))


def _init_row_state_parsed(rows):
    """Initialize pipeline state on each row immediately after parse."""
    for row in rows:
        row["state"] = {"current_stage": "parsed", "history": ["parsed"]}


def _state_append_unique(row, stage, current_stage=None):
    """
    Append a stage to history if not already present (no duplicate entries).
    Optionally set current_stage (defaults to ``stage`` when ``current_stage`` is omitted).
    """
    st = row.setdefault(
        "state", {"current_stage": "parsed", "history": ["parsed"]})
    hist = st["history"]
    if stage not in hist:
        hist.append(stage)
    if current_stage is not None:
        st["current_stage"] = current_stage
    else:
        st["current_stage"] = stage


def _state_after_classification(row):
    """Record deterministic vs LLM vs human classification (mutates row in place)."""
    ct = row.get("classification_type") or ""
    if ct == "deterministic":
        _state_append_unique(row, "classified_deterministic",
                             "classified_deterministic")
    elif ct == "human_override":
        _state_append_unique(row, "classified_human_override",
                             "classified_human_override")
    elif ct == "fallback":
        _state_append_unique(row, "classified_fallback", "classified_fallback")
    elif ct == "safeguard_revenue":
        _state_append_unique(
            row, "classified_safeguard_revenue", "classified_safeguard_revenue")
    elif ct == "llm":
        _state_append_unique(row, "classified_llm", "classified_llm")
    elif ct == "human":
        _state_append_unique(row, "classified_human", "classified_human")


def _apply_guardrail_state_if_any(rows):
    """If a row sets ``guardrail_applied`` (truthy), record the guardrail stage."""
    for row in rows:
        if row.get("guardrail_applied"):
            _state_append_unique(row, "guardrailed", "guardrailed")


# --- INGEST ---


def ingest(pdf_path):
    doc = fitz.open(str(pdf_path))
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def extract_text_lines(pdf_path):
    """Return full document text split into lines (same content as ``ingest``)."""
    return ingest(pdf_path).splitlines()


# --- PARSE ---


def detect_format(text):
    if "DEBIT" in text and "CREDIT" in text:
        return "qbo"
    return "xero"


def _parse_amount_line(s):
    """Parse a single-line currency amount; brackets → negative. None if not an amount."""
    if not s or not s.strip():
        return None
    s = s.strip()
    bracket_neg = "(" in s and ")" in s
    t = re.sub(r"[^\d,.-]", "", s.replace("(", "").replace(")", ""))
    if not re.fullmatch(r"-?[\d,]+\.\d{2}", t):
        return None
    v = float(t.replace(",", ""))
    if bracket_neg:
        v = -abs(v)
    return v


def _qbo_skip_name_line(line):
    if not line:
        return True
    u = line.upper()
    if u in ("DEBIT", "CREDIT"):
        return True
    if "TOTAL" in u:
        return True
    if "TRIAL BALANCE" in u:
        return True
    if re.fullmatch(r"\d+/\d+", line):
        return True
    if _parse_amount_line(line) is not None and not re.search(r"[A-Za-z]", line):
        return True
    return False


def _cluster_words_into_lines(words, y_tol=4.0):
    """Group PDF words into reading-order lines (sorted by y, then x)."""
    norm = []
    for w in words:
        if len(w) < 5:
            continue
        x0, y0, x1, y1, t = float(w[0]), float(w[1]), float(
            w[2]), float(w[3]), str(w[4]).strip()
        if t:
            norm.append((x0, y0, x1, y1, t))
    if not norm:
        return []
    norm.sort(key=lambda z: (z[1], z[0]))
    lines = []
    cur = []
    cur_y = None
    for w in norm:
        y0 = w[1]
        if not cur:
            cur = [w]
            cur_y = y0
            continue
        if abs(y0 - cur_y) <= y_tol:
            cur.append(w)
            cur_y = sum(x[1] for x in cur) / len(cur)
        else:
            lines.append(sorted(cur, key=lambda z: z[0]))
            cur = [w]
            cur_y = y0
    if cur:
        lines.append(sorted(cur, key=lambda z: z[0]))
    return lines


def _header_debit_credit_x(line_words):
    """Return (debit_x_center, credit_x_center) from a header line, or (None, None)."""
    debit_x = None
    credit_x = None
    for x0, y0, x1, y1, t in line_words:
        u = re.sub(r"\s+", " ", t.upper()).strip()
        cx = (x0 + x1) / 2
        if u == "DEBIT" or u.startswith("DEBIT"):
            debit_x = cx
        if u == "CREDIT" or u.startswith("CREDIT"):
            credit_x = cx
    if debit_x is None or credit_x is None:
        return None, None
    return debit_x, credit_x


def _assign_amount_to_column(cx, debit_x, credit_x):
    """Return 'debit', 'credit', or None based on horizontal position."""
    if debit_x is None or credit_x is None:
        return None
    dist_d = abs(cx - debit_x)
    dist_c = abs(cx - credit_x)
    if dist_d < dist_c:
        return "debit"
    if dist_c < dist_d:
        return "credit"
    return "debit"


def _parse_qbo_from_words(words):
    """
    Build trial balance rows from PyMuPDF word boxes using DEBIT/CREDIT column anchors.
    Signed balance = debit - credit per account line.
    """
    lines = _cluster_words_into_lines(words)
    debit_x = credit_x = None
    header_seen = False
    rows = []

    for line_words in lines:
        lt = " ".join(w[4] for w in line_words).upper()
        if "TRIAL BALANCE" in lt:
            continue
        dx, cx = _header_debit_credit_x(line_words)
        if dx is not None and cx is not None:
            if debit_x is None:
                debit_x, credit_x = dx, cx
            header_seen = True
            continue
        if not header_seen or debit_x is None:
            continue
        if "TOTAL" in lt and _parse_amount_line(line_words[-1][4]) is not None:
            continue

        debit_sum = 0.0
        credit_sum = 0.0
        name_parts = []
        for x0, y0, x1, y1, t in line_words:
            u = t.strip()
            if not u:
                continue
            u_up = u.upper()
            if u_up in ("DEBIT", "CREDIT"):
                continue
            val = _parse_amount_line(u)
            if val is not None:
                col = _assign_amount_to_column(
                    (x0 + x1) / 2, debit_x, credit_x)
                if col == "debit":
                    debit_sum += val
                elif col == "credit":
                    credit_sum += val
                continue
            name_parts.append(u)

        name = " ".join(name_parts).strip()
        if not name or len(name) < 2:
            continue
        if _qbo_skip_name_line(name):
            continue

        balance = debit_sum - credit_sum
        if abs(debit_sum) < 1e-9 and abs(credit_sum) < 1e-9:
            continue
        row = {
            "code": None,
            "name": name,
            "debit": debit_sum,
            "credit": credit_sum,
            "balance": balance,
            "raw_balance": balance,
        }
        rows.append(row)
        if DEBUG_QBO_PARSE:
            print(
                f"  QBO row: {name!r} debit={debit_sum} credit={credit_sum} bal={balance}")

    return rows


def _parse_qbo_text_fallback(lines):
    """
    Fallback when word geometry fails: tab- or multi-space-separated name + debit + credit
    on one line, or name + up to two amount-only following lines (debit then credit).
    """
    rows = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        if _qbo_skip_name_line(line):
            i += 1
            continue

        parts = [p.strip() for p in re.split(r"\t", line) if p.strip()]
        if len(parts) >= 2:
            amts = []
            name_parts = []
            for p in parts:
                pv = _parse_amount_line(p)
                if pv is not None:
                    amts.append(pv)
                else:
                    name_parts.append(p)
            if len(amts) == 2 and name_parts:
                debit, credit = amts[0], amts[1]
                name = " ".join(name_parts).strip()
                balance = debit - credit
                rows.append(
                    {
                        "code": None,
                        "name": name,
                        "debit": debit,
                        "credit": credit,
                        "balance": balance,
                        "raw_balance": balance,
                    }
                )
                if DEBUG_QBO_PARSE:
                    print(
                        f"  QBO fb(tab): {name!r} d={debit} c={credit} bal={balance}")
                i += 1
                continue
            if len(amts) == 1 and name_parts:
                name = " ".join(name_parts).strip()
                debit, credit = amts[0], 0.0
                balance = debit - credit
                rows.append(
                    {
                        "code": None,
                        "name": name,
                        "debit": debit,
                        "credit": credit,
                        "balance": balance,
                        "raw_balance": balance,
                    }
                )
                if DEBUG_QBO_PARSE:
                    print(
                        f"  QBO fb(tab1): {name!r} d={debit} c={credit} bal={balance}")
                i += 1
                continue

        parts = [p.strip()
                 for p in re.split(r"\s{2,}", line.strip()) if p.strip()]
        if len(parts) >= 3:
            v1, v2 = _parse_amount_line(
                parts[-2]), _parse_amount_line(parts[-1])
            if v1 is not None and v2 is not None:
                name = " ".join(parts[:-2]).strip()
                if name and not _qbo_skip_name_line(name):
                    debit, credit = v1, v2
                    balance = debit - credit
                    rows.append(
                        {
                            "code": None,
                            "name": name,
                            "debit": debit,
                            "credit": credit,
                            "balance": balance,
                            "raw_balance": balance,
                        }
                    )
                    if DEBUG_QBO_PARSE:
                        print(
                            f"  QBO fb(sp): {name!r} d={debit} c={credit} bal={balance}")
                    i += 1
                    continue

        name = line
        if i + 1 >= n:
            i += 1
            continue
        a1 = _parse_amount_line(lines[i + 1])
        if a1 is None:
            i += 1
            continue
        if i + 2 < n:
            ln1, ln2 = lines[i + 1], lines[i + 2]
            a2 = _parse_amount_line(ln2)
            if (
                a2 is not None
                and _parse_amount_line(ln1) is not None
                and not re.search(r"[A-Za-z]", ln1)
                and not re.search(r"[A-Za-z]", ln2)
            ):
                debit, credit = a1, a2
                balance = debit - credit
                rows.append(
                    {
                        "code": None,
                        "name": name,
                        "debit": debit,
                        "credit": credit,
                        "balance": balance,
                        "raw_balance": balance,
                    }
                )
                if DEBUG_QBO_PARSE:
                    print(
                        f"  QBO fb(2ln): {name!r} d={debit} c={credit} bal={balance}")
                i += 3
                continue

        debit, credit = a1, 0.0
        balance = debit - credit
        rows.append(
            {
                "code": None,
                "name": name,
                "debit": debit,
                "credit": credit,
                "balance": balance,
                "raw_balance": balance,
            }
        )
        if DEBUG_QBO_PARSE:
            print(
                f"  QBO fb(1ln): {name!r} d={debit} c={credit} bal={balance}")
        i += 2

    return rows


def parse_qbo(pdf_path):
    """Parse QuickBooks trial balance: signed balance = debit - credit from PDF layout."""
    doc = fitz.open(str(pdf_path))
    try:
        all_words = []
        text_chunks = []
        for page in doc:
            text_chunks.append(page.get_text())
            all_words.extend(page.get_text("words"))
        text = "".join(text_chunks)
        lines = [ln.strip() for ln in text.split("\n")]

        rows = _parse_qbo_from_words(all_words)
        if not rows:
            if DEBUG_QBO_PARSE:
                print("QBO: word-based parse returned 0 rows; using text fallback.")
            rows = _parse_qbo_text_fallback(lines)
    finally:
        doc.close()

    for r in rows:
        r["raw_balance"] = r["balance"]

    return rows


def parse_xero(text):
    rows = []
    lines = [ln.strip() for ln in text.split("\n")]

    for i in range(len(lines)):
        bal = _parse_amount_line(lines[i])
        if bal is None or i < 2:
            continue

        type_line = lines[i - 1]
        if not type_line:
            continue
        if type_line.upper() == "TOTAL":
            continue
        if "Trial Balance" in type_line:
            continue

        j = i - 2
        name_parts = []
        code = None
        while j >= 0:
            line = lines[j]
            if re.fullmatch(r"\d+", line):
                code = line
                break
            name_parts.insert(0, line)
            j -= 1

        if code is None:
            continue

        name = " ".join(name_parts).strip()
        if not name:
            continue

        rows.append({"code": code, "name": name,
                    "balance": bal, "raw_balance": bal})

    return rows


def parse(text, pdf_path):
    fmt = detect_format(text)
    if fmt == "qbo":
        rows = parse_qbo(pdf_path)
    else:
        rows = parse_xero(text)
    return rows, fmt


# --- VALIDATE ---


def validate(rows, *, log=print):
    total = sum(r.get("raw_balance", r["balance"]) for r in rows)

    log("\n[2] validate")
    log("--- VALIDATION (raw balances) ---")
    log(f"Total Balance: {total:.2f}")

    if abs(total) < 0.01:
        log("\u2705 Trial balance is correct (balanced)")
        return True
    log("\u274c Trial balance is NOT balanced")
    log("\u26a0\ufe0f Source data may be incomplete or partially parsed")
    return False


# --- OUTPUT ---


def save_to_json(
    rows,
    pdf_path,
    metadata: dict,
    retained_earnings: dict | None = None,
    balance_sheet_suspense: dict | None = None,
    *,
    log=print,
):
    """Write trial balance JSON: ``metadata``, optional ``retained_earnings`` rollup, optional format1 suspense summary, and ``trial_balance`` rows (no ``state``)."""
    out_path = _OUTPUT_DIR / Path(pdf_path).with_suffix(".json").name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = trial_balance_export_payload(
        rows,
        metadata,
        retained_earnings=retained_earnings,
        balance_sheet_suspense=balance_sheet_suspense,
    )
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    log(f"\nSaved trial balance to {out_path}")


# --- PIPELINE ---


def run_pipeline(pdf_path):
    log_path = _configure_pipeline_file_logging()
    pl = _pipeline_line

    pl(f"\nProcessing: {pdf_path}")
    pl(f"Pipeline log (append): {log_path}")

    lines = extract_text_lines(pdf_path)
    metadata = extract_metadata(lines)
    text = "\n".join(lines)

    rows, fmt = parse(text, pdf_path)
    _init_row_state_parsed(rows)
    tb_sum = sum(r["balance"] for r in rows)
    assert abs(tb_sum) < 0.01, (
        f"Trial balance must balance (sum of balances); sum={tb_sum:.6f}"
    )
    pl(
        f"[1] parse        | format={fmt.upper()} | rows={len(rows)} "
        f"| sum(balance)={tb_sum:.2f}"
    )

    validated_ok = validate(rows, log=pl)
    if validated_ok:
        for r in rows:
            _state_append_unique(r, "validated", "validated")

    classify_rows(rows, CLASSIFICATION_SCHEMA, output_path=None)
    for r in rows:
        _state_after_classification(r)

    _apply_guardrail_state_if_any(rows)

    cc = _classification_counts(rows)
    cc_bits = " ".join(f"{k}={v}" for k, v in cc.items())
    pl(f"[3] classify     | {cc_bits}")

    for r in rows:
        r["raw_balance"] = r["balance"]
    _debug_zero_balances_for_named_accounts(rows)
    for r in rows:
        _state_append_unique(r, "normalized", "finalized")
    tb_total = sum(r["balance"] for r in rows)
    pl(f"[4] normalize    | rows={len(rows)} | sum(balance)={tb_total:.2f}")

    pnl_rows, bs_rows = split_rows(rows)
    pnl_grouped = normalize_for_reporting(group_rows(pnl_rows))
    bs_grouped = normalize_for_reporting(group_balance_sheet_rows(bs_rows))

    if PIPELINE_VERBOSE:
        pl("\n--- P&L GROUPED (reporting-normalized balances) ---")
        pl(str(pnl_grouped))
        pl("\n--- BALANCE SHEET GROUPED (reporting-normalized balances) ---")
        pl(str(bs_grouped))

    pnl_totals = build_pnl(pnl_grouped)
    retained_earnings_rollup = build_retained_earnings_rollup(
        bs_grouped, pnl_totals)
    bs_format1 = build_balance_sheet_format1(bs_grouped, pnl_totals)
    suspense_payload = apply_format1_balance_sheet_suspense(bs_format1)
    pnl_format1 = build_pnl_format1(pnl_totals)

    n_pnl = _count_grouped_accounts(pnl_grouped)
    n_bs = _count_grouped_accounts(bs_grouped)
    susp = "no"
    susp_detail = ""
    if suspense_payload:
        susp = "yes"
        try:
            amt = suspense_payload.get("amount")
            susp_detail = f" amount={amt}"
        except AttributeError:
            susp_detail = ""
    pl(
        f"[5] reporting    | P&L accounts={n_pnl} | BS accounts={n_bs} "
        f"| suspense={susp}{susp_detail}"
    )

    log_balance_sheet_balance_status(
        bs_grouped, pnl_totals, log=pl, compact=not PIPELINE_VERBOSE
    )
    log_extended_balance_sheet_debug(
        bs_grouped,
        pnl_totals,
        bs_format1,
        rows,
        verbose=PIPELINE_VERBOSE,
        log=pl,
    )

    if PIPELINE_VERBOSE:
        pl("\n--- BALANCE SHEET (FORMAT 1) ---")
        pl(str(bs_format1))
        pl("\n--- PROFIT & LOSS (FORMAT 1) ---")
        pl(str(pnl_format1))

    _val_issues = []
    _val_issues.extend(validate_pnl_arithmetic(pnl_totals))
    _val_issues.extend(validate_bs_net_current(bs_grouped, bs_format1))
    _val_issues.extend(validate_classification_completeness(
        rows, pnl_grouped, bs_grouped))
    log_reporting_warnings(_val_issues, log=pl)

    stmt_errs, stmt_warns = validate_statements(
        bs_grouped, pnl_totals, bs_format1, pnl_grouped
    )
    log_statement_validation(stmt_errs, stmt_warns, log=pl)

    pdf_cov = validate_pdf_tb_source_coverage(
        rows,
        bs_grouped,
        pnl_grouped,
        bs_format1,
        pnl_format1,
    )
    log_reporting_warnings(
        pdf_cov,
        label="PDF trial-balance coverage (source rows vs PDF)",
        log=pl,
    )

    pdf_report_path = _OUTPUT_DIR / f"{Path(pdf_path).stem}_report.pdf"
    generate_pdf(
        bs_format1,
        pnl_format1,
        pdf_report_path,
        metadata=metadata,
        bs_grouped=bs_grouped,
        pnl_grouped=pnl_grouped,
    )
    pl(f"\nSaved PDF report to {pdf_report_path}")

    statements = build_statements(rows)
    if PIPELINE_VERBOSE:
        pl("\n--- PROFIT & LOSS (summary) ---")
        pl(str(statements["profit_and_loss"]))
        pl("\n--- BALANCE SHEET (summary) ---")
        pl(str(statements["balance_sheet"]))

    if PIPELINE_VERBOSE:
        pl("\nSample rows (first 5):")
        for r in rows[:5]:
            pl(str(r))

    save_to_json(
        rows,
        pdf_path,
        metadata,
        retained_earnings=retained_earnings_rollup,
        balance_sheet_suspense=suspense_payload,
        log=pl,
    )

    return rows


if __name__ == "__main__":
    files = [
        _INPUT_DIR / "QBO_2024.pdf",
        _INPUT_DIR / "QBO_2025.pdf",
        _INPUT_DIR / "Xero_2024.pdf",
        _INPUT_DIR / "Xero_2025.pdf",
    ]

    for f in files:
        run_pipeline(f)
