import json
import os
import re
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional for rule-only runs
    OpenAI = None  # type: ignore

LLM_THRESHOLD = 0.75
# Deterministic match must clear this score or we defer to LLM.
# Scoring: +10 per all_match, +2 per keyword hit, then +len(path) depth bonus — typical clear hit ≈ 4+.
DETERMINISTIC_SCORE_THRESHOLD = 4

# Subcategory key for former flat list categories (output omits subcategory when this wins).
_FLAT = "__flat__"


def _debug_classify_unknown() -> bool:
    """Set ESSEX_CLASSIFY_DEBUG=1 to log unknown deterministic outcomes."""
    return os.environ.get("ESSEX_CLASSIFY_DEBUG", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _normalize_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", "", name.lower())
    return re.sub(r"\s+", " ", s).strip()


def _norm_kw_fragment(s: str) -> str:
    return _normalize_name(s)


def score_subcategory(name: str, path: list, spec: dict) -> float:
    """
    Schema-only score: no points until a keyword or all_match hits; then +10 per
    all_match, +2 per keyword, and a small +len(path) depth bonus.
    name must already be normalized for matching.
    """
    score = 0.0
    for combo in spec.get("all_match") or []:
        if combo and all(_norm_kw_fragment(w) in name for w in combo):
            score += 10.0
    for kw in spec.get("keywords") or []:
        if _norm_kw_fragment(kw) in name:
            score += 2.0
    if score <= 0:
        return 0.0
    score += float(len(path))
    return score


# UK BS + P&L: each subcategory is { "keywords": [...], "all_match": optional [...] }
BALANCE_SHEET_STRUCTURE = {

    "fixed_assets": {
        "intangible_assets": {
            "keywords": [
                "development",
                "goodwill",
                "patent",
                "licence",
                "software",
                "trademark",
                "intangible",
            ],
        },
        "tangible_assets": {
            "keywords": [
                "land",
                "building",
                "property",
                "machinery",
                "plant",
                "equipment",
                "fixture",
                "fitting",
                "tools",
                "accumulated depreciation",
                "depreciation on",
                "less accumulated depreciation",
                "motor vehicles",
                "company car",
                "company cars",
                "fleet",
                "commercial vehicle",
                "fixtures and fittings",
            ],
            "all_match": [
                ["motor", "vehicles"],
            ],
        },
        "investments": {
            "keywords": [
                "subsidiary",
                "associated",
                "group company",
                "intercompany investment",
                "loan to",
                "intercompany loan",
                "amounts owed by",
                "investment",
                "equity shares",
                "shares",
                "holdings",
            ],
        },
    },

    "current_assets": {
        "stocks": {
            "keywords": [
                "raw material",
                "materials",
                "stock",
                "work in progress",
                "wip",
                "finished goods",
                "inventory",
            ],
        },
        "debtors": {
            "keywords": [
                "debtor",
                "debtors",
                "accounts receivable",
                "receivable",
                "intercompany",
                "related party",
                "group receivable",
                "other receivable",
            ],
        },
        "investments": {
            "keywords": [
                "short term investment",
                "bond",
            ],
        },
        "cash": {
            "keywords": [
                "bank",
                "current account",
                "savings account",
                "cash",
                "undeposited funds",
            ],
        },
        "other": {
            "keywords": [],
        },
    },

    "called_up_share_capital_not_paid": {
        _FLAT: {
            "keywords": ["called up share capital not paid"],
        },
    },

    "prepayments_accrued_income": {
        _FLAT: {
            "keywords": ["prepayment", "prepayments", "accrued income"],
        },
    },

    "current_liabilities": {
        _FLAT: {
            "keywords": [
                "overdraft",
                "bank loan",
                "short term loan",
                "creditor",
                "creditors",
                "accounts payable",
                "supplier",
                "payable",
                "vat",
                "paye",
                "tax payable",
                "corporation tax",
                "tax",
                "accrual",
                "accrued",
                "accrued expense",
                "deferred income",
            ],
        },
    },

    "noncurrent_liabilities": {
        _FLAT: {
            "keywords": [
                "loan",
                "loan account",
                "loan payable",
                "director loan",
                "long term loan",
                "hire purchase",
                "finance lease",
                "lease liability",
                "noncurrent liability",
                "long term creditor",
            ],
        },
    },

    "provisions": {
        _FLAT: {
            "keywords": [
                "provision",
                "pension liability",
                "pensions payable",
                "net pension liability",
                "defined benefit obligation",
                "pension scheme liability",
            ],
            "all_match": [
                ["bad", "debt", "provision"],
                ["deferred", "tax"],
                ["pension", "payable"],
                ["pensions", "payable"],
            ],
        },
    },

    "accruals_deferred_income": {
        _FLAT: {
            "keywords": ["accrual", "accruals", "deferred income"],
        },
    },

    "equity": {
        "share_capital": {
            "keywords": [
                "share capital",
                "issued capital",
                "ordinary shares",
                "capital",
            ],
        },
        "share_premium": {
            "keywords": ["share premium"],
        },
        "reserves": {
            "keywords": [
                "reserve",
                "revaluation reserve",
                "capital reserve",
            ],
        },
        "retained_earnings": {
            "keywords": [
                "retained earnings",
                "retained profit",
                "balance forward",
            ],
        },
        # Suspense is not a valid UK Format 1 balance sheet classification bucket for
        # source trial balance accounts. Any imbalance is handled only at reporting time
        # (dynamic Format 1 line + PDF/JSON synthetic row), not via schema rules here.
    },
}


PROFIT_AND_LOSS_STRUCTURE = {

    "revenue": {
        "turnover": {
            "keywords": ["revenue", "sales", "turnover", "income"],
        },
    },

    "cost_of_sales": {
        "materials": {
            "keywords": ["materials", "purchases"],
        },
        "direct_costs": {
            "keywords": [
                "cost of sales",
                "cost of goods sold",
                "cogs",
                "direct cost",
                "direct expenses",
                "hire of equipment",
                "hire",
                "rental",
                "direct wages",
            ],
        },
    },

    "gross_profit": {},

    "administrative_expenses": {
        "staff_costs": {
            "keywords": [
                "wages",
                "salary",
                "salaries",
                "staff cost",
                "payroll",
                "remuneration",
                "national insurance",
            ],
        },
        "operating_expenses": {
            "keywords": [
                "rent",
                "utilities",
                "insurance",
                "office",
                "admin expense",
                "administrative expense",
                "marketing",
                "advertising",
                "legal",
                "audit",
                "accountancy",
                "maintenance",
                "repair",
                "printing",
                "stationery",
                "telephone",
                "internet",
                "travel",
                "flights",
                "hotels",
                "accommodation",
                "general expenses",
                "depreciation expense",
                "motor expenses",
                "vehicle expenses",
            ],
            "all_match": [
                ["bank", "fee"],
                ["bank", "fees"],
                ["general", "expense"],
                ["general", "expenses"],
                ["motor", "expense"],
                ["motor", "expenses"],
                ["vehicle", "expense"],
                ["vehicle", "depreciation"],
                ["vehicle", "expenses"],
                ["depreciation", "expense"],
                ["depreciation", "expenses"],
                ["legal", "expense"],
                ["legal", "expenses"],
            ],
        },
        "entertainment_expenses": {
            "keywords": [
                "client entertainment",
                "staff entertainment",
                "business entertainment",
                "subsistence",
                "hospitality",
            ],
            "all_match": [
                ["entertainment", "expense"],
                ["entertainment", "expenses"],
            ],
        },
    },

    "distribution_costs": {
        _FLAT: {
            "keywords": [
                "distribution",
                "delivery",
                "logistics",
                "shipping",
                "selling expense",
            ],
        },
    },

    "other_operating_income": {
        _FLAT: {
            "keywords": [
                "other income",
                "misc income",
                "non operating income",
            ],
        },
    },

    "operating_profit": {},

    "interest": {
        "interest_payable": {
            "keywords": [
                "interest payable",
                "interest expense",
                "finance cost",
                "interest paid",
                "loan interest",
                "bank interest",
                "overdraft interest",
                "finance charge",
                "interest cost",
                "debenture interest",
                "hire purchase interest",
                "hp interest",
            ],
            "all_match": [
                ["interest", "paid"],
            ],
        },
        "interest_receivable": {
            "keywords": [
                "interest income",
                "interest received",
                "deposit interest",
                "loan interest receivable",
                "bank interest receivable",
            ],
            "all_match": [
                ["interest", "receivable"],
            ],
        },
    },

    "profit_before_tax": {},

    "tax": {
        "corporation_tax": {
            "keywords": [
                "corporation tax",
                "corporate tax",
                "mainstream corporation tax",
                "marginal relief",
                "ct liability",
            ],
            "all_match": [
                ["corporation", "tax"],
            ],
        },
        "vat": {
            "keywords": [
                "input vat",
                "output vat",
                "value added tax",
                "vat expense",
                "reverse charge vat",
            ],
            "all_match": [
                ["vat", "expense"],
            ],
        },
        "other_tax": {
            "keywords": [
                "income tax expense",
                "withholding tax",
                "foreign tax",
                "overseas tax",
                "paye",
                "paye tax",
            ],
            "all_match": [
                ["tax", "expense"],
                ["income", "tax"],
            ],
        },
    },

    "profit_after_tax": {},

    "dividends": {
        "dividends_paid": {
            "keywords": [
                "dividend paid",
                "dividends paid",
                "interim dividend",
                "final dividend",
                "preference dividend",
                "distribution to shareholders",
            ],
        },
        "dividends_received": {
            "keywords": [
                "dividend received",
                "dividends received",
                "dividend income",
                "dividend receivable",
            ],
        },
    },

    "pension_costs": {
        "pension_costs": {
            "keywords": [
                "pension cost",
                "pension expense",
                "employer pension",
                "defined benefit cost",
                "pension contribution",
                "auto enrolment",
                "workplace pension",
                "occupational pension",
            ],
        },
    },

    "retained_profit": {},
}


CLASSIFICATION_SCHEMA = {
    **BALANCE_SHEET_STRUCTURE,
    **PROFIT_AND_LOSS_STRUCTURE,
}


def _is_subcategory_spec(val) -> bool:
    return isinstance(val, dict) and "keywords" in val


def _subcategories_for_category_value(val):
    """Subcategory names for taxonomy; flat categories expose no subcategory in output."""
    if not isinstance(val, dict) or not val:
        return []
    keys = [k for k, v in val.items() if _is_subcategory_spec(v)]
    if keys == [_FLAT]:
        return []
    return sorted(keys)


def extract_taxonomy():
    taxonomy = {}
    for section in (BALANCE_SHEET_STRUCTURE, PROFIT_AND_LOSS_STRUCTURE):
        for cat, val in section.items():
            taxonomy[cat] = _subcategories_for_category_value(val)
    return taxonomy


def format_taxonomy_for_prompt(taxonomy: dict) -> str:
    lines = []
    for cat in sorted(taxonomy.keys()):
        subs = taxonomy[cat]
        inner = ", ".join(subs) if subs else ""
        lines.append(f"{cat}: [{inner}]")
    return "\n".join(lines)


def format_schema_with_keywords_for_prompt(schema: dict, max_keywords: int = 5) -> str:
    lines = []
    for cat in sorted(schema.keys()):
        val = schema[cat]
        if not isinstance(val, dict):
            continue
        if not val:
            lines.append(f"{cat}: []")
            continue
        lines.append(f"{cat}:")
        for sub in sorted(val.keys()):
            node = val[sub]
            if not _is_subcategory_spec(node):
                continue
            kws = node.get("keywords") or []
            combos = node.get("all_match") or []
            kw_sample = ", ".join(kws[:max_keywords])
            extra = ""
            if combos:
                extra = f" | all_match: {combos[:3]}"
            lines.append(f"  {sub} → {kw_sample}{extra}")
    return "\n".join(lines)


def validate_llm_classification(result: dict, taxonomy: dict) -> tuple[bool, str]:
    cat = result.get("category")
    if not isinstance(cat, str) or not cat.strip():
        return False, "missing_or_invalid_category"
    cat = cat.strip()
    if cat not in taxonomy:
        return False, "unknown_category"

    sub = result.get("subcategory")
    if sub is None:
        pass
    elif isinstance(sub, str):
        sub = sub.strip() or None
    else:
        return False, "invalid_subcategory_type"

    allowed = taxonomy[cat]
    if not allowed:
        if sub is not None:
            return False, "subcategory_must_be_null"
        return True, ""

    if sub is None:
        return False, "subcategory_required"
    if sub not in allowed:
        return False, "unknown_subcategory"
    return True, ""


def _collect_scored_paths(schema: dict, name: str) -> list[tuple[list, float, str]]:
    """Return [(path, score, reason_hint), ...] for all subcategories with score > 0."""
    out: list[tuple[list, float, str]] = []

    def walk(node: dict, path: list) -> None:
        for key, value in node.items():
            if _is_subcategory_spec(value):
                sc = score_subcategory(name, path + [key], value)
                if sc <= 0:
                    continue
                # Short reason for audit
                kws_hit = [
                    kw
                    for kw in (value.get("keywords") or [])
                    if _norm_kw_fragment(kw) in name
                ]
                combos_hit = [
                    combo
                    for combo in (value.get("all_match") or [])
                    if combo
                    and all(_norm_kw_fragment(w) in name for w in combo)
                ]
                parts = []
                if combos_hit:
                    parts.append(f"all_match={combos_hit}")
                if kws_hit:
                    parts.append(f"keywords={kws_hit[:5]}")
                hint = "; ".join(parts) if parts else "schema match"
                out.append((path + [key], sc, hint))
            elif isinstance(value, dict) and value and not _is_subcategory_spec(value):
                walk(value, path + [key])

    walk(schema, [])
    return out


def _classification_from_path(path: list, reason: str) -> dict:
    if len(path) >= 3:
        return {
            "category": path[0],
            "subcategory": path[1],
            "account_type": path[2],
            "reason": reason,
        }
    if len(path) == 2:
        cat, sub = path[0], path[1]
        if sub == _FLAT:
            return {"category": cat, "reason": reason}
        return {"category": cat, "subcategory": sub, "reason": reason}
    if len(path) == 1:
        return {"category": path[0], "reason": reason}
    return {"category": "unknown"}


def classify_account(name: str, schema: dict) -> dict:
    name_n = _normalize_name(name)
    scored = _collect_scored_paths(schema, name_n)
    if not scored:
        if _debug_classify_unknown():
            print(f"[classify] unknown (no schema match): {name!r}")
        return {"category": "unknown"}

    path, best_score, hint = max(
        scored,
        key=lambda x: (x[1], len(x[0]), x[0]),
    )
    if best_score < DETERMINISTIC_SCORE_THRESHOLD:
        if _debug_classify_unknown():
            print(
                f"[classify] unknown (score {best_score} < "
                f"{DETERMINISTIC_SCORE_THRESHOLD}): {name!r}"
            )
        return {"category": "unknown"}

    reason = f"schema ({hint}) → {path[0]}" + (
        f".{path[1]}" if len(path) > 1 and path[1] != _FLAT else ""
    )
    base = _classification_from_path(path, reason)
    if base.get("category") == "unknown":
        return {"category": "unknown"}
    return base


def classify_account_hybrid(name: str, schema: dict) -> dict:
    result = classify_account(name, schema)
    reason = result.pop("reason", None)
    if result.get("category") != "unknown":
        out = {
            "classification": result,
            "classification_type": "deterministic",
            "confidence": 1.0,
        }
        if reason:
            out["reason"] = reason
        return out
    return {
        "classification": result,
        "classification_type": "rule_failed",
        "confidence": 0.0,
    }


_LIABILITY_SAFETY_CATEGORIES = frozenset(
    {
        "current_liabilities",
        "noncurrent_liabilities",
        "provisions",
        "pensions",
        "accruals_deferred_income",
    }
)


def _name_suggests_revenue_account(name: str) -> bool:
    """Income / sales / service in the name → must not stay classified as liability."""
    n = (name or "").lower()
    return any(w in n for w in ("income", "sales", "service"))


def _apply_revenue_name_liability_safeguard(rows) -> None:
    """
    After rules/LLM: if still mapped to a liability category but the name looks like
    revenue, reclassify to revenue.turnover. Does not override human_override.
    Runs before fallback-for-unknown.
    """
    for row in rows:
        if row.get("classification_type") == "human_override":
            continue
        cat = row.get("classification", {}).get("category")
        if cat not in _LIABILITY_SAFETY_CATEGORIES:
            continue
        if not _name_suggests_revenue_account(row.get("name", "")):
            continue
        row["classification"] = {
            "category": "revenue", "subcategory": "turnover"}
        row["classification_type"] = "safeguard_revenue"
        row["confidence"] = 1.0
        row["reason"] = "safeguard: income/sales/service in name → revenue (not liability)"
        row.pop("rule_classification", None)
        row.pop("llm_failure_reason", None)


def _apply_fallback_for_unknown(rows) -> None:
    """
    Final step: unclassified rows are placed on the balance sheet by sign
    (debit / positive balance → current_assets.other; otherwise current_liabilities).
    Mutates rows in place.
    """
    for row in rows:
        cat = row.get("classification", {}).get("category")
        if cat not in (None, "unknown"):
            continue
        try:
            bal = float(row.get("balance", 0))
        except (TypeError, ValueError):
            bal = 0.0
        if bal > 0:
            row["classification"] = {
                "category": "current_assets",
                "subcategory": "other",
            }
        else:
            row["classification"] = {"category": "current_liabilities"}
        row["classification_type"] = "fallback"
        row["confidence"] = 1.0
        row["reason"] = "fallback: unclassified account placed by trial balance sign"
        row.pop("rule_classification", None)
        row.pop("llm_failure_reason", None)


def _slim_classification_for_override(classification: dict) -> dict:
    """Persist only category / subcategory keys suitable for overrides.json."""
    cat = classification.get("category")
    out: dict = {"category": cat}
    sub = classification.get("subcategory")
    if sub is not None and isinstance(sub, str) and sub.strip():
        out["subcategory"] = sub.strip()
    return out


def classify_rows(
    rows,
    schema,
    output_path=None,
    validation_balanced: bool = True,
    *,
    overrides_path=None,
    unknown_accounts_path=None,
    persist_llm_to_overrides: bool | None = None,
):
    """
    Classify each row: human override → deterministic rules → LLM → revenue name
    safeguard (liability → revenue) → balance-sheet fallback.

    Optional file-based behaviour (see ``classification_overrides``):
    ``overrides_path``, ``unknown_accounts_path``, ``persist_llm_to_overrides``
    (or env ``ESSEX_PERSIST_LLM_OVERRIDES=1``).
    """
    from classification_overrides import (
        DEFAULT_OVERRIDES_PATH,
        DEFAULT_UNKNOWN_ACCOUNTS_PATH,
        append_unknown_accounts,
        load_overrides,
        merge_llm_suggestions,
        normalize_account_key,
    )

    op = Path(
        overrides_path) if overrides_path is not None else DEFAULT_OVERRIDES_PATH
    up = Path(
        unknown_accounts_path) if unknown_accounts_path is not None else DEFAULT_UNKNOWN_ACCOUNTS_PATH

    overrides = load_overrides(op)
    taxonomy = extract_taxonomy()

    if persist_llm_to_overrides is None:
        persist_llm = os.environ.get("ESSEX_PERSIST_LLM_OVERRIDES", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
    else:
        persist_llm = persist_llm_to_overrides

    llm_to_persist: dict[str, dict] = {}

    for row in rows:
        key = normalize_account_key(row["name"])

        if key in overrides:
            raw = overrides[key]
            cls = {k: v for k, v in raw.items() if k in (
                "category", "subcategory", "account_type")}
            payload = {
                "category": cls.get("category"),
                "subcategory": cls.get("subcategory"),
            }
            ok, err = validate_llm_classification(payload, taxonomy)
            if ok:
                cat = str(cls["category"]).strip()
                classification = {"category": cat}
                allowed = taxonomy.get(cat, [])
                if allowed:
                    sub = cls.get("subcategory")
                    if isinstance(sub, str) and sub.strip():
                        classification["subcategory"] = sub.strip()
                at = cls.get("account_type")
                if at:
                    classification["account_type"] = at
                row["classification"] = classification
                row["classification_type"] = "human_override"
                row["confidence"] = 1.0
                row["reason"] = "human override"
                row.pop("rule_classification", None)
                row.pop("llm_failure_reason", None)
                continue
            print(
                f"[overrides] invalid entry for key {key!r}: {err}; using rules/LLM")

        hybrid = classify_account_hybrid(row["name"], schema)
        row["classification"] = hybrid["classification"]
        row["classification_type"] = hybrid["classification_type"]
        row["confidence"] = hybrid["confidence"]

        if hybrid["classification_type"] == "rule_failed":
            row["rule_classification"] = row["classification"]
            llm_result = classify_with_llm(row["name"])
            llm_confidence = llm_result["confidence"]
            llm_cat = llm_result["classification"].get("category")
            if llm_cat == "unknown":
                row["llm_failure_reason"] = llm_result.get("reason")
            else:
                row.pop("llm_failure_reason", None)
            if llm_confidence > LLM_THRESHOLD and llm_cat != "unknown":
                row["classification"] = llm_result["classification"]
                row["classification_type"] = "llm"
                row["confidence"] = llm_confidence
                row["reason"] = llm_result.get("reason")
            else:
                row["classification_type"] = "human"
                row["confidence"] = 0.0
                row.pop("reason", None)
        else:
            row.pop("rule_classification", None)
            if hybrid.get("reason"):
                row["reason"] = hybrid["reason"]
            else:
                row.pop("reason", None)
            row.pop("llm_failure_reason", None)

    _apply_revenue_name_liability_safeguard(rows)
    _apply_fallback_for_unknown(rows)

    unknown_keys: set[str] = set()
    unknown_logged: set[str] = set()
    for row in rows:
        if row.get("classification", {}).get("category") == "unknown":
            nk = normalize_account_key(row["name"])
            unknown_keys.add(nk)
            if nk not in unknown_logged:
                unknown_logged.add(nk)
                print(f"[classification] unknown account: {row['name']!r}")

    if unknown_keys:
        append_unknown_accounts(up, unknown_keys)

    if persist_llm:
        for row in rows:
            if row.get("classification_type") != "llm":
                continue
            if float(row.get("confidence") or 0) <= LLM_THRESHOLD:
                continue
            cat = row.get("classification", {}).get("category")
            if not cat or cat == "unknown":
                continue
            k = normalize_account_key(row["name"])
            if k in overrides:
                continue
            slim = _slim_classification_for_override(row["classification"])
            vp = {
                "category": slim.get("category"),
                "subcategory": slim.get("subcategory"),
            }
            vok, verr = validate_llm_classification(vp, taxonomy)
            if vok:
                llm_to_persist[k] = slim
            else:
                print(
                    f"[classification] skip persisting LLM for {k!r}: {verr}")
        if llm_to_persist:
            merge_llm_suggestions(op, llm_to_persist)

    if output_path is not None:
        from metadata import EMPTY_METADATA
        from reporting_utils import trial_balance_export_payload

        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(
                trial_balance_export_payload(rows, EMPTY_METADATA),
                f,
                indent=2,
            )
    return rows


def _classify_with_llm_stub(name: str) -> dict:
    return {
        "classification": {
            "category": "administrative_expenses",
            "subcategory": "staff_costs",
        },
        "confidence": 0.8,
        "reason": "stub_no_api_key",
    }


def _strip_json_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def classify_with_llm(name: str) -> dict:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key or OpenAI is None:
        return _classify_with_llm_stub(name)

    taxonomy = extract_taxonomy()
    schema_str = format_schema_with_keywords_for_prompt(CLASSIFICATION_SCHEMA)
    safe_name = name.replace('"', "'")

    prompt = f"""You are classifying financial accounts.

Each category and subcategory is defined by keyword patterns (and optional all_match groups).

Use the following mapping:

{schema_str}


Rules:

* Match keywords in the account name; all_match means every word in the group must appear
* Choose the category/subcategory with strongest keyword match
* If multiple match, prefer the most specific match (subcategory over category)
* You MUST ONLY choose categories and subcategories that exist in the schema above
* If a category has subcategories, you MUST choose one of its subcategories (not just the category)
* Do NOT guess based on general meaning
* Do NOT invent categories or subcategories
* If no keyword matches, return category="unknown" and subcategory=null

Return ONLY JSON:
{{
  "category": "...",
  "subcategory": "..." or null,
  "confidence": 0.0-1.0,
  "reason": "matched keyword '…' → category '…'"
}}

Account: "{safe_name}"
"""

    try:
        client = OpenAI()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        content = response.choices[0].message.content or ""
        content = _strip_json_fences(content)
        result = json.loads(content)
        if not isinstance(result, dict):
            return {
                "classification": {"category": "unknown"},
                "confidence": 0.0,
                "reason": "llm_validation:invalid_json_root",
            }

        cat_raw = result.get("category")
        if isinstance(cat_raw, str) and cat_raw.strip().lower() == "unknown":
            try:
                conf_u = float(result.get("confidence", 0.5))
            except (TypeError, ValueError):
                conf_u = 0.0
            conf_u = max(0.0, min(1.0, conf_u))
            reason_u = result.get("reason", "no_keyword_match")
            if not isinstance(reason_u, str):
                reason_u = "no_keyword_match"
            return {
                "classification": {"category": "unknown"},
                "confidence": conf_u,
                "reason": reason_u,
            }

        ok, err = validate_llm_classification(result, taxonomy)
        if not ok:
            return {
                "classification": {"category": "unknown"},
                "confidence": 0.0,
                "reason": f"llm_validation:{err}",
            }

        cat = result["category"].strip()
        sub = result.get("subcategory")
        if isinstance(sub, str):
            sub = sub.strip() or None

        classification = {"category": cat}
        if taxonomy[cat]:
            classification["subcategory"] = sub

        try:
            conf = float(result.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))

        reason = result.get("reason", "llm_inference")
        if not isinstance(reason, str):
            reason = "llm_inference"

        return {
            "classification": classification,
            "confidence": conf,
            "reason": reason,
        }
    except Exception as exc:  # pragma: no cover - network / parse
        return {
            "classification": {"category": "unknown"},
            "confidence": 0.0,
            "reason": f"llm_error:{type(exc).__name__}",
        }


if __name__ == "__main__":
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    base = os.environ.get("OPENAI_BASE_URL", "").strip()

    print("--- financial_schema LLM smoke test ---")
    print(
        "OPENAI_API_KEY:",
        f"set (len={len(key)}, prefix={key[:4]}…)" if key else "not set (stub path)",
    )
    print(
        "OPENAI_BASE_URL:",
        base if base else "(default OpenAI host)",
    )
    print("openai package:", "available" if OpenAI is not None else "missing")

    sample = "Petty cash — obscure GL line"
    out = classify_with_llm(sample)
    print(f"\nclassify_with_llm({sample!r}):")
    print(json.dumps(out, indent=2))
