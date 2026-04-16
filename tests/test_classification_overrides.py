"""Human override layer: precedence, unknown queue, optional LLM persistence."""

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import financial_schema
from financial_schema import CLASSIFICATION_SCHEMA, classify_rows


def _force_unknown_llm(_name: str):
    return {
        "classification": {"category": "unknown"},
        "confidence": 0.0,
        "reason": "test_force_unknown",
    }


def test_safeguard_revenue_not_liability(tmp_path, monkeypatch):
    """Names containing income/sales/service must not remain in liability categories."""

    def fake_hybrid(_name: str, _schema):
        return {
            "classification": {"category": "current_liabilities", "subcategory": "other"},
            "classification_type": "deterministic",
            "confidence": 1.0,
            "reason": "fake",
        }

    monkeypatch.setattr(financial_schema, "classify_account_hybrid", fake_hybrid)

    ov = tmp_path / "overrides.json"
    ov.write_text("{}", encoding="utf-8")
    unk = tmp_path / "unknown_accounts.json"
    unk.write_text("[]", encoding="utf-8")

    rows = [{"name": "Odd Service Fee Payable", "balance": -100.0}]
    classify_rows(
        rows,
        CLASSIFICATION_SCHEMA,
        output_path=None,
        overrides_path=ov,
        unknown_accounts_path=unk,
        persist_llm_to_overrides=False,
    )
    assert rows[0]["classification_type"] == "safeguard_revenue"
    assert rows[0]["classification"]["category"] == "revenue"


def test_human_override_wins_over_deterministic(tmp_path):
    ov = tmp_path / "overrides.json"
    ov.write_text(
        json.dumps(
            {
                "test servic": {
                    "category": "revenue",
                    "subcategory": "turnover",
                }
            }
        ),
        encoding="utf-8",
    )
    unk = tmp_path / "unknown_accounts.json"
    unk.write_text("[]", encoding="utf-8")

    rows = [{"name": "Test Servic", "balance": 100.0}]
    classify_rows(
        rows,
        CLASSIFICATION_SCHEMA,
        output_path=None,
        overrides_path=ov,
        unknown_accounts_path=unk,
        persist_llm_to_overrides=False,
    )

    assert rows[0]["classification_type"] == "human_override"
    assert rows[0]["confidence"] == 1.0
    assert rows[0]["reason"] == "human override"
    assert rows[0]["classification"]["category"] == "revenue"
    assert rows[0]["classification"]["subcategory"] == "turnover"


def test_unknown_without_override_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(financial_schema, "classify_with_llm", _force_unknown_llm)

    ov = tmp_path / "overrides.json"
    ov.write_text("{}", encoding="utf-8")
    unk = tmp_path / "unknown_accounts.json"
    unk.write_text("[]", encoding="utf-8")

    rows = [{"name": "Totally Unknown XYZ", "balance": 1.0}]
    classify_rows(
        rows,
        CLASSIFICATION_SCHEMA,
        output_path=None,
        overrides_path=ov,
        unknown_accounts_path=unk,
        persist_llm_to_overrides=False,
    )

    assert rows[0]["classification_type"] == "fallback"
    assert rows[0]["classification"]["category"] == "current_assets"
    assert rows[0]["classification"]["subcategory"] == "other"
    data = json.loads(unk.read_text(encoding="utf-8"))
    assert data == []


def test_unknown_then_override(tmp_path, monkeypatch):
    """First run unknown is queued; after override file updated, classification follows override."""
    monkeypatch.setattr(financial_schema, "classify_with_llm", _force_unknown_llm)

    ov = tmp_path / "overrides.json"
    ov.write_text("{}", encoding="utf-8")
    unk = tmp_path / "unknown_accounts.json"
    unk.write_text("[]", encoding="utf-8")

    name = "Test Servic"
    rows = [{"name": name, "balance": 50.0}]
    classify_rows(
        rows,
        CLASSIFICATION_SCHEMA,
        output_path=None,
        overrides_path=ov,
        unknown_accounts_path=unk,
        persist_llm_to_overrides=False,
    )
    assert rows[0]["classification_type"] == "fallback"

    ov.write_text(
        json.dumps(
            {
                "test servic": {
                    "category": "revenue",
                    "subcategory": "turnover",
                }
            }
        ),
        encoding="utf-8",
    )
    rows2 = [{"name": name, "balance": 50.0}]
    classify_rows(
        rows2,
        CLASSIFICATION_SCHEMA,
        output_path=None,
        overrides_path=ov,
        unknown_accounts_path=unk,
        persist_llm_to_overrides=False,
    )
    assert rows2[0]["classification_type"] == "human_override"
    assert rows2[0]["classification"]["category"] == "revenue"
