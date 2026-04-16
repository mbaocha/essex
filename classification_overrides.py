"""
File-based human overrides and unknown-account queue for classification.

Keys are normalized as account_name.lower().strip(); values are
{"category": "...", "subcategory": "..."} (subcategory optional for flat categories).
"""
from __future__ import annotations

import json
from pathlib import Path

_MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_OVERRIDES_PATH = _MODULE_DIR / "overrides.json"
DEFAULT_UNKNOWN_ACCOUNTS_PATH = _MODULE_DIR / "unknown_accounts.json"


def normalize_account_key(name: str) -> str:
    return (name or "").lower().strip()


def load_overrides(path: Path | str | None) -> dict[str, dict]:
    """Load overrides JSON; normalize top-level keys to lower().strip()."""
    p = Path(path) if path else DEFAULT_OVERRIDES_PATH
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict] = {}
    for k, v in raw.items():
        nk = normalize_account_key(str(k))
        if not nk or not isinstance(v, dict):
            continue
        out[nk] = v
    return out


def merge_llm_suggestions(path: Path | str, suggestions: dict[str, dict]) -> None:
    """
    Merge validated LLM classifications into overrides.json.
    Never overwrites an existing key (human entries take precedence).
    """
    if not suggestions:
        return
    p = Path(path)
    current = load_overrides(p)
    for key, val in suggestions.items():
        if key in current:
            continue
        current[key] = val
    p.parent.mkdir(parents=True, exist_ok=True)
    _write_json_sorted_keys(p, current)


def _write_json_sorted_keys(path: Path, data: dict) -> None:
    ordered = dict(sorted(data.items(), key=lambda kv: kv[0]))
    path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_unknown_accounts(
    path: Path | str | None,
    names: set[str],
) -> None:
    """Append unique normalized names to unknown_accounts.json (sorted list)."""
    if not names:
        return
    p = Path(path) if path else DEFAULT_UNKNOWN_ACCOUNTS_PATH
    existing: set[str] = set()
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                existing = {normalize_account_key(str(x)) for x in raw if str(x).strip()}
        except (OSError, json.JSONDecodeError):
            existing = set()
    combined = existing | {normalize_account_key(n) for n in names if n and str(n).strip()}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(sorted(combined), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
