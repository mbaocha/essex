"""Deterministic metadata extraction from trial balance PDF text lines."""
from typing import Dict, List

EMPTY_METADATA: Dict = {
    "company_name": None,
    "report_date": None,
    "report_type": None,
}


def extract_metadata(lines: List[str]) -> Dict:
    metadata = {
        "company_name": None,
        "report_date": None,
        "report_type": None,
    }

    for i, line in enumerate(lines):
        l = line.lower().strip()

        # Detect report type
        if "trial balance" in l:
            metadata["report_type"] = "trial_balance"

        # Detect report date
        if "as at" in l or "as of" in l:
            metadata["report_date"] = line.strip()

            # Extract company name (line above)
            j = i - 1
            while j >= 0:
                candidate = lines[j].strip()
                c = candidate.lower()

                if (
                    candidate
                    and "trial balance" not in c
                    and "page" not in c
                    and "accrual" not in c
                ):
                    metadata["company_name"] = candidate
                    break

                j -= 1

    return metadata
