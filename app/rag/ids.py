"""Read report IDs explicitly named in a question."""

import re


def explicit_ids(question: str) -> set[int]:
    return {
        int(report_id)
        for report_id in re.findall(
            r"(?:\bRPT-|보고서\s*#?\s*)([0-9]{1,19})(?![0-9])", question, re.I
        )
    }
