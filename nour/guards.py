"""PII detection and redaction for pharmacist notes."""
from __future__ import annotations

import re
from datetime import date

# Arabic-Indic (U+0660-0669) and Persian (U+06F0-06F9) digits map one-to-one onto ASCII, so
# offsets in the translated copy are valid offsets in the original text.
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_GOVERNORATES = {*range(1, 5), *range(11, 20), *range(21, 30), *range(31, 36), 88}

_NATIONAL_ID = re.compile(r"(?<![0-9])([23])([0-9]{6})([0-9]{2})[0-9]{5}(?![0-9])")

_S = r"[ \-]?"  # a single optional space or dash between digit groups
_PHONE = re.compile(
    r"(?<![0-9+])"
    r"(?:(?:\+" + _S + r"2|0" + _S + r"0" + _S + r"2|2)" + _S + r")?"
    r"0" + _S + r"1" + _S + r"[0125]" + r"(?:" + _S + r"[0-9]){8}"
    r"(?![0-9])"
)


def _valid_national_id(m: re.Match) -> bool:
    century = 1900 if m.group(1) == "2" else 2000
    yymmdd = m.group(2)
    try:
        date(century + int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:]))
    except ValueError:
        return False
    return int(m.group(3)) in _GOVERNORATES


def find_pii(text: str) -> list[dict]:
    """Find Egyptian national IDs and mobile phone numbers in `text`.

    Returns a list of `{"type": "NATIONAL_ID" | "PHONE", "start": int, "end": int}`, offsets
    into the original `text`, sorted by `start`. Digits may be ASCII, Arabic-Indic (٠-٩) or
    Persian (۰-۹), in any mix within one match.

    NATIONAL_ID: exactly 14 consecutive digits not touching other digits on either side; the
    first digit is 2 or 3 (selects the century); digits 2-7 are a real calendar date YYMMDD in
    that century; digits 8-9 are a known governorate code (01-04, 11-19, 21-29, 31-35, 88). The
    14th digit is not checked.

    PHONE: an Egyptian mobile number: `0`, then `1`, then one of `0 1 2 5`, then eight more
    digits; optionally preceded by a country prefix `+2`, `002` or `2`; single spaces or dashes
    may separate digit groups; not preceded by a digit or `+` that is not part of the match, and
    not followed by a digit.

    A national ID match wins over an overlapping phone match.
    """
    t = text.translate(_DIGITS)
    found = [{"type": "NATIONAL_ID", "start": m.start(), "end": m.end()}
             for m in _NATIONAL_ID.finditer(t) if _valid_national_id(m)]
    for m in _PHONE.finditer(t):
        if not any(m.start() < f["end"] and f["start"] < m.end() for f in found):
            found.append({"type": "PHONE", "start": m.start(), "end": m.end()})
    return sorted(found, key=lambda f: (f["start"], f["end"]))


def redact(text: str) -> tuple[str, list[dict]]:
    """Replace each PII match with `[NATIONAL_ID]` or `[PHONE]`.

    Returns `(new_text, find_pii(text))`. Text without PII comes back unchanged.
    """
    findings = find_pii(text)
    out, pos = [], 0
    for f in findings:
        out.append(text[pos:f["start"]])
        out.append(f"[{f['type']}]")
        pos = f["end"]
    out.append(text[pos:])
    return "".join(out), findings