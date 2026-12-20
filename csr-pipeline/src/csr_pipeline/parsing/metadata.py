"""TOC and references extraction: regex first, LLM fallback.

Pure-text module (no docx imports) so it is fully unit-testable offline.
The docx layer feeds it paragraph text; it never touches documents.
"""
from __future__ import annotations

import re

TOC_HEADING_RE = re.compile(r"^\s*(table\s+of\s+contents?|contents)\s*:?\s*$", re.IGNORECASE)
TOC_HEADING_INLINE_RE = re.compile(
    r"^\s*(table\s+of\s+contents?|contents)\s*:?\s*$", re.IGNORECASE
)

# "1 Introduction .......... 4"  /  "6.1 Primary Endpoints  12"  / tab-led
TOC_ENTRY_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)*)\.?\s+(\S.*?)\s*(?:[\.\u2026\u00b7]{2,}|\t|\s{2,})\s*(\d{1,4})\s*$"
)
# Entry without a page number (some TOCs omit them).
TOC_ENTRY_NO_PAGE_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+(\S.*?)\s*\.{0,3}\s*$")

REFS_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(references?|bibliography)\s*:?\s*$", re.IGNORECASE
)
REFS_HEADING_INLINE_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(references?|bibliography)\b", re.IGNORECASE
)
# "[1] Smith et al..." / "1. Smith et al..." / "1 Smith et al..."
REF_ENTRY_RE = re.compile(r"^\s*\[?(\d{1,3})[\].:)\s]\s*(\S.*)$")
REF_KEY_RE = re.compile(r"^\s*\[?(\d{1,3})\]?\s*$")


def looks_like_toc_heading(text: str) -> bool:
    return bool(TOC_HEADING_RE.match(text.strip()))


def looks_like_refs_heading(text: str) -> bool:
    return bool(REFS_HEADING_RE.match(text.strip()))


# ---------------------------------------------------------------------------
# TOC
# ---------------------------------------------------------------------------

def extract_toc_lines(paragraph_texts: list[str]) -> list[str]:
    """Collect the TOC entry lines that follow a TOC heading.

    Stops at the first paragraph after the entries that does not look like
    a TOC entry (that paragraph is where the document body usually starts).
    """
    lines: list[str] = []
    in_toc = False
    for text in paragraph_texts:
        text = text.strip()
        if not text:
            continue
        if not in_toc:
            if looks_like_toc_heading(text):
                in_toc = True
            continue
        if toc_entry_number(text):
            lines.append(text)
        elif lines:
            break  # entries collected; first non-entry paragraph ends the TOC
    return lines


def toc_entry_number(text: str) -> str | None:
    m = TOC_ENTRY_RE.match(text)
    if m:
        return m.group(1)
    m = TOC_ENTRY_NO_PAGE_RE.match(text)
    if m and len(text) <= 120:
        return m.group(1)
    return None


def parse_toc_regex(lines: list[str]) -> list[dict] | None:
    """Parse TOC lines into [{number, title, page}].

    Returns None when too few entries parsed, signalling the caller to fall
    back to the LLM.
    """
    entries: list[dict] = []
    for line in lines:
        m = TOC_ENTRY_RE.match(line)
        if m:
            entries.append({"number": m.group(1), "title": clean_title(m.group(2)),
                            "page": int(m.group(3))})
            continue
        m = TOC_ENTRY_NO_PAGE_RE.match(line)
        if m and len(line) <= 120:
            entries.append({"number": m.group(1), "title": clean_title(m.group(2)), "page": None})
    if len(entries) < 3:
        return None
    return entries


def clean_title(title: str) -> str:
    title = title.strip()
    title = re.sub(r"[\.\u2026\u00b7]{2,}\s*\d*\s*$", "", title)
    return title.strip(". \u2026")


def parse_toc_llm(lines: list[str], llm) -> list[dict]:
    """LLM fallback: lines -> structured JSON -> normalized entries."""
    import json as _json

    payload = _json.dumps([l for l in lines if l.strip()])
    system = (
        "You are a deterministic document parser. task: parse_toc\n"
        "The user message contains LINES: a JSON array of raw table-of-contents "
        "lines from a Word document. Reply with ONLY a JSON array of objects "
        '{"number": "<section number like 6.1>", "title": "<section title>", '
        '"page": <integer or null>}. Preserve the original wording of titles.'
    )
    user = "LINES: " + payload
    raw = llm.complete_json(system, user, model="author")
    return normalize_toc_json(raw)


def normalize_toc_json(raw) -> list[dict]:
    entries: list[dict] = []
    if not isinstance(raw, list):
        raise ValueError("TOC fallback: expected a JSON array")
    for item in raw:
        if not isinstance(item, dict):
            continue
        number = str(item.get("number", "")).strip()
        title = str(item.get("title", "")).strip()
        if not number or not title:
            continue
        page = item.get("page")
        if page is not None:
            try:
                page = int(page)
            except (TypeError, ValueError):
                page = None
        entries.append({"number": number, "title": title, "page": page})
    if len(entries) < 3:
        raise ValueError("TOC fallback: LLM returned too few entries")
    return entries


def extract_toc(paragraph_texts: list[str], llm) -> tuple[list[dict], str]:
    """Full TOC extraction: regex first, LLM fallback.

    Returns (entries, method) where method is "regex" or "llm".
    Raises ValueError when no TOC heading or entries exist at all.
    """
    lines = extract_toc_lines(paragraph_texts)
    if not lines:
        raise ValueError("no table of contents found")
    parsed = parse_toc_regex(lines)
    if parsed:
        return parsed, "regex"
    return parse_toc_llm(lines, llm), "llm"


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------

def extract_ref_lines(paragraph_texts: list[str]) -> list[str]:
    """Collect the raw text of the references section.

    Everything after the References heading (to the end of the document)
    is collected; parse_refs_regex then joins wrapped continuation lines,
    and the LLM fallback handles unnumbered bibliography formats.
    """
    lines: list[str] = []
    in_refs = False
    for text in paragraph_texts:
        stripped = text.strip()
        if not stripped:
            continue
        if not in_refs:
            if looks_like_refs_heading(stripped):
                in_refs = True
            continue
        if REFS_HEADING_RE.match(stripped):
            continue
        lines.append(stripped)
    return lines


def parse_refs_regex(lines: list[str]) -> list[dict] | None:
    refs: list[dict] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = REF_ENTRY_RE.match(line)
        if m:
            num = int(m.group(1))
            text = m.group(2).strip()
            refs.append({"number": num, "text": text})
            i += 1
            # join continuation fragments that carry no reference number
            while i < len(lines) and not REF_ENTRY_RE.match(lines[i]) \
                    and not REF_KEY_RE.match(lines[i]):
                refs[-1]["text"] = (refs[-1]["text"].rstrip() + " " + lines[i].strip()).strip()
                i += 1
        elif REF_KEY_RE.match(line):
            i += 1  # bare "[12]" key line; number-only, skip
        else:
            i += 1
    if len(refs) < 2:
        return None
    return refs


def parse_refs_llm(lines: list[str], llm) -> list[dict]:
    import json as _json

    payload = _json.dumps(lines)
    system = (
        "You are a deterministic document parser. task: parse_references\n"
        "The user message contains LINES: a JSON array of raw bibliography/"
        "reference lines from a clinical protocol. Reply with ONLY a JSON "
        'array of objects {"number": <int>, "text": "<full reference string>}. '
        "Preserve the reference text verbatim."
    )
    user = "LINES: " + payload
    raw = llm.complete_json(system, user, model="author")
    refs = []
    if not isinstance(raw, list):
        raise ValueError("references fallback: expected a JSON array")
    for item in raw:
        if isinstance(item, dict) and item.get("number") is not None:
            refs.append({"number": int(item["number"]), "text": str(item.get("text", "")).strip()})
    if len(refs) < 2:
        raise ValueError("references fallback: LLM returned too few references")
    return refs


def extract_references(paragraph_texts: list[str], llm) -> tuple[list[dict], str]:
    """Full references extraction: regex first, LLM fallback."""
    lines = extract_ref_lines(paragraph_texts)
    if not lines:
        raise ValueError("no references section found")
    parsed = parse_refs_regex(lines)
    if parsed:
        return parsed, "regex"
    return parse_refs_llm(lines, llm), "llm"
