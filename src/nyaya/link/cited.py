"""Cited cases from a judgment's References zone (design, Future Improvements,
"Citation data"; docs/document_anatomy.md, References zone).

`parse_cited(clean_text) -> list[CitedEntry]` reads one of two printed lists:

*   Era D, "Case Law Cited": case names with their citations, in groups
    separated by "; ", each group ending with an en dash and the treatment
    (for example "relied on" or "referred to"). Entries wrap across lines. The
    list ends at the next heading ("List of Acts", "Books and Periodicals
    Cited", ...).
*   Era C, "Case Law Reference": one citation per line, no case name:
    "[2007] (9) SCR 1113 referred to Para 27". OCR noise lines inside the
    table are skipped; the table ends at a non-entry line.

The parser chooses the list by the heading it finds, not by era. SCR and
neutral citations are canonicalised by `nyaya.link.aliases` (the same code as
the router and the aliases table). Printed SCR forms that module does not
accept ("[2011] (8) SCR 815", "[1996] Suppl. 10 SCR 585",
"[1993] 2 Suppl. SCR 376", "(1966) 3 SCR 352") are first rewritten to its
"[year] [SUPP.] vol SCR page" form. A cite without a volume ("[1957] SCR 953")
has no canonical form and stays unlinked.

Resolution to a judgment happens at read time (the `cited_cases` rows join
`aliases` in the same index version), so a cited case links as soon as the
judgment it names is loaded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from nyaya.link.aliases import canonical_citation, find_citations

CITED_COLUMNS = (
    "path",
    "ordinal",
    "case_name",
    "citation",
    "scr_norm",
    "neutral_norm",
    "treatment",
    "para",
)


@dataclass(frozen=True)
class CitedEntry:
    ordinal: int  # 0-based, in printed order
    case_name: str | None  # None for Era C (the table prints citations only)
    citation: str  # the printed citation text, whitespace collapsed
    scr_norm: str | None  # e.g. "scr:2010:10:1002", None if not an SCR cite
    neutral_norm: str | None  # e.g. "insc:2021:96"
    treatment: str | None  # lowercase, e.g. "relied on"; None if not printed
    para: str | None  # Era C "Para 27" -> "27"

    def row(self, path: str) -> tuple:
        return (
            path,
            self.ordinal,
            self.case_name,
            self.citation,
            self.scr_norm,
            self.neutral_norm,
            self.treatment,
            self.para,
        )


# --- SCR forms ----------------------------------------------------------------------

_NB = r"(?<![\dA-Za-z])"
_NA = r"(?![\dA-Za-z])"
_VOL = r"(?:\(\s*(\d{1,2})\s*\)|(\d{1,2}))"
# year in [..], (..) or bare (OCR mixes the brackets), optional volume before
# and after an optional "Supp."/"Suppl." marker, then SCR and the page
_SCR_ANY = re.compile(
    _NB
    + r"[\[(]?\s*((?:1[89]|20)\d{2})(?:\s*[\])\[]\s*|\s+|(?=\())"
    + _VOL
    + r"?\s*(SUPPL?\b\.?)?\s*"
    + _VOL
    + r"?\s*S\.?\s*C\.?\s*R\.?\s*(\d{1,4})"
    + _NA
    + r"(?!\s+\d)",  # "SCR 7 46": a page split by OCR, ambiguous
    re.IGNORECASE,
)

# OCR reads "]" after a year as "1": "[20151 9 SCR 890"
_OCR_YEAR_BRACKET = re.compile(r"([\[(]\s*(?:1[89]|20)\d{2})1(?=\s+\d)")


def scr_canonical(text: str) -> str | None:
    """The canonical SCR string of the first SCR cite in `text`, else None.

    Rewrites the printed variant to "[year] [SUPP. ]vol SCR page" and lets
    `nyaya.link.aliases.canonical_citation` produce the canonical string.
    """
    text = _OCR_YEAR_BRACKET.sub(lambda m: m.group(1) + "]", text)
    for m in _SCR_ANY.finditer(text):
        year, supp = m.group(1), m.group(4)
        vol = m.group(2) or m.group(3) or m.group(5) or m.group(6)
        if vol is None:
            continue  # "[1957] SCR 953": no volume, no canonical form
        form = f"[{year}] {'SUPP. ' if supp else ''}{int(vol)} SCR {int(m.group(7))}"
        canon = canonical_citation(form)
        if canon is not None and canon.startswith("scr:"):
            return canon
    return None


def neutral_canonical(text: str) -> str | None:
    for _span, kind, canon in find_citations(text):
        if kind == "neutral":
            return canon
    return None


# --- treatments ---------------------------------------------------------------------


def normalize_treatment(text: str) -> str:
    """Lowercase, spaces collapsed, OCR and spelling variants of the common ones fixed."""
    t = re.sub(r"\s+", " ", text.strip().strip(".,;:").strip()).lower()
    letters = re.sub(r"[^a-z]", "", t)
    if re.fullmatch(r"r?eferr?e[a-z]{0,2}to|r?eferr?ed", letters):
        return "referred to"
    if re.fullmatch(r"rel[il]ed(on|upon)?", letters):
        return "relied on"
    if re.fullmatch(r"he\w?dinapplicable", letters):
        return "held inapplicable"
    if letters == "dsitinguished":
        return "distinguished"
    if letters == "approved":
        return "approved"
    return t


# --- Era D: "Case Law Cited" --------------------------------------------------------

_D_HEAD = re.compile(r"^[ \t]*Case Law Cited[ \t]*$", re.IGNORECASE | re.MULTILINE)
_D_END = re.compile(
    r"^\s*(?:List of\b|Books\s*(?:and|&)\s*Periodical|Other References|Case Arising From"
    r"|Appearances for Parties|Judgment\s*/\s*Order of the Supreme Court"
    r"|Headnotes|Issue for Consideration|Other Case Details)",
    re.IGNORECASE,
)
# the page's "* Author" footnote, printed inside the list at a page break
_D_FOOTNOTE = re.compile(r"^\s*\*\s*Author\s*$", re.IGNORECASE)
# "<en dash> relied on.": a spaced dash (not "Co-op."), a short lowercase phrase
# with no " v" party marker, then a full stop before a space or the block's end.
_DASH = r"[\u2013\u2014-]"  # en dash, em dash, hyphen (re escapes)
_D_TREAT = re.compile(
    rf"(?:\s+{_DASH}\s*|\s*{_DASH}\s+)"
    r"(?P<t>[A-Za-z][a-z]+(?:[ ,]+(?!v\b|vs\b)[a-z]+){0,6})\s*(?:\.(?=\s|$)|$)"
)
# where the citation part of an entry starts
_CITE_START = re.compile(
    r"[\[(]\s*(?:1[6-9]|20)\d{2}\s*[\])]"
    r"|\bAIR\b"
    r"|\bILR\b"
    r"|(?<=[\s,])(?:1[6-9]|20)\d{2}\s+(?:INSC|SCC|SCR|Supp|Cr|\(\d)"
)


def _d_block(text: str) -> str | None:
    m = _D_HEAD.search(text)
    if not m:
        return None
    lines: list[str] = []
    for line in text[m.end() :].split("\n"):
        if _D_END.match(line):
            break
        if _D_FOOTNOTE.match(line):
            continue
        lines.append(line.strip())
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


# An opinion heading glued to the first name of a list split by opinion:
# "In the judgment of B.R. Gavai, J. E.V. Chinnaiah v. ...", "Per X, J.: ...".
_OPINION_PREFIX = re.compile(
    r"^(?:In the (?:order|judge?ment|opinion) of|Per)\s.+?,\s*(?:CJI|JJ?)\b\.?"
    r"(?:\s*\([^)]*\))?\s*:?\s*",
    re.IGNORECASE,
)


def _split_entry(entry: str) -> tuple[str | None, str]:
    """(case name, citation) of one Era D entry."""
    m = _CITE_START.search(entry)
    if m is None or m.start() == 0:
        return (entry or None, "") if m is None else (None, entry)
    name = entry[: m.start()].rstrip(" ,:;")
    name = re.sub(r"\s*,?\s*reported in$", "", name, flags=re.IGNORECASE)
    name = _OPINION_PREFIX.sub("", name)
    return name or None, entry[m.start() :].strip()


def _parse_d(block: str) -> list[CitedEntry]:
    groups: list[tuple[str, str | None]] = []
    pos = 0
    for m in _D_TREAT.finditer(block):
        groups.append((block[pos : m.start()], normalize_treatment(m.group("t"))))
        pos = m.end()
    if block[pos:].strip():
        groups.append((block[pos:], None))
    out: list[CitedEntry] = []
    for body, treatment in groups:
        for raw in body.split(";"):
            entry = raw.strip(" .;,")
            if not entry:
                continue
            name, cite = _split_entry(entry)
            out.append(
                CitedEntry(
                    ordinal=len(out),
                    case_name=name,
                    citation=cite,
                    scr_norm=scr_canonical(cite) if cite else None,
                    neutral_norm=neutral_canonical(cite) if cite else None,
                    treatment=treatment,
                    para=None,
                )
            )
    return out


# --- Era C: "Case Law Reference" ----------------------------------------------------

_C_HEAD = re.compile(
    r"^[^\w\n]{0,6}(?:[A-H]\s+)?Case Law References?\b[^\n]*$", re.IGNORECASE | re.MULTILINE
)
_C_TREATMENTS = (
    r"r?eferr?e\w{0,2}\s*to|referred|rel[il]ed(?:\s*(?:on|upon))?|followed|distinguished"
    r"|held\s+(?:not\s+)?(?:in)?applicable|held\s+(?:not\s+)?good\s+law|disapproved"
    r"|approved|overruled|explained|affirmed|doubted|considered|discussed|cited"
    r"|per\s+incuriam|reversed|clarified|upheld|not\s+applicable"
    r"|h\W?e\W?\S?\W?d\s+inapplicable|app\W?roved"
)
_C_ROW = re.compile(
    r"^(?P<cite>.*?[\w\])])[\s.,'\"·]*\b(?P<t>" + _C_TREATMENTS + r")\b\.?"
    r"(?P<rest>.*)$",
    re.IGNORECASE,
)
_C_PARA = re.compile(r"\bparas?\s*\.?\s*(?P<p>\d[\w().,&\s-]*)", re.IGNORECASE)
_C_PARA_MORE = re.compile(r"^[\d\s,&()ivx.and-]+$", re.IGNORECASE)
_C_END = re.compile(
    r"APPELLATE|ORIGINAL\s+JURISDICTION|JURISDICTION\s*:|^\s*From the|^\s*WITH\b",
    re.IGNORECASE,
)

# lines inside the table that are not entries: an opinion's sub-heading
# ("Per Banumathi, J.:", "In the Judgment of R.F. NARIMAN, J. (for himself and"),
# a running page header ("[2011] 1 S.C.R", "VEER SINGH v. STATE OF U.P.")
_C_SKIP = re.compile(
    r"^(?:Per\b|In the (?:Judgment|Opinion)\b|Judgment (?:by|of)\b)"
    r"|\bCJI\.?\s*$"
    r"|\bJJ?\.\s*\)?\s*:?\s*$"
    r"|^\W*\[\d{4}\]\s*\d+\s*S\.?\s*C\.?\s*R\b\W*$"
    r"|^[A-Z0-9 .,&@'()/-]+ (?:v|vs|V|VS)\.? [A-Z0-9 .,&@'()/-]+$"
)


def _clean_para(p: str) -> str | None:
    p = re.sub(r"\s+", " ", p)
    p = re.sub(r"\s+\W*[A-H]$", "", p)  # a margin letter: ' B', ' .B'
    p = re.sub(r"[^\w)]+$", "", p)  # trailing junk: '"', '!', ','
    return p.strip() or None


def _wrap_sep(line: str) -> str | None:
    """ "," or " &" if a para list at the end of `line` continues on the next line."""
    s = line.rstrip()
    if s.endswith(","):
        return ","
    if s.endswith("&") or s.endswith(" and"):
        return " &"
    return None


def _parse_c(text: str) -> list[CitedEntry]:
    m = _C_HEAD.search(text)
    if not m:
        return []
    out: list[CitedEntry] = []
    misses = 0
    para_sep: str | None = None  # "," or "&" when a para list wraps to the next line
    for line in text[m.end() :].split("\n"):
        s = line.strip()
        if not s:
            continue
        if _C_END.search(s):
            break
        if _C_SKIP.search(s):
            continue
        row = _C_ROW.match(s)
        if row and re.search(r"\d", row.group("cite")):
            misses = 0
            cite = re.sub(r"\s+", " ", row.group("cite")).strip(" .,'\"·")
            pm = _C_PARA.search(row.group("rest"))
            para = _clean_para(pm.group("p")) if pm else None
            out.append(
                CitedEntry(
                    ordinal=len(out),
                    case_name=None,
                    citation=cite,
                    scr_norm=scr_canonical(cite),
                    neutral_norm=neutral_canonical(cite),
                    treatment=normalize_treatment(row.group("t")),
                    para=para,
                )
            )
            para_sep = _wrap_sep(s) if para is not None else None
            continue
        if out and para_sep and _C_PARA_MORE.match(s):
            prev = out[-1]
            more = _clean_para(f"{prev.para}{para_sep} {s}")
            out[-1] = CitedEntry(**{**prev.__dict__, "para": more})
            para_sep = _wrap_sep(s)
            continue
        misses += 1
        if len(s) > 12 or misses >= 2:
            break
    return out


# --- entry point --------------------------------------------------------------------


def parse_cited(clean_text: str | None) -> list[CitedEntry]:
    """Cited cases of one judgment, in printed order; [] if there is no list."""
    if not clean_text:
        return []
    block = _d_block(clean_text)
    if block is not None:
        return _parse_d(block)
    return _parse_c(clean_text)
