"""Cited-case parsing (nyaya.link.cited) on blocks copied from real judgments."""

import pytest

from nyaya.link.cited import (
    normalize_treatment,
    parse_cited,
    scr_canonical,
)

DASH = "–"  # the en dash the SCR prints before a treatment

# 2025_1_781_803 (Era D), middle trimmed
ERA_D = f"""to be filed. [Para 44]
Case Law Cited
Kunhayammed v. State of Kerala [2000] Supp. 1 SCR 538 : (2000)
6 SCC 359; Chandi Prasad v. Jagdish Prasad [2004] Supp. 4 SCR
942 : (2004) 8 SCC 724; Shanthi v. T.D. Vishwanathan (2019) 11
SCC 419 : (2019) 4 SCC (Civ) 787; Mahanth Ram Das v. Ganga Das
[1961] 3 SCR 763 : AIR 1961 SC 882 {DASH} relied on.
Prem Jeevan v. K.S. Venkata Raman and Another (2017) 11 SCC
57 {DASH} held inapplicable.
Chanda (dead) through Lrs. v. Rattni and Anr. [2007] 4 SCR 402 :
(2007) 14 SCC 26; Surinder Pal Soni v. Sohan Lal (Dead) through
Legal Representatives [2019] 9 SCR 1036 : (2020) 15 SCC 771 {DASH} referred to.
Commissioner of Income Tax, Bombay v. Tejaji Farasram, AIR
1954 BOM 93; Commissioner of Income Tax, Bombay v. Amritlal
Bhogilal & Co. (1958) 34 ITR 130 {DASH} referred to.
List of Acts
Specific Relief Act, 1963; Specific Relief Act, 1877.
"""

# 2024_3_1051_1140 (Era D): Suppl., High Court cites, a wrapped treatment
ERA_D_2 = f"""Case Law Cited
Mafatlal Industries Ltd. & Ors. v. Union of India [1996]
Suppl. 10 SCR 585 : (1997) 5 SCC 536 {DASH} followed.
Hindustan Petroleum Corp. Ltd. v. Union of India
(2018) 17 SCC 729; Rajasthan State Electricity Board v. Union
of India [2008] 7 SCR 1025 : (2008) 5 SCC 632 {DASH}
referred to.
Shah Raichand Amulakh v. Union of India & Ors.
reported in (1971) 12 GLR 93; J.K. Lakshmi
Cement Ltd. v. General Manager & Anr. (2014) SCC
OnLine Raj 2340 {DASH} referred to.
Books and Periodicals Cited
Black's Law Dictionary, 4th Edn., 1968 at Pg. 1610 {DASH} referred to.
"""

# 2025_3_890_896 (Era D): neutral citations beside SCR
ERA_D_NEUTRAL = f"""Case Law Cited
Zonal Manager, Central Bank of India v. Devi Ispat Limited and Others,
2010 INSC 462 : [2010] 9 SCR 417 : (2010) 11 SCC 186; Navjyoti Co-op.
Group Housing Society v. Union of India (1992) 4 SCC 477 {DASH} referred to.
* Author
List of Acts
"""

# 2022_2_969_989 and 2021_7_634_648 (Era C)
ERA_C = """State of Gujarat and Others (2011) 7
SCC 59 : [2011] (8) SCR 815 - referred to.
Case Law Reference
[2007] (9) SCR 1113 referred to Para 27
[1990] (3) Suppl. SCR 259 referred to Para 28
[1993] 2 Suppl. SCR 376 relied on Para 4.3
(2009) 14 sec 201 relied on Para 16
CRIMINAL APPELLATE JURISDICTION: Criminal Appeal No.
429 of 2022.
"""

# 2011_15_336_385, 2011_1_545_555, 2018_4_1_254 (Era C): wrapped paras, OCR noise,
# an opinion sub-heading and a running page header inside the table
ERA_C_NOISY = """Case Law Reference:
Judgment of Dipak Misra, CJI
2009 (15) SCR 1 referretl to Para 11
1994 (6) Suppl. SCR 566 relied on Paras 26, 27,
28
[2011] 1 S.C.R
2000 (5) Suppl. SCR 244 relied on para 13
·H
2008 (6) SCR 456 Relied on. Para 14 .B
2011 (3) SCR 7 46 referred to Para 2
CIVIL APPELLATE JURISDICTION : Civil Appeal No.
"""


def test_era_d_groups_names_and_treatments():
    got = parse_cited(ERA_D)
    assert [e.ordinal for e in got] == list(range(9))
    assert [e.case_name for e in got[:4]] == [
        "Kunhayammed v. State of Kerala",
        "Chandi Prasad v. Jagdish Prasad",
        "Shanthi v. T.D. Vishwanathan",
        "Mahanth Ram Das v. Ganga Das",
    ]
    assert {e.treatment for e in got[:4]} == {"relied on"}
    assert got[0].citation == "[2000] Supp. 1 SCR 538 : (2000) 6 SCC 359"
    assert got[0].scr_norm == "scr:2000:s1:538"
    assert got[1].scr_norm == "scr:2004:s4:942"
    assert got[2].scr_norm is None  # SCC only
    assert got[3].scr_norm == "scr:1961:3:763"
    assert (got[4].case_name, got[4].treatment) == (
        "Prem Jeevan v. K.S. Venkata Raman and Another",
        "held inapplicable",
    )
    assert got[6].case_name == "Surinder Pal Soni v. Sohan Lal (Dead) through Legal Representatives"
    assert got[6].scr_norm == "scr:2019:9:1036"
    assert got[7].case_name == "Commissioner of Income Tax, Bombay v. Tejaji Farasram"
    assert got[7].citation == "AIR 1954 BOM 93"
    assert got[8].treatment == "referred to"
    assert all(e.para is None for e in got)


def test_era_d_suppl_high_court_and_block_end():
    got = parse_cited(ERA_D_2)
    assert [e.treatment for e in got] == ["followed"] + ["referred to"] * 4
    assert got[0].scr_norm == "scr:1996:s10:585"
    assert got[2].scr_norm == "scr:2008:7:1025"
    assert got[3].case_name == "Shah Raichand Amulakh v. Union of India & Ors."
    assert got[3].citation == "(1971) 12 GLR 93"
    assert got[4].citation == "(2014) SCC OnLine Raj 2340"
    assert not any("Black" in (e.case_name or "") for e in got)  # next heading ends it


def test_era_d_neutral_cite_hyphenated_name_and_footnote():
    got = parse_cited(ERA_D_NEUTRAL)
    assert len(got) == 2
    assert got[0].neutral_norm == "insc:2010:462"
    assert got[0].scr_norm == "scr:2010:9:417"
    assert got[1].case_name == "Navjyoti Co-op. Group Housing Society v. Union of India"
    assert got[1].treatment == "referred to"


def test_era_c_table():
    got = parse_cited(ERA_C)
    assert [(e.citation, e.scr_norm, e.treatment, e.para) for e in got] == [
        ("[2007] (9) SCR 1113", "scr:2007:9:1113", "referred to", "27"),
        ("[1990] (3) Suppl. SCR 259", "scr:1990:s3:259", "referred to", "28"),
        ("[1993] 2 Suppl. SCR 376", "scr:1993:s2:376", "relied on", "4.3"),
        ("(2009) 14 sec 201", None, "relied on", "16"),
    ]
    assert all(e.case_name is None for e in got)


def test_era_c_noise_wrapped_paras_and_ocr():
    got = parse_cited(ERA_C_NOISY)
    assert [(e.scr_norm, e.treatment, e.para) for e in got] == [
        ("scr:2009:15:1", "referred to", "11"),
        ("scr:1994:s6:566", "relied on", "26, 27, 28"),
        ("scr:2000:s5:244", "relied on", "13"),
        ("scr:2008:6:456", "relied on", "14"),
        (None, "referred to", "2"),  # "SCR 7 46": page split by OCR, left unlinked
    ]


def test_no_list():
    assert parse_cited(None) == []
    assert parse_cited("") == []
    assert parse_cited("Judgment\n1. Leave granted. Case Law Cited by counsel.") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[2011] (8) SCR 815", "scr:2011:8:815"),
        ("[1996] Suppl. 10 SCR 585", "scr:1996:s10:585"),
        ("[2000] Supp. 1 SCR 538", "scr:2000:s1:538"),
        ("[1990] (3) Suppl. SCR 259", "scr:1990:s3:259"),
        ("[1993] 2 Suppl. SCR 376", "scr:1993:s2:376"),
        ("2001 (1) Suppl. SCR 335", "scr:2001:s1:335"),
        ("2005 Suppl. (1) SCR 1", "scr:2005:s1:1"),
        ("2010 (9 ) SCR 942", "scr:2010:9:942"),
        ("(1966) 3 SCR 352", "scr:1966:3:352"),
        ("(1998] 2 SCR 293", "scr:1998:2:293"),
        ("[20151 9 SCR 890", "scr:2015:9:890"),
        ("[2019] 3 SCR 411 : (2019) 4 SCC 376", "scr:2019:3:411"),
        ("[1957] SCR 953", None),  # no volume
        ("(2009) 8 SCC 751", None),
        ("2011 (3) SCR 7 46", None),
    ],
)
def test_scr_canonical(text, expected):
    assert scr_canonical(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Relied on.", "relied on"),
        ("relied upon", "relied on"),
        ("referretl to", "referred to"),
        ("referredto", "referred to"),
        ("~eferred to", "referred to"),
        ("he:d inapplicable", "held inapplicable"),
        ("dsitinguished", "distinguished"),
        ("held  not   applicable", "held not applicable"),
    ],
)
def test_normalize_treatment(text, expected):
    assert normalize_treatment(text) == expected


@pytest.mark.parametrize(
    ("heading", "name"),
    [
        ("In the judgment of B.R. Gavai, J. ", "E.V. Chinnaiah v. State of Andhra Pradesh"),
        ("In the Order of Pankaj Mithal, J. ", "Arvind Kejriwal v. Directorate of Enforcement"),
        ("In the judgment of Sanjiv Khanna, CJI ", "Shilpa Sailesh v. Varun Sreenivasan"),
        ("In the judgement of Surya Kant, J: ", "Arnesh Kumar v. State of Bihar"),
        ("In the judgment of Dipankar Datta, J. (Concurring) ", "Daryao v. State of U.P."),
    ],
)
def test_opinion_heading_is_not_part_of_the_case_name(heading, name):
    text = f"Case Law Cited\n{heading}{name} [2024] 7 SCR 2363 – relied on.\nList of Acts\n"
    entries = parse_cited(text)
    assert [e.case_name for e in entries] == [name]
