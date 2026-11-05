"""
Helper functions to preprocess the DOCA dataframe
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_loading import PREPROCESSED_DIR
from src.doca.preprocessing.match_original import load_original_doca, match_original

########################################
# Original event
########################################

def add_eventid(df: pd.DataFrame) -> pd.DataFrame:
    """Add eventid, the id of each row's event in the original DOCA, as first column. Use first, on ``load_doca()`` as given.

    provided_DOCA.csv dropped some columns of the original (particex, publication date): eventid gives them back.
    """

    df = df.copy()
    df.insert(0, "eventid", match_original(df))
    return df


########################################
# Hand fixes
########################################

# Each fix was decided after reading the article
# (row, column) -> (value as given, fixed value), None = missing. Rows are the index of load_doca().
DOCA_FIXES = {
    # Second characteristic equal to the first one.
    (94, "igrp1c2_libelle"): ("Social Movement Actors", None),
    # Code 1713: label replaced by an article title, like 1400 and 1350 (official claims list).
    (418, "claim1_libelle"): ("Indian Hunting Rights Ignite a Wisconsin", "Historical Grievances, Anti-Land Seizures"),
    (741, "claim1_libelle"): ("Indian Hunting Rights Ignite a Wisconsin", "Historical Grievances, Anti-Land Seizures"),
    # Code 2022: "non-Latino" says the opposite of the official label (articles on Puerto Ricans and Cubans).
    (229, "claim2_libelle"): ("Other movement on behalf of non-Latino group", "Other movement on behalf of non-Mexican Latino Group"),
    (391, "claim1_libelle"): ("Other movement on behalf of non-Latino group", "Other movement on behalf of non-Mexican Latino Group"),
    # Code 2510 in the original DOCA (its only use), never turned into a label.
    (667, "claim2_libelle"): (None, "English-Only"),
    # Coder error (eventid 9109029): "Local police officers and Federal marshals arrested 95 abortion protesters".
    (447, "police1"): (0, 1),
}

# Articles removed because a coding error makes the target wrong: row -> start of the text, to check the row.
DOCA_DROPS = {
    # Nissan ad (eventid 9001049): act1-4 left empty, although the coder's own `what` says LETTER WRITING CAMPAIGN.
    754: "THE MEDIA BUSINESS Groups Protest Nissan Ad",
}


def patch_doca(df: pd.DataFrame) -> pd.DataFrame:
    """Apply DOCA_FIXES and remove DOCA_DROPS, on ``load_doca()`` as given."""

    df = df.copy()
    # Check each value first, so a fix never lands on the wrong row.
    for (row, col), (old, new) in DOCA_FIXES.items():
        value = df.at[row, col]
        if (pd.isna(value) and old is not None) or (pd.notna(value) and value != old):
            raise ValueError(f"row {row} {col}: expected {old!r}, found {value!r}")
        df.at[row, col] = new
    for row, start in DOCA_DROPS.items():
        if not df.at[row, "texte"].startswith(start):
            raise ValueError(f"row {row}: text does not start with {start!r}")
    # Rows are removed, not renumbered: the other rows keep their index.
    return df.drop(index=list(DOCA_DROPS))


########################################
# Single-event articles
########################################

def single_event_articles(df: pd.DataFrame, text_col: str = "texte") -> pd.DataFrame:
    """Keep articles coded as exactly one event (one row per article text)."""

    # Rows identical but for eventid are one event coded twice
    df = df.drop_duplicates(df.columns.drop("eventid", errors="ignore"))
    # keep=False flags every row whose text appears more than once.
    return df[~df.duplicated(text_col, keep=False)]



########################################
# Date preprocessing
########################################

def split_date(df: pd.DataFrame, col: str = "date_evenement") -> pd.DataFrame:
    """Replace ``col`` ("YYYY-MM-DD", "YYYY-MM", "YYYY" or NA) by year, month, day."""

    # Closed sets of allowed values; missing parts stay NaN.
    MONTH_DTYPE = pd.CategoricalDtype(categories=range(1, 13))
    DAY_DTYPE = pd.CategoricalDtype(categories=range(1, 32))

    dates = df[col].dropna()
    bad = dates[~dates.str.fullmatch(r"\d{4}(-\d{2}){0,2}")]
    if not bad.empty:
        raise ValueError(f"{col}: unexpected date format {bad.unique().tolist()}")

    # Shorter dates give fewer parts; reindex fills the missing ones with NaN.
    parts = df[col].str.split("-", expand=True).reindex(columns=range(3))
    parts = parts.apply(pd.to_numeric).astype("Int64")

    out = pd.DataFrame({
        "year": parts[0],
        "month": parts[1].astype(MONTH_DTYPE),
        "day": parts[2].astype(DAY_DTYPE),
    })
    if out["month"].isna().gt(parts[1].isna()).any() or out["day"].isna().gt(parts[2].isna()).any():
        raise ValueError(f"{col}: month or day out of range")

    return pd.concat([out, df.drop(columns=col)], axis=1)


def add_publication_date(df: pd.DataFrame) -> pd.DataFrame:
    """Add publication_date ("YYYY-MM-DD"), the day the NYT published the article, from the original DOCA, before texte.
    """

    original = load_original_doca()
    parts = original[["rptyy", "rptmm", "rptdd"]].apply(pd.to_numeric).set_axis(["year", "month", "day"], axis=1)
    dates = pd.to_datetime(parts, errors="coerce").dt.strftime("%Y-%m-%d").set_axis(original["eventid"])

    df = df.copy()
    df.insert(list(df.columns).index("texte"), "publication_date", df["eventid"].map(dates).astype("str"))
    return df


########################################
# Where normalization
########################################

def add_normalized_where(df: pd.DataFrame, path: str | Path | None = None) -> pd.DataFrame:
    """Add venue, city, state from the mapping written by ``normalize_where_LLM.py``."""

    mapping = pd.read_csv(path or PREPROCESSED_DIR / "doca_where_normalized.csv",
                          dtype=str, keep_default_na=False, na_values=[""])
    missing = set(df["where"].dropna()) - set(mapping["where"])
    if missing:
        raise ValueError(f"{len(missing)} labels not normalized yet, run src/doca/preprocessing/normalize_where_LLM.py")
    return df.join(mapping.set_index("where"), on="where")


########################################
# Organizations (smoname1-4)
########################################

def clean_smonames(df: pd.DataFrame) -> pd.DataFrame:
    """Hand fixes of smoname1-4: split cells with two organizations, garbage -> NaN."""

    cols = [f"smoname{i}" for i in range(1, 5)]
    # Found by hand in DOCA.
    splits = {"LOCAL 100 AND LOCAL 1199 OF DRUG, HOSPITAL AND HEALTH CARE EMPLOYEES UNION":
              ["LOCAL 100", "LOCAL 1199 OF DRUG, HOSPITAL AND HEALTH CARE EMPLOYEES UNION"]}
    garbage = {"N", "A"}

    def clean_row(names: pd.Series) -> list[str]:
        out = []
        for name in names.dropna().str.strip():
            out += splits.get(name, [name])
        return [name for name in out if name not in garbage]

    names = df[cols].apply(clean_row, axis=1)
    if names.str.len().max() > len(cols):
        raise ValueError("more organizations than smoname columns after splitting")

    df = df.copy()
    df[cols] = _lists_to_columns(names, df[cols])
    return df


def add_normalized_smonames(df: pd.DataFrame, path: str | Path | None = None) -> pd.DataFrame:
    """Replace smoname1-4 by the organization names written by ``normalize_smonames_LLM.py``."""

    cols = [f"smoname{i}" for i in range(1, 5)]
    mapping = pd.read_csv(path or PREPROCESSED_DIR / "doca_smo_normalized.csv",
                          dtype=str, keep_default_na=False, na_values=[""])
    # No match from the LLM: keep the coded name.
    mapping["canonical"] = mapping["canonical"].fillna(mapping["smoname"])
    # A cell with two organizations has two rows in the CSV.
    mapping = mapping.groupby("smoname")["canonical"].agg(list)
    missing = set(df[cols].stack().dropna()) - set(mapping.index)
    if missing:
        raise ValueError(f"{len(missing)} names not normalized yet, run src/doca/preprocessing/normalize_smonames_LLM.py")

    def normalize_row(names: pd.Series) -> list[str]:
        out = [org for name in names.dropna() for org in mapping[name]]
        # Two coded names can give the same organization (index 475 codes DREDF twice): keep it once.
        return list(dict.fromkeys(out))

    names = df[cols].apply(normalize_row, axis=1)
    if names.str.len().max() > len(cols):
        raise ValueError("more organizations than smoname columns after normalizing")

    df = df.copy()
    df[cols] = _lists_to_columns(names, df[cols])
    return df


def _lists_to_columns(lists: pd.Series, like: pd.DataFrame) -> pd.DataFrame:
    """Lists of different lengths -> columns named and typed like ``like``, padded with missing values."""

    frame = pd.DataFrame(lists.tolist(), index=lists.index).reindex(columns=range(like.shape[1]))
    # Keep the dtype of the input columns: astype("str") writes the padding None as "None" with pandas 2.
    return frame.set_axis(like.columns, axis=1).astype(like.dtypes.to_dict())


########################################
# Activities (act1-4)
########################################

def clean_acts(df: pd.DataFrame) -> pd.DataFrame:
    """act1-4: "Missing activity" -> NaN, each activity once, activities moved to the left."""

    cols = [f"act{i}_libelle" for i in range(1, 5)]
    # Code 99, same meaning as an empty act1 in the original DOCA: no activity described beyond the form of the event.
    missing = "Missing activity"
    # dropna and dict.fromkeys remove the gaps and the duplicates (row 138), in order.
    acts = df[cols].apply(lambda row: list(dict.fromkeys(a for a in row.dropna() if a != missing)), axis=1)

    df = df.copy()
    df[cols] = _lists_to_columns(acts, df[cols])
    return df


########################################
# Participants (partices)
########################################

# Labels of the partices codes 1-6, as written in provided_DOCA.csv.
PARTICES_LABELS = [
    "Small, few handful (1-9 people)",
    "Group, committee (10-49 people)",
    "Large, gathering (50-99 people)",
    "Hundreds, mass, mob (100-999 people)",
    "Thousands (1,000-9,999 people)",
    "Tens of thousands (10,000 or more people)",
]


def fill_partices(df: pd.DataFrame) -> pd.DataFrame:
    """Fill partices_libelle with the category of the exact number of participants, taken from the original DOCA.

    Use after single_event_articles: two events of one article can become identical rows once filled
    (index 805/806: 300 landlords and "hundreds" of tenants), which it would then keep as one event.
    """

    # The coder writes the exact number (particex) or, only when the article is vague, a category (partices).
    # provided_DOCA.csv kept partices only, so most of its missing values are rows with an exact number.
    exact = pd.to_numeric(df["eventid"].map(load_original_doca().set_index("eventid")["particex"]))
    # Same ranges as the partices codes; 0 participants stays missing.
    category = pd.cut(exact, bins=[1, 10, 50, 100, 1000, 10000, float("inf")], right=False,
                      labels=PARTICES_LABELS)

    df = df.copy()
    df["partices_libelle"] = df["partices_libelle"].fillna(category.astype(df["partices_libelle"].dtype))
    return df


########################################
# Claims (claim1-3)
########################################

def fix_claim_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the labels of claim codes 1400 and 1350, replaced by article titles in provided_DOCA.csv."""

    # Real labels from the official DOCA claims list.
    fixes = {
        "14 are Arrested in Princeton Riot": "Other",
        "3-town garbage plan draws protests": "Not In My Backyard (NIMBY)",
    }
    cols = [f"claim{i}_libelle" for i in range(1, 4)]
    df = df.copy()
    df[cols] = df[cols].replace(fixes)
    return df


########################################
# Text
########################################

def remove_copyright_notice(df: pd.DataFrame) -> pd.DataFrame:
    """Remove "Blocked due to copyright. See full page image or microfilm.", left where a photo was removed."""

    # Three parts, as the OCR mixes them with the next column in 2 texts (index 182, 683); "Sec" is an OCR error.
    # The + removes consecutive parts in one go, so they leave a single space.
    notice = r"(?: *(?:Blocked due to copyright\.|Se[ce] full page image or|microfilm ?\.))+ *"
    df = df.copy()
    df["texte"] = df["texte"].str.replace(notice, " ", regex=True).str.strip()
    return df
