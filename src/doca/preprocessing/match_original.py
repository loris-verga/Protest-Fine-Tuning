"""
Match the rows of provided_DOCA.csv (load_doca) to their event in the original DOCA (downloaded_DOCA.csv),
to get back columns the provided file dropped (e.g. particex, the exact number of participants).

Candidates: same ``where`` and same event date, both copied as is from the original.
Best candidate: the most fields that agree among smoname1-4, partices, police1 and the number of activities,
plus how much of the original title is found at the start of the article (OCR errors, so not an exact test).
Checked once: the act labels of every row with one best candidate are the labels of its act codes (act labels are not used to match).
Run from the repo root to print the statistics:  uv run python -m src.doca.preprocessing.match_original
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from src.data_loading import ORIGINAL_DIR, load_doca

# Labels of the partices codes, as written in provided_DOCA.csv.
PARTICES_LABELS = {
    "1": "Small, few handful (1-9 people)",
    "2": "Group, committee (10-49 people)",
    "3": "Large, gathering (50-99 people)",
    "4": "Hundreds, mass, mob (100-999 people)",
    "5": "Thousands (1,000-9,999 people)",
    "6": "Tens of thousands (10,000 or more people)",
}


def load_original_doca(path: str | Path | None = None) -> pd.DataFrame:
    """Original DOCA: one event per row (eventid), codes kept as strings."""

    return pd.read_csv(path or ORIGINAL_DIR / "downloaded_DOCA.csv",
                       dtype=str, keep_default_na=False, na_values=["NA", ""])


def _event_date(year, month, day) -> str:
    """Event date written like date_evenement ("YYYY-MM-DD", "YYYY-MM", "YYYY"), "" when unknown."""

    parts = []
    for part in (year, month, day):
        if pd.isna(part):
            break
        parts.append(part.zfill(2) if parts else part)
    return "-".join(parts)


def _letters(text) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower()) if isinstance(text, str) else ""


def _title_found(title, text) -> float:
    """Share of the title's letters found in order at the start of the article (0-1)."""

    title = _letters(title)
    if not title:
        return 0.0
    blocks = SequenceMatcher(None, title, _letters(text)[:400], autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks) / len(title)


def match_original(df: pd.DataFrame, original: pd.DataFrame | None = None) -> pd.Series:
    """Rows of ``load_doca()`` as given -> eventid of their original event; NA without candidate or on a tie."""

    original = load_original_doca() if original is None else original

    def place(where: pd.Series) -> pd.Series:
        # Spaces collapsed ("SUBURB  NEAR LA" in the original, row 359); "" so that missing places match.
        return where.str.split().str.join(" ").fillna("")

    orig = original.assign(
        where=place(original["where"]),
        date=[_event_date(*parts) for parts in zip(original["evyy"], original["evmm"], original["evdd"])],
    )
    rows = df.reset_index(names="row").assign(where=place(df["where"]).values,
                                              date=df["date_evenement"].fillna("").values)
    pairs = rows.merge(orig, on=["where", "date"], suffixes=("", "_orig"))

    def same(a: pd.Series, b: pd.Series) -> pd.Series:
        return a.astype("string").fillna("") == b.astype("string").fillna("")

    smo = pd.concat([same(pairs[f"smoname{i}"], pairs[f"smoname{i}_orig"]) for i in range(1, 5)], axis=1)
    n_acts = pairs[[f"act{i}_libelle" for i in range(1, 5)]].notna().sum(axis=1)
    n_acts_orig = pairs[[f"act{i}" for i in range(1, 5)]].notna().sum(axis=1)
    pairs["score"] = (
        smo.all(axis=1).astype(int)
        + same(pairs["partices_libelle"], pairs["partices"].map(PARTICES_LABELS))
        + same(pairs["police1"], pairs["police1_orig"])
        + (n_acts == n_acts_orig)
        + [_title_found(title, text) for title, text in zip(pairs["title"], pairs["texte"])]
    )

    best = pairs[pairs["score"] == pairs.groupby("row")["score"].transform("max")]
    # Two best candidates: events of one article that these fields cannot tell apart.
    best = best.drop_duplicates("row", keep=False)
    return best.set_index("row")["eventid"].reindex(df.index)


def main() -> None:
    df = load_doca()
    eventids = match_original(df)
    print(f"{eventids.notna().sum()} / {len(df)} rows matched to one original event")
    print("not matched (no candidate or tie):", eventids[eventids.isna()].index.tolist())


if __name__ == "__main__":
    main()
