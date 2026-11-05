"""
Match the rows of provided_DOCA.csv (load_doca) to their event in the original DOCA (downloaded_DOCA.csv),
to get back columns the provided file dropped (e.g. particex, the exact number of participants).

Candidates: same ``where`` and same event date, both copied as is from the original.
Best candidate: the one whose title is found best at the start of the article (OCR errors, so not an exact test).
Checked once: also scoring the agreement of smoname1-4, partices, police1 and the number of activities gives the same matches;
the act labels of every row it matched without a tie are the labels of its act codes (act labels are not used to match).
Run from the repo root to print the statistics:  uv run python -m src.doca.preprocessing.match_original
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from src.data_loading import ORIGINAL_DIR, load_doca


def load_original_doca(path: str | Path | None = None) -> pd.DataFrame:
    """Original DOCA: one event per row (eventid), codes kept as strings."""

    return pd.read_csv(path or ORIGINAL_DIR / "downloaded_DOCA.csv",
                       dtype=str, keep_default_na=False, na_values=["NA", ""])


def _event_date(original: pd.DataFrame) -> pd.Series:
    """evyy, evmm, evdd written like date_evenement ("YYYY-MM-DD", "YYYY-MM" or "YYYY")."""

    month = ("-" + original["evmm"].str.zfill(2)).fillna("")
    day = ("-" + original["evdd"].str.zfill(2)).fillna("")
    return original["evyy"] + month + day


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
    """Rows of ``load_doca()`` as given -> eventid of their original event; NA without candidate."""

    original = load_original_doca() if original is None else original

    # Spaces collapsed ("SUBURB  NEAR LA" in the original, row 359).
    events = pd.DataFrame({"eventid": original["eventid"], "title": original["title"],
                           "where": original["where"].str.split().str.join(" "), "date": _event_date(original)})
    rows = pd.DataFrame({"row": df.index, "texte": df["texte"],
                         "where": df["where"].str.split().str.join(" "), "date": df["date_evenement"]})
    # merge also pairs missing places (or dates) with each other.
    pairs = rows.merge(events, on=["where", "date"])
    pairs["score"] = [_title_found(title, text) for title, text in zip(pairs["title"], pairs["texte"])]
    best = pairs.loc[pairs["score"] == pairs.groupby("row")["score"].transform("max"), ["row", "eventid"]]
    eventids = best.drop_duplicates("row", keep=False).set_index("row")["eventid"]

    # A tie: rows of one article, so with the same title, against the same events (13 times 2 rows, 4 times 3 rows).
    # The rows of an article follow the order of their eventids (all 74 articles with several rows matched),
    # so the i-th row gets the i-th event.
    tied = {}
    for row, ids in best[best.duplicated("row", keep=False)].groupby("row")["eventid"]:
        tied.setdefault(tuple(sorted(ids, key=int)), []).append(row)
    for ids, tied_rows in tied.items():
        if len(tied_rows) == len(ids):
            eventids = pd.concat([eventids, pd.Series(ids, index=sorted(tied_rows))])
    return eventids.reindex(df.index)


def main() -> None:
    df = load_doca()
    eventids = match_original(df)
    print(f"{eventids.notna().sum()} / {len(df)} rows matched to one original event")
    print("not matched (no candidate):", eventids[eventids.isna()].index.tolist())
    print("same event for two rows:", eventids[eventids.duplicated(keep=False)].index.tolist())


if __name__ == "__main__":
    main()
