"""
Helper functions to load dataset dataframes
"""

from __future__ import annotations
import os
from pathlib import Path
import pandas as pd

# Global variable that resolves the data 
DATA_DIR = Path(
    os.environ.get(
        "PROTEST_DATA_DIR",
        Path(__file__).resolve().parent.parent / "data_and_articles",
    )
)
# Data files as given, and intermediate results we produce.
ORIGINAL_DIR = DATA_DIR / "original"
PREPROCESSED_DIR = DATA_DIR / "preprocessed"

def _read_csv(
    path: str | Path,
    expected_columns: list[str],
    int_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    # Only "NA" and empty cells are missing (not pandas' "None", "null", ...).
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=["NA", ""])
    missing = [c for c in expected_columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for col in int_columns:
        df[col] = pd.to_numeric(df[col]).astype("Int64")
    return df



def load_ccc(path: str | Path | None = None) -> pd.DataFrame:
    """CCC: one event per row. ``claims`` is comma-separated, other lists use ``;``."""

    CCC_COLUMNS = [
    "date", "locality", "type", "organizations", "participants",
    "claims", "size_text", "size_cat", "article_text",
    ]

    return _read_csv(path or ORIGINAL_DIR / "CCC.csv", CCC_COLUMNS, ("size_cat",))



def load_doca(path: str | Path | None = None) -> pd.DataFrame:
    """DOCA: several events can share one ``texte``; dates may be partial."""

    DOCA_COLUMNS = [
    "date_evenement", "where",
    "smoname1", "smoname2", "smoname3", "smoname4",
    "igrp1c1_libelle", "igrp1c2_libelle",
    "igrp2c1_libelle", "igrp2c2_libelle",
    "igrp3c1_libelle", "igrp3c2_libelle",
    "act1_libelle", "act2_libelle", "act3_libelle", "act4_libelle",
    "claim1_libelle", "claim2_libelle", "claim3_libelle",
    "partices_libelle", "police1", "texte",
    ]

    return _read_csv(path or ORIGINAL_DIR / "provided_DOCA.csv", DOCA_COLUMNS, ("police1",))


def load_glocon(path: str | Path | None = None) -> pd.DataFrame:
    """GLOCON: ``text`` is sentences joined by ``" [SEP] "``."""
    
    GLOCON_COLUMNS = ["etime", "place", "organizer", "participant", "text"]

    return _read_csv(path or ORIGINAL_DIR / "GLOCON.csv", GLOCON_COLUMNS)

