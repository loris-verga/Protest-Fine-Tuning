"""
Target of the model for one DOCA article, the JSON it must write

row_to_target builds it from one row of the split. We train on it and score against it.
closed_lists gives the labels allowed in the closed fields, which the prompt lists.
target_model gives the JSON schema that forces the format of the answers.
"""

from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, Field

# Only pandas and pydantic: this file also runs on the GPU machine, without the preprocessing code.

# Two-letter US postal codes (+ DC).
State = Literal[
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL",
    "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT",
    "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI",
    "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
]

# Labels of the partices codes 1-6, as written in provided_DOCA.csv.
PARTICES_LABELS = [
    "Small, few handful (1-9 people)",
    "Group, committee (10-49 people)",
    "Large, gathering (50-99 people)",
    "Hundreds, mass, mob (100-999 people)",
    "Thousands (1,000-9,999 people)",
    "Tens of thousands (10,000 or more people)",
]


def closed_lists(df: pd.DataFrame) -> dict[str, list[str]]:
    """Labels allowed for each coded field: the labels found in ``df`` (all of doca_preprocessed_single_event.csv, the answer
    space, as in the codebook). Participant sizes from small to large."""

    def labels(cols: list[str]) -> list[str]:
        return sorted(df[cols].stack().dropna().unique())

    return {
        "initiating_groups": labels([f"igrp{g}c{c}_libelle" for g in range(1, 4) for c in (1, 2)]),
        "activities": labels([f"act{i}_libelle" for i in range(1, 5)]),
        "claims": labels([f"claim{i}_libelle" for i in range(1, 4)]),
        "participants": list(PARTICES_LABELS),
    }


def target_model(df: pd.DataFrame) -> type[BaseModel]:
    """Pydantic model of the target, with the closed lists of ``df``. Its JSON schema (``.model_json_schema()``)
    forces the output of the model."""

    # Literal built at runtime from the labels of df: pydantic accepts it, a type checker cannot know the values.
    lists = {field: Literal[tuple(labels)] for field, labels in closed_lists(df).items()}  # ty: ignore[invalid-type-form]
    Group, Activity, Claim, Size = (lists[f] for f in ("initiating_groups", "activities", "claims", "participants"))

    class Date(BaseModel):
        year: int | None
        month: Annotated[int, Field(ge=1, le=12)] | None
        day: Annotated[int, Field(ge=1, le=31)] | None

    class Location(BaseModel):
        state: State | None
        city: str | None
        venue: str | None

    class InitiatingGroup(BaseModel):
        main: Group
        secondary: Group | None

    # Every field is required: the model always writes it, null or [] when the article does not say.
    # Maximum lengths are the DOCA columns (smoname1-4, igrp1-3, act1-4, claim1-3); every event has a claim.
    class Target(BaseModel):
        event_date: Date
        location: Location
        organizations: list[str] = Field(max_length=4)
        initiating_groups: list[InitiatingGroup] = Field(max_length=3)
        activities: list[Activity] = Field(max_length=4)
        claims: list[Claim] = Field(min_length=1, max_length=3)
        participants: Size | None
        police: bool

    return Target


def _value(row: pd.Series, col: str):
    return None if pd.isna(row[col]) else row[col]


def _items(row: pd.Series, cols: list[str]) -> list[str]:
    return [row[col] for col in cols if pd.notna(row[col])]


def row_to_target(row: pd.Series) -> dict:
    """One row of ``load_split("doca")`` -> the JSON the model must write (missing: None or empty list)."""

    # Up to 3 initiating groups, each with a main characteristic and maybe a secondary one (female students).
    groups = [{"main": row[f"igrp{g}c1_libelle"], "secondary": _value(row, f"igrp{g}c2_libelle")}
              for g in range(1, 4) if pd.notna(row[f"igrp{g}c1_libelle"])]
    return {
        "event_date": {part: None if pd.isna(row[part]) else int(row[part]) for part in ("year", "month", "day")},
        "location": {part: _value(row, part) for part in ("state", "city", "venue")},
        "organizations": _items(row, [f"smoname{i}" for i in range(1, 5)]),
        "initiating_groups": groups,
        "activities": _items(row, [f"act{i}_libelle" for i in range(1, 5)]),
        "claims": _items(row, [f"claim{i}_libelle" for i in range(1, 4)]),
        "participants": _value(row, "partices_libelle"),
        "police": bool(row["police1"]),
    }
