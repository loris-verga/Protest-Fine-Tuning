"""
Target of the model for one CCC event, the JSON it must write

row_to_target builds it from one row of the split. We train on it and score against it.
closed_lists gives the labels allowed in the closed fields, which the prompt lists.
target_model gives the JSON schema that forces the format of the answers.
"""

from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, Field

# ccc_preprocessing.py only needs pandas: it also runs on the GPU machine.
from src.doca_ccc.preprocessing.ccc_preprocessing import SIZE_LABELS


def _items(value) -> list[str]:
    """ "a; b" -> ["a", "b"]; [] when missing. Only ";" separates: a name can hold a comma."""

    if pd.isna(value):
        return []
    return [item.strip() for item in value.split(";") if item.strip()]


def closed_lists(df: pd.DataFrame) -> dict[str, list[str]]:
    """Labels allowed for each closed field: the event types found in ``df`` (all of ccc_preprocessed.csv, the answer
    space), and the size categories from small to large."""

    return {
        "event_types": sorted({label for value in df["type"] for label in _items(value)}),
        "participants": list(SIZE_LABELS),
    }


def target_model(df: pd.DataFrame) -> type[BaseModel]:
    """Pydantic model of the target, with the closed lists of ``df``. Its JSON schema (``.model_json_schema()``)
    forces the output of the model."""

    # Literal built at runtime from the labels of df: pydantic accepts it, a type checker cannot know the values.
    lists = {field: Literal[tuple(labels)] for field, labels in closed_lists(df).items()}  # ty: ignore[invalid-type-form]
    EventType, Size = lists["event_types"], lists["participants"]

    # CCC always gives the full date, the city and the size: these parts are required, never null.
    class Date(BaseModel):
        year: int
        month: Annotated[int, Field(ge=1, le=12)]
        day: Annotated[int, Field(ge=1, le=31)]

    class Location(BaseModel):
        city: str

    # Every field is required: the model always writes it, [] when the text does not say.
    class Target(BaseModel):
        event_date: Date
        location: Location
        organizations: list[str]
        event_types: list[EventType]
        participant_groups: list[str]
        participants: Size

    return Target


def row_to_target(row: pd.Series) -> dict:
    """One row of ``load_split("ccc")`` -> the JSON the model must write (missing: empty list)."""

    return {
        "event_date": {part: int(row[part]) for part in ("year", "month", "day")},
        "location": {"city": row["locality"]},
        "organizations": _items(row["organizations"]),
        "event_types": _items(row["type"]),
        "participant_groups": _items(row["participants"]),
        "participants": row["size_libelle"],
    }
