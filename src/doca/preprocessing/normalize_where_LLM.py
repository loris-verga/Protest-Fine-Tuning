"""
Normalize DOCA ``where`` labels into venue / city / state with Claude.

Only the coded label is sent (no article), so the mapping stays faithful to the coders.
Run from the repo root:  uv run python -m src.doca.preprocessing.normalize_where_LLM
Needs ANTHROPIC_API_KEY. Results are appended to OUT_PATH, so a rerun only does the missing labels.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import anthropic
import pandas as pd
from pydantic import BaseModel

from src.data_loading import PREPROCESSED_DIR, load_doca

OUT_PATH = PREPROCESSED_DIR / "doca_where_normalized.csv"
MODEL = "claude-opus-5-5"

# Two-letter US postal codes (+ DC).
State = Literal[
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL",
    "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT",
    "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI",
    "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
]


class Place(BaseModel):
    venue: str | None
    city: str | None
    state: State | None


SYSTEM = """You normalize the protest locations coded in DOCA, a dataset of US protests coded from New York Times articles (1960-1995).

Split the coded location into three levels:
- venue: anything more specific than a city (building, campus, street, park, neighbourhood or borough).
- city: the city or town.
- state: the two-letter US postal code (DC for Washington, D.C.).

Rules:
- Never add detail the label does not give: if the label names no venue, venue is null; if it names no city, city is null.
- Do fill in a coarser level when it is certain (Columbia University -> city New York, state NY; Tucson -> state AZ).
- If the label names several places, keep only the levels they share (Brooklyn and Queens -> city New York, state NY).
- If the label is not a single place (nationwide) or is outside the US, use null for the levels that do not apply.
- If the label is ambiguous (WASHINGTON, PORTLAND), use the reading that is clearly the most likely in a New York Times article; if none is, use null for the uncertain levels.
- Write names in full with normal capitalization and no abbreviations (NYC -> New York, SUNY -> State University of New York)."""

client = anthropic.Anthropic()


def normalize(where: str) -> Place | None:
    """One label -> Place, or None if the model refused."""

    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "low"},
        # On a refusal, retry on a fallback model chosen by the API.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Coded location: {where}"}],
        output_format=Place,
    )
    return response.parsed_output


def main() -> None:
    # One call per distinct label.
    labels = load_doca()["where"].dropna().unique()
    done = set(pd.read_csv(OUT_PATH, dtype=str, keep_default_na=False)["where"]) if OUT_PATH.exists() else set()
    todo = [where for where in labels if where not in done]
    print(f"{len(labels)} distinct labels, {len(todo)} to normalize")

    with ThreadPoolExecutor(8) as pool:
        results = pool.map(normalize, todo)
        for i, (where, place) in enumerate(zip(todo, results), 1):
            if place is None:
                print(f"skipped (refused): {where!r}")
                continue
            # Append right away so a crash keeps what is done.
            row = pd.DataFrame([{"where": where, **place.model_dump()}])
            row.to_csv(OUT_PATH, mode="a", header=not OUT_PATH.exists(), index=False)
            print(f"{i}/{len(todo)} {where!r} -> {place.venue} | {place.city} | {place.state}")


if __name__ == "__main__":
    main()
