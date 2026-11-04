"""
Prompt of the model for one DOCA article, as chat messages (system, user, and the target as assistant for fine-tuning).
The same prompt is used for fine-tuning, for the fine-tuned model and for the zero-shot baseline.
"""

from __future__ import annotations

import json

import pandas as pd

from src.doca.target import row_to_target

# Field definitions follow the DOCA coding conventions (see docs/report/doca_preprocessing_claude.tex).
INSTRUCTIONS = """You code protest events from New York Times articles (1960-1995) for the Dynamics of Collective Action dataset.
The article describes one protest event. Write it as JSON with these fields:
- date: when the event took place (year, month, day). Use the publication date to resolve relative dates ("yesterday", "Friday"). If the article reports on an earlier event (a trial, an anniversary), give the date of that event. Leave a part null when the article does not give it.
- location: the state (two-letter postal code, DC for Washington, D.C.), the city, and the venue (anything more precise than the city: a building, campus, street or neighborhood; a New York City borough is a venue, with city New York). Leave a level null when the article does not give it.
- organizations: the social movement organizations involved in the event, up to 4.
- initiating_groups: the social groups who started the event, up to 3, each with a main characteristic and possibly a secondary one (e.g. female students).
- activities: what the participants did beyond the form of the event (a rally, a march), up to 4, main one first; empty when nothing more is described.
- claims: what the event was about, 1 to 3, main one first.
- participants: the number of participants, as a size category; null when the article gives no idea of it.
- police: true if the article reports police at the event.
For initiating_groups, activities, claims and participants, use only the labels below."""


def system_prompt(lists: dict[str, list[str]]) -> str:
    """Instructions followed by the closed lists (target.closed_lists)."""

    sections = [f"{field}:\n" + "\n".join(f"- {label}" for label in labels) for field, labels in lists.items()]
    return "\n\n".join([INSTRUCTIONS, *sections])


def user_prompt(row: pd.Series) -> str:
    """Publication date and article. Never eventid: its first digits are the publication year and month."""

    return f"Publication date: {row['publication_date']}\n\n<article>\n{row['texte']}\n</article>"


def chat_messages(row: pd.Series, system: str, with_target: bool = True) -> list[dict]:
    """Messages for one article; with_target adds the target JSON as the assistant answer (fine-tuning)."""

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_prompt(row)}]
    if with_target:
        messages.append({"role": "assistant", "content": json.dumps(row_to_target(row), ensure_ascii=False)})
    return messages
