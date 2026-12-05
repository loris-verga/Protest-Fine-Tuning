"""
Prompt of the model for one CCC event

Example: the prompt sent for one event

system:
    You code protest events from news articles (2021-2024) for the Crowd Counting Consortium dataset.
    [... INSTRUCTIONS: the definition of each field ...]
    For event_types and participants, use only the labels below.

    event_types:
    - banner drop
    - bicycle ride
    - caravan
    [... 14 labels in all ...]

    participants:
    - Fewer than a hundred (1-99 people)
    - Hundreds, mass, mob (100-999 people)
    - Thousands (1,000-9,999 people)
    - Tens of thousands (10,000 or more people)

user:
    <articles>
    ===== SOURCE 1: Ithaca Community Rallies Against Texas Abortion Ban on Ho Plaza =====
    [https://cornellsun.com/2021/10/03/ithaca-community-rallies-against-texas-abortion-ban-on-ho-plaza/]

    This past Saturday afternoon, a large crowd gathered in front of Willard Straight Hall erupted into applause as
    [... the rest of the article and 2 more sources ...]
    </articles>
"""

import pandas as pd

# One line per field, in the order of the target (src/doca_ccc/ccc_target.py).
INSTRUCTIONS = """You code protest events from news articles (2021-2024) for the Crowd Counting Consortium dataset.
The text describes one protest event. It joins one or several articles on this event, each starting with its title and web address. Write the event as JSON with these fields:
- event_date: the day the event took place (year, month, day). The web address of an article often contains its publication date: use it to resolve relative dates ("Saturday").
- location: the city or town where the event took place. A New York City borough counts as New York.
- organizations: the organizations involved in the event, written as in the text; empty when the text names none.
- event_types: the forms the event took (a rally, a march, a vigil).
- participant_groups: the kinds of people who took part (students, faculty, elected officials), written as in the text; empty when the text does not say.
- participants: the number of participants, as a size category.
For event_types and participants, use only the labels below."""


def system_prompt(lists: dict[str, list[str]]) -> str:
    """Instructions followed by the closed lists (ccc_target.closed_lists)."""

    sections = [f"{field}:\n" + "\n".join(f"- {label}" for label in labels) for field, labels in lists.items()]
    return "\n\n".join([INSTRUCTIONS, *sections])


def user_prompt(row: pd.Series) -> str:
    """The text of the event, as given in CCC.csv (titles and web addresses of the articles included)."""

    return f"<articles>\n{row['article_text']}\n</articles>"
