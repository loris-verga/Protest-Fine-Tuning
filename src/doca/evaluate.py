"""
Scores of the JSON predicted for DOCA articles against their target (target.row_to_target), field by field.

A part of the date or of the location is scored only when the target has it (a date without day is not scored
on the day). Lists and police are scored on every article: an empty list or no police is a valid target.
Labels are compared after norm(). The output is forced to the schema of target.target_model, so json_valid
should be 1; it is kept as a check.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import pandas as pd

# Main score of each field, averaged into "overall".
MAIN = ["date.exact", "location.city", "organizations", "initiating_groups", "activities", "claims",
        "participants", "police"]
# Same city written another way. The targets put New York City boroughs in venue, with city New York.
CITY_ALIASES = {"nyc": "new york", "new york city": "new york", "manhattan": "new york", "brooklyn": "new york",
                "queens": "new york", "bronx": "new york", "the bronx": "new york", "staten island": "new york"}


def parse(output) -> dict | None:
    """Model output (JSON text or dict) -> dict; None when it is not a JSON object."""

    if isinstance(output, dict):
        return output
    try:
        out = json.loads(str(output))
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


def norm(text) -> str:
    """Lowercase, punctuation as spaces, "St." -> "saint"; "" for anything that is not text."""

    if not isinstance(text, str):
        return ""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(re.sub(r"\bst\b", "saint", text).split())


def _get(d, *keys):
    """d[key1][key2]..., None when a key is missing or a level is not a dict (invalid predictions)."""

    for key in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _labels(items) -> set[str]:
    return {norm(item) for item in items if norm(item)} if isinstance(items, list) else set()


def _groups(items, secondary: bool = True) -> set[tuple[str, str]]:
    """Initiating groups -> (main, secondary) pairs; secondary=False keeps the main characteristic only."""

    if not isinstance(items, list):
        return set()
    return {(norm(_get(g, "main")), norm(_get(g, "secondary")) if secondary else "")
            for g in items if norm(_get(g, "main"))}


def _token_f1(pred, gold) -> float:
    """Word overlap F1, as in SQuAD: a venue can be written several ways."""

    pred, gold = norm(pred).split(), norm(gold).split()
    common = sum((Counter(pred) & Counter(gold)).values())
    return 0.0 if common == 0 else 2 * common / (len(pred) + len(gold))


def _f1(tp: int, n_pred: int, n_gold: int) -> float:
    return 2 * tp / (n_pred + n_gold) if n_pred + n_gold else float("nan")


def evaluate(targets: list[dict], outputs: list) -> pd.DataFrame:
    """Score of each metric (accuracy, or F1 for the lists) with precision, recall and n, the articles or items scored."""

    if len(targets) != len(outputs):
        raise ValueError(f"{len(targets)} targets but {len(outputs)} outputs")
    scores, counts, classes = {}, {}, {"participants": [], "police": []}

    def add(metric: str, value) -> None:
        scores.setdefault(metric, []).append(float(value))

    def count(metric: str, pred: set, gold: set) -> None:
        tp, n_pred, n_gold = counts.get(metric, (0, 0, 0))
        counts[metric] = (tp + len(pred & gold), n_pred + len(pred), n_gold + len(gold))

    for gold, output in zip(targets, outputs):
        pred = parse(output)
        add("json_valid", pred is not None)

        # Date: each part the target has, and the whole date.
        parts = [part for part in ("year", "month", "day") if gold["date"][part] is not None]
        right = [_int(_get(pred, "date", part)) == gold["date"][part] for part in parts]
        for part, ok in zip(parts, right):
            add(f"date.{part}", ok)
        if parts:
            add("date.exact", all(right))

        # Location: the city counts only with the right state (Kansas City, MO or KS).
        state, city, venue = (gold["location"][part] for part in ("state", "city", "venue"))
        same_state = norm(_get(pred, "location", "state")) == norm(state)
        if state:
            add("location.state", same_state)
        if city:
            pred_city = norm(_get(pred, "location", "city"))
            add("location.city", CITY_ALIASES.get(pred_city, pred_city) == CITY_ALIASES.get(norm(city), norm(city))
                and (same_state or not state))
        if venue:
            add("location.venue", _token_f1(_get(pred, "location", "venue"), venue))

        # Lists, compared as sets.
        for field in ("organizations", "activities", "claims"):
            count(field, _labels(_get(pred, field)), _labels(gold[field]))
        count("initiating_groups", _groups(_get(pred, "initiating_groups")), _groups(gold["initiating_groups"]))
        count("initiating_groups.main", _groups(_get(pred, "initiating_groups"), False),
              _groups(gold["initiating_groups"], False))
        # Lin & Zhang (2025): right when all the coded activities are among the predicted ones.
        if gold["activities"]:
            add("activities.subset", _labels(gold["activities"]) <= _labels(_get(pred, "activities")))

        if gold["participants"] is not None:
            classes["participants"].append((norm(gold["participants"]), norm(_get(pred, "participants"))))
            add("participants", classes["participants"][-1][0] == classes["participants"][-1][1])
        # An invalid output is wrong, not "no police" (right for 78% of the articles).
        classes["police"].append((gold["police"], _get(pred, "police") is True))
        add("police", isinstance(_get(pred, "police"), bool) and _get(pred, "police") == gold["police"])

    rows = {metric: {"score": sum(values) / len(values), "n": len(values)} for metric, values in scores.items()}
    for metric, (tp, n_pred, n_gold) in counts.items():
        rows[metric] = {"score": _f1(tp, n_pred, n_gold), "precision": tp / n_pred if n_pred else float("nan"),
                        "recall": tp / n_gold if n_gold else float("nan"), "n": n_gold}
    # Participants: mean F1 of the size categories (Lin & Zhang report it); police: F1 of "police present".
    pairs = classes["participants"]
    rows["participants.macro_f1"] = {"score": sum(
        _f1(sum(g == c == p for g, p in pairs), sum(p == c for _, p in pairs), sum(g == c for g, _ in pairs))
        for c in {g for g, _ in pairs}) / max(len({g for g, _ in pairs}), 1), "n": len(pairs)}
    pairs = classes["police"]
    rows["police.f1"] = {"score": _f1(sum(g and p for g, p in pairs), sum(p for _, p in pairs), sum(g for g, _ in pairs)),
                         "n": sum(g for g, _ in pairs)}

    table = pd.DataFrame(rows).T
    # A field with nothing to score (few articles) is left out of the mean.
    table.loc["overall", "score"] = table["score"].reindex(MAIN).mean()
    order = ["json_valid", "date.year", "date.month", "date.day", "date.exact", "location.state", "location.city",
             "location.venue", "organizations", "initiating_groups", "initiating_groups.main", "activities",
             "activities.subset", "claims", "participants", "participants.macro_f1", "police", "police.f1", "overall"]
    return table.reindex([m for m in order if m in table.index])[["score", "precision", "recall", "n"]]
