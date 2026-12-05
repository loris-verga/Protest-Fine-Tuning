"""
Scores of the JSON predicted for DOCA articles against their target, field by field.

A part of the date or of the location that is empty in the target is not scored. 
An empty part can mean that the coder did not write it down even though the article gives it, so a value predicted there is not counted as wrong.

Lists and police are scored on every article, since an empty list or no police is a valid target.
"""

import json
import re
from collections import Counter

import pandas as pd

# Main score of each field (reported), averaged into "overall".
MAIN = ["date.exact", "location.city", "organizations", "initiating_groups", "activities", "claims",
        "participants", "police"]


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
    """Lowercase, punctuation as spaces; "" for anything that is not text."""

    if not isinstance(text, str):
        return ""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _get(d, *keys):
    """d[key1][key2]..., None when a key is missing or a level is not a dict (invalid predictions)."""

    for key in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def _int(value) -> int | None:
    """A predicted date part as an int, None when it is not a number"""

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _labels(items) -> set[str]:
    """A list of labels as a set of norm() labels, empty ones left out; an empty set when it is not a list."""

    return {norm(item) for item in items if norm(item)} if isinstance(items, list) else set()


def _groups(items, secondary: bool = True) -> set[tuple[str, str]]:
    """Initiating groups as a set of (main, secondary) pairs, e.g. ("african american black", "residents").
    With secondary=False, the secondary is left out: a group then counts as right when its main characteristic is."""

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
    """Score of each metric: an accuracy, or an F1 for the lists (with its precision and recall).
    n is the number of articles scored for an accuracy, and the number of target items for an F1."""

    scores, counts = {}, {}

    def add(metric: str, value) -> None:
        # Add to results, result for one article for one metric 
        scores.setdefault(metric, []).append(float(value))

    def count(metric: str, pred: set, gold: set) -> None:
        # equivalent of add for lists, Add to the totals of one list metric: right items, predicted items, target items (for the micro F1)
        tp, n_pred, n_gold = counts.get(metric, (0, 0, 0))
        counts[metric] = (tp + len(pred & gold), n_pred + len(pred), n_gold + len(gold))

    for gold, output in zip(targets, outputs, strict=True):
        pred = parse(output)
        add("json_valid", pred is not None)

        # Date: the parts the target has (an empty part is skipped), and the whole date on these parts.
        right = {part: _int(_get(pred, "event_date", part)) == value
                 for part, value in gold["event_date"].items() if value is not None}
        for part, ok in right.items():
            add(f"date.{part}", ok)
        if right:
            add("date.exact", all(right.values()))

        # Location: the parts the target has (an empty part is skipped). The city counts only with the right state
        # (Kansas City, MO or KS).
        state, city, venue = (gold["location"][part] for part in ("state", "city", "venue"))
        same_state = norm(_get(pred, "location", "state")) == norm(state)
        if state:
            add("location.state", same_state)
        if city:
            add("location.city", norm(_get(pred, "location", "city")) == norm(city) and (same_state or not state))
        if venue:
            add("location.venue", _token_f1(_get(pred, "location", "venue"), venue))

        # Lists, compared as sets.
        for field in ("organizations", "activities", "claims"):
            count(field, _labels(_get(pred, field)), _labels(gold[field]))
        count("initiating_groups", _groups(_get(pred, "initiating_groups")), _groups(gold["initiating_groups"]))
        count("initiating_groups.main", _groups(_get(pred, "initiating_groups"), False),
              _groups(gold["initiating_groups"], False))

        if gold["participants"] is not None:
            add("participants", norm(_get(pred, "participants")) == norm(gold["participants"]))
        # An invalid output is wrong, not "no police" (right for 78% of the articles).
        police = _get(pred, "police")
        add("police", isinstance(police, bool) and police == gold["police"])

    rows = {metric: {"score": sum(values) / len(values), "n": len(values)} for metric, values in scores.items()}
    for metric, (tp, n_pred, n_gold) in counts.items():
        rows[metric] = {"score": _f1(tp, n_pred, n_gold), "precision": tp / n_pred if n_pred else float("nan"),
                        "recall": tp / n_gold if n_gold else float("nan"), "n": n_gold}

    table = pd.DataFrame(rows).T
    # A field with nothing to score (few articles) is left out of the mean.
    table.loc["overall", "score"] = table["score"].reindex(MAIN).mean()
    order = ["json_valid", "date.year", "date.month", "date.day", "date.exact", "location.state", "location.city",
             "location.venue", "organizations", "initiating_groups", "initiating_groups.main", "activities", "claims",
             "participants", "police", "overall"]
    return table.reindex([m for m in order if m in table.index])[["score", "precision", "recall", "n"]]
