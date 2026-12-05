"""
Scores of the JSON predicted for CCC events against their target, field by field.

"""

import pandas as pd

from src.doca_ccc.doca_evaluate import _f1, _get, _int, _labels, norm, parse

# Main score of each field, averaged into "overall".
MAIN = ["date.exact", "location.city", "organizations", "event_types", "participant_groups", "participants"]


def evaluate(targets: list[dict], outputs: list) -> pd.DataFrame:
    """Score of each metric: an accuracy, or an F1 for the lists (with its precision and recall).
    n is the number of events scored for an accuracy, and the number of target items for an F1."""

    scores, counts = {}, {}

    def add(metric: str, value) -> None:
        scores.setdefault(metric, []).append(float(value))

    def count(metric: str, pred: set, gold: set) -> None:
        tp, n_pred, n_gold = counts.get(metric, (0, 0, 0))
        counts[metric] = (tp + len(pred & gold), n_pred + len(pred), n_gold + len(gold))

    for gold, output in zip(targets, outputs, strict=True):
        pred = parse(output)
        add("json_valid", pred is not None)

        # Date: CCC always gives the full date.
        right = {part: _int(_get(pred, "event_date", part)) == value for part, value in gold["event_date"].items()}
        for part, ok in right.items():
            add(f"date.{part}", ok)
        add("date.exact", all(right.values()))

        add("location.city", norm(_get(pred, "location", "city")) == norm(gold["location"]["city"]))

        # Lists, compared as sets.
        for field in ("organizations", "event_types", "participant_groups"):
            count(field, _labels(_get(pred, field)), _labels(gold[field]))

        add("participants", norm(_get(pred, "participants")) == norm(gold["participants"]))

    rows = {metric: {"score": sum(values) / len(values), "n": len(values)} for metric, values in scores.items()}
    for metric, (tp, n_pred, n_gold) in counts.items():
        rows[metric] = {"score": _f1(tp, n_pred, n_gold), "precision": tp / n_pred if n_pred else float("nan"),
                        "recall": tp / n_gold if n_gold else float("nan"), "n": n_gold}

    table = pd.DataFrame(rows).T
    table.loc["overall", "score"] = table["score"].reindex(MAIN).mean()
    order = ["json_valid", "date.year", "date.month", "date.day", "date.exact", "location.city", "organizations",
             "event_types", "participant_groups", "participants", "overall"]
    return table.reindex(order)[["score", "precision", "recall", "n"]]
