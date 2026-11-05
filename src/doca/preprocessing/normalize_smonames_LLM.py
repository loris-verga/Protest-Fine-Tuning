"""
Normalize DOCA organization names (smoname1-4) with Claude, in two passes.

Pass 1: all distinct names in one call -> the set of unique organizations (CANON_PATH).
Pass 2: each name -> one member of that set (OUT_PATH).
Only the coded names are sent (no article), so the mapping stays faithful to the coders.
Run from the repo root:  uv run python -m src.doca.preprocessing.normalize_smonames_LLM
Needs ANTHROPIC_API_KEY. Delete CANON_PATH to redo pass 1; a rerun of pass 2 only does the missing names.
Both CSVs were then fixed by hand for a few names (see docs/report/doca_coding_errors.md).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import anthropic
import pandas as pd
from anthropic.types.beta import BetaTextBlockParam
from pydantic import BaseModel

from src.data_loading import PREPROCESSED_DIR, load_doca
from src.doca.preprocessing.doca_preprocessing import clean_smonames

CANON_PATH = PREPROCESSED_DIR / "doca_smo_canonical.csv"
OUT_PATH = PREPROCESSED_DIR / "doca_smo_normalized.csv"
MODEL = "claude-opus-5-5"

CONTEXT = """You clean the social movement organization names coded in DOCA, a dataset of US protests coded from New York Times articles (1960-1995). The names were typed by human coders: mostly uppercase, sometimes misspelled, abbreviated or cut off at about 40 characters."""

RULES = """Rules:
- Same organization = one entry: merge its spellings, typos, acronym and cut-off versions (ACLU, AMERICAN CIVIL LIBERTIES UNION -> American Civil Liberties Union).
- Never merge different organizations, even with close names (NAACP vs National Association for the Advancement of White People).
- Keep local branches separate from their national organization (Planned Parenthood of New York vs Planned Parenthood Federation of America).
- Complete a cut-off name only when the completion is certain; otherwise keep it as given.
- Write the full name with normal capitalization."""

PASS1 = f"""{CONTEXT}

You get the list of coded names. Return the set of distinct organizations, one canonical name each. Every coded name must belong to exactly one organization.

{RULES}"""

PASS2 = f"""{CONTEXT}

You get one coded name. Answer with the organization of the list below that is the same organization, written exactly as in the list, or null if none is.

{RULES}

List:
"""

client = anthropic.Anthropic()


class Organizations(BaseModel):
    names: list[str]


class Match(BaseModel):
    canonical: str | None


def unique_organizations(names: list[str]) -> list[str]:
    """Pass 1: all coded names -> sorted set of unique organizations."""

    # The hard step: higher effort, streamed because the answer is long.
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=64000,
        output_config={"effort": "high"},
        # On a refusal, retry on a fallback model chosen by the API.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=PASS1,
        messages=[{"role": "user", "content": "\n".join(names)}],
        output_format=Organizations,
    ) as stream:
        message = stream.get_final_message()
    if message.parsed_output is None:
        raise RuntimeError(f"pass 1 gave no parsed answer (stop_reason: {message.stop_reason})")
    return sorted(set(message.parsed_output.names))


def match(name: str, system: list[BetaTextBlockParam]) -> str | None:
    """Pass 2: one coded name -> member of the set, or None (no match or refused)."""

    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=system,
        messages=[{"role": "user", "content": f"Coded name: {name}"}],
        output_format=Match,
    )
    return response.parsed_output.canonical if response.parsed_output else None


def main() -> None:
    cols = [f"smoname{i}" for i in range(1, 5)]
    names = sorted(set(clean_smonames(load_doca())[cols].stack().dropna()))

    # Pass 1 runs once; the set is saved so it can be reviewed (or edited) before pass 2.
    if not CANON_PATH.exists():
        pd.DataFrame({"name": unique_organizations(names)}).to_csv(CANON_PATH, index=False)
    canon = pd.read_csv(CANON_PATH, dtype=str, keep_default_na=False)["name"].tolist()
    print(f"{len(names)} coded names -> {len(canon)} organizations")

    # Same system prompt (with the set) for every call, so it is cached.
    system: list[BetaTextBlockParam] = [{"type": "text", "text": PASS2 + "\n".join(canon), "cache_control": {"type": "ephemeral"}}]
    done = set(pd.read_csv(OUT_PATH, dtype=str, keep_default_na=False)["smoname"]) if OUT_PATH.exists() else set()
    todo = [name for name in names if name not in done]

    with ThreadPoolExecutor(8) as pool:
        results = pool.map(lambda name: match(name, system), todo)
        for i, (name, canonical) in enumerate(zip(todo, results), 1):
            if canonical is not None and canonical not in canon:
                print(f"not in the set: {canonical!r}")
            # Append right away so a crash keeps what is done.
            pd.DataFrame([{"smoname": name, "canonical": canonical}]).to_csv(
                OUT_PATH, mode="a", header=not OUT_PATH.exists(), index=False)
            print(f"{i}/{len(todo)} {name!r} -> {canonical!r}")


if __name__ == "__main__":
    main()
