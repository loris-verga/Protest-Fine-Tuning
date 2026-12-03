"""
Prompt of the GLOCON extraction task. 
"""

import json

FIELDS = ["etime", "place", "organizer", "participant"]

# The model learns to answer this exact prompt: training and inference must use the same text.
SYSTEM_PROMPT = (
  "You are an information extraction system for protest events. "
  "From the news text, extract the following fields: "
  "etime (date and time of the event), place (location of the event), "
  "organizer (people or groups who organized the event), "
  "participant (people or groups who took part in the event). "
  "Copy the exact words as they appear in the text. "
  "Return only a JSON object with the keys etime, place, organizer, participant, "
  "each mapped to a list of strings. Use an empty list [] when a field is absent."
)


def answer(row):
  """
  Gold answer of a row, the four lists of values that the model should return. The keys always come in the
  order of FIELDS, so that every training answer has the same format.
  """
  return {field: row[f"cleaned_{field}"] for field in FIELDS}


def to_example(row):
  """
  Turns a row into a chat in two parts. The prompt (instruction and news text) is what the model reads,
  and the completion (the JSON answer) is what it must write. Training computes the loss on the completion only.
  """
  return {
    "prompt": [
      {"role": "system", "content": SYSTEM_PROMPT},
      {"role": "user", "content": row["text"]},
    ],
    "completion": [
      {"role": "assistant", "content": json.dumps(answer(row), ensure_ascii=False)},
    ],
  }
