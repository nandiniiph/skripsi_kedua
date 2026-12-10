import csv
import json
import re
import random
from decimal import Decimal
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data/bilingual/kb_translation_checkpoint.jsonl"
)

OUTPUT = (
    ROOT / "data/bilingual/kb_translation_review_queue.csv"
)

SEED = 42
RANDOM_SAMPLE = 100


def extract_numbers(text):

    pattern = r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)"

    values = []

    for match in re.finditer(pattern, text):

        value = match.group()

        if "," in value and "." in value:

            if value.rfind(",") > value.rfind("."):
                value = value.replace(".", "").replace(",", ".")
            else:
                value = value.replace(",", "")

        elif "," in value:

            parts = value.split(",")

            if len(parts) == 2 and len(parts[1]) == 3:
                values.append(("AMBIGUOUS", value))
                continue

            value = value.replace(",", ".")

        elif "." in value:

            parts = value.split(".")

            if len(parts) == 2 and len(parts[1]) == 3:
                values.append(("AMBIGUOUS", value))
                continue

        try:
            values.append(Decimal(value))
        except Exception:
            values.append(("INVALID", value))

    return Counter(values)


def has_repetition(text):

    words = re.findall(r"\w+", text.lower())

    for i in range(len(words) - 7):

        if len(set(words[i:i + 8])) == 1:
            return True

    for i in range(len(words) - 11):

        phrase = words[i:i + 3]

        if all(
            words[i + j:i + j + 3] == phrase
            for j in (3, 6, 9)
        ):
            return True

    return False


with INPUT.open(encoding="utf-8") as f:

    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]


flagged = []
clean = []

for row in records:

    en = row["text_en"]
    translated = row["text_id"]

    ratio = (
        len(translated) / len(en)
        if en else 0
    )

    flags = []

    if ratio < 0.6:
        flags.append("SHORT_TRANSLATION")

    if ratio > 1.8:
        flags.append("LONG_TRANSLATION")

    if has_repetition(translated):
        flags.append("REPETITION")

    if extract_numbers(en) != extract_numbers(translated):
        flags.append("NUMBER_MISMATCH")

    if any(
        flag in flags
        for flag in [
            "SHORT_TRANSLATION",
            "LONG_TRANSLATION",
            "REPETITION",
        ]
    ):
        priority = "HIGH"

    elif "NUMBER_MISMATCH" in flags:
        priority = "MEDIUM"

    else:
        priority = "SAMPLE"

    item = {
        "chunk_id": row["chunk_id"],
        "parent_id": row["parent_id"],
        "source": row["source"],
        "focus_area": row["focus_area"],
        "text_en": en,
        "text_id_nllb": translated,
        "length_ratio": round(ratio, 4),
        "flags": "|".join(flags),
        "review_priority": priority,
        "validation_status": "PENDING_REVIEW",
        "corrected_text_id": "",
        "validation_notes": "",
    }

    if flags:
        flagged.append(item)
    else:
        clean.append(item)


rng = random.Random(SEED)

sample = rng.sample(
    clean,
    min(RANDOM_SAMPLE, len(clean))
)

queue = flagged + sample

priority_order = {
    "HIGH": 0,
    "MEDIUM": 1,
    "SAMPLE": 2,
}

queue.sort(
    key=lambda row: (
        priority_order[row["review_priority"]],
        row["chunk_id"],
    )
)

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

fields = list(queue[0].keys())

with OUTPUT.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(queue)


print("===== ANTREAN VALIDASI NLLB =====")
print("Total terjemahan:", len(records))
print("Unit memiliki flag:", len(flagged))
print("Sampel tanpa flag:", len(sample))
print("Total antrean:", len(queue))

print("\n===== PRIORITAS =====")
print(dict(Counter(
    row["review_priority"]
    for row in queue
)))

print("\n===== OUTPUT =====")
print(OUTPUT.resolve())

print("STATUS: SIAP UNTUK VALIDASI MANUAL")