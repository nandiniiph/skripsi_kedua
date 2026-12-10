import argparse
import csv
import json
import os
import random
import time

from collections import Counter
from pathlib import Path

from google import genai
from google.genai import types


# ============================================================
# KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/bilingual"

INPUT = DATA / "ground_truth_annotation.csv"

CHECKPOINT = DATA / "ground_truth_gemini_checkpoint.jsonl"

OUTPUT = DATA / "ground_truth_auto_gemini.csv"

MODEL = "gemini-3.1-flash-lite"

SEED = 42


# ============================================================
# ARGUMEN
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit",
    type=int,
    default=20,
    help="Jumlah target anotasi total, bukan tambahan."
)

parser.add_argument(
    "--delay",
    type=float,
    default=2.0,
    help="Jeda antarpemanggilan API dalam detik."
)

args = parser.parse_args()


# ============================================================
# MEMBACA DATA
# ============================================================

def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def make_key(row):

    return (
        row["pair_id"],
        row["language"],
        row["content_id"],
    )


def load_checkpoint():

    completed = {}

    if not CHECKPOINT.exists():
        return completed

    with CHECKPOINT.open(encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            row = json.loads(line)

            key = make_key(row)

            if key in completed:
                raise ValueError(
                    f"Duplikasi checkpoint: {key}"
                )

            completed[key] = row

    return completed


# ============================================================
# PROMPT ANOTASI
# ============================================================

def build_prompt(row):

    language = row["language"]

    question = row["question"]

    passage = row["chunk_text"]

    return f"""
Anda adalah anotator relevansi untuk penelitian
Retrieval-Augmented Generation kesehatan bilingual.

Tentukan apakah PASSAGE mengandung informasi
yang dapat digunakan untuk menjawab QUESTION.

Kriteria:
1. Label 1 jika passage mengandung informasi
   yang secara langsung atau substantif menjawab
   setidaknya sebagian pertanyaan.
2. Label 0 jika passage hanya membahas penyakit
   atau topik yang sama tetapi tidak menjawab
   aspek yang ditanyakan.
3. Label 0 jika passage hanya berisi tautan,
   referensi, atau daftar sumber tanpa informasi
   yang menjawab pertanyaan.
4. Jangan menganggap passage relevan hanya
   karena berasal dari dokumen sumber yang sama.
5. Gunakan hanya QUESTION dan PASSAGE.
6. Jangan mengarang informasi medis.
7. Perhatikan negasi, angka, istilah medis,
   dan hubungan sebab-akibat.

Bahasa: {language}

QUESTION:
{question}

PASSAGE:
{passage}

Kembalikan JSON dengan format:
{{
    "relevant": 0,
    "reason": "Alasan singkat dalam bahasa Indonesia."
}}

Nilai relevant hanya boleh 0 atau 1.
"""


# ============================================================
# ANOTASI SATU BARIS
# ============================================================

def annotate(client, row):

    prompt = build_prompt(row)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=256,
            response_mime_type="application/json",
        ),
    )

    if not response.text:
        raise ValueError(
            "Gemini mengembalikan respons kosong."
        )

    result = json.loads(response.text)

    label = result.get("relevant")
    reason = result.get("reason", "")

    if type(label) is not int or label not in (0, 1):
        raise ValueError(
            f"Label tidak valid: {label}"
        )

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "Alasan anotasi kosong."
        )

    return label, reason.strip()


# ============================================================
# RETRY ERROR SEMENTARA
# ============================================================

def annotate_with_retry(client, row):

    for attempt in range(4):

        try:

            return annotate(client, row)

        except Exception as error:

            message = str(error)

            # Kuota habis: hentikan dan lanjutkan nanti.
            if (
                "429" in message
                or "RESOURCE_EXHAUSTED" in message
            ):
                raise

            # Error sementara dari server.
            temporary = any(
                code in message
                for code in [
                    "500",
                    "502",
                    "503",
                    "504",
                    "UNAVAILABLE",
                    "DEADLINE_EXCEEDED",
                ]
            )

            if not temporary or attempt == 3:
                raise

            delay = (
                min(60, 5 * (2 ** attempt))
                + random.Random(SEED + attempt).random()
            )

            print(
                f"Server sementara bermasalah. "
                f"Retry {attempt + 1}/3 "
                f"dalam {delay:.1f} detik...",
                flush=True,
            )

            time.sleep(delay)

    raise RuntimeError("Retry gagal")


# ============================================================
# MENYIMPAN OUTPUT CSV
# ============================================================

def export_csv(rows, completed):

    fields = [
        "pair_id",
        "language",
        "parent_id",
        "question",
        "chunk_id",
        "content_id",
        "chunk_text",
        "source_match",
        "relevant",
        "annotation_notes",
        "annotation_method",
        "auto_relevant",
        "auto_reason",
        "judge_model",
        "annotation_status",
    ]

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for row in rows:

            record = dict(row)

            key = make_key(row)

            if key in completed:

                result = completed[key]

                record["auto_relevant"] = (
                    result["auto_relevant"]
                )

                record["auto_reason"] = (
                    result["auto_reason"]
                )

                record["judge_model"] = MODEL

                record["annotation_status"] = (
                    "AUTO_LABELED"
                )

                record["annotation_method"] = (
                    "AI_ASSISTED_REVIEW"
                )

            else:

                record["auto_relevant"] = ""
                record["auto_reason"] = ""
                record["judge_model"] = ""
                record["annotation_status"] = (
                    "PENDING_ANNOTATION"
                )

            writer.writerow(record)


# ============================================================
# LAPORAN
# ============================================================

def print_report(rows, completed):

    labels = Counter(
        record["auto_relevant"]
        for record in completed.values()
    )

    print("\n===== HASIL ANOTASI GEMINI =====")

    print("Total data:", len(rows))
    print("Berhasil dianotasi:", len(completed))
    print("Label relevan (1):", labels[1])
    print("Label tidak relevan (0):", labels[0])

    print(
        "Belum dianotasi:",
        len(rows) - len(completed),
    )

    print("Output:", OUTPUT.resolve())


# ============================================================
# MAIN
# ============================================================

def main():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY atau GOOGLE_API_KEY "
            "belum tersedia."
        )

    rows = read_csv(INPUT)

    assert len(rows) == 1250

    all_keys = [make_key(r) for r in rows]

    assert len(set(all_keys)) == len(all_keys)

    completed = load_checkpoint()

    unknown = set(completed) - set(all_keys)

    if unknown:
        raise RuntimeError(
            f"Checkpoint memiliki ID tidak dikenal: "
            f"{list(unknown)[:5]}"
        )

    target = min(
        max(args.limit, 0),
        len(rows),
    )

    print("===== EXP-14C: ANOTASI GEMINI =====")
    print("Model:", MODEL)
    print("Total data:", len(rows))
    print("Target:", target)
    print("Sudah tersimpan:", len(completed))
    print("Checkpoint:", CHECKPOINT.resolve())

    client = genai.Client(api_key=api_key)

    try:

        for index, row in enumerate(rows[:target], 1):

            key = make_key(row)

            if key in completed:
                continue

            try:

                label, reason = annotate_with_retry(
                    client,
                    row,
                )

            except Exception as error:

                print(
                    f"\nBerhenti pada baris {index}: "
                    f"{type(error).__name__}: {error}",
                    flush=True,
                )

                break

            result = {
                "pair_id": row["pair_id"],
                "language": row["language"],
                "content_id": row["content_id"],
                "auto_relevant": label,
                "auto_reason": reason,
                "judge_model": MODEL,
            }

            # Simpan segera setelah anotasi berhasil.
            with CHECKPOINT.open(
                "a",
                encoding="utf-8",
            ) as f:

                f.write(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                    ) + "\n"
                )

                f.flush()

                os.fsync(f.fileno())

            completed[key] = result

            print(
                f"{index}/{len(rows)} | "
                f"{row['pair_id']} | "
                f"{row['language']} | "
                f"label={label}",
                flush=True,
            )

            time.sleep(args.delay)

    finally:

        client.close()

        export_csv(rows, completed)

        print_report(rows, completed)


if __name__ == "__main__":
    main()