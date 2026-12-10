import csv
import json
import re
import hashlib

from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/raw/medquad.csv"

OUTPUT = ROOT / "data/processed/qa_pairs_en.csv"

REMOVED = ROOT / "data/processed/removed_rows.csv"

REPORT = ROOT / "outputs/evaluation/preprocessing_report.json"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)


def normalize_text(text):
    """
    Normalisasi spasi tanpa mengubah
    kapitalisasi atau istilah medis.
    """
    return re.sub(r"\s+", " ", text or "").strip()


def main():

    cleaned = []
    removed = []

    seen_pairs = set()

    reasons = Counter()
    sources = Counter()

    with INPUT.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        required = {
            "question",
            "answer",
            "source",
            "focus_area"
        }

        if not required.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "Kolom dataset tidak sesuai."
            )

        total = 0

        for line_number, row in enumerate(
            reader,
            start=2
        ):

            total += 1

            question = normalize_text(
                row["question"]
            )

            answer = normalize_text(
                row["answer"]
            )

            source = normalize_text(
                row["source"]
            )

            focus_area = normalize_text(
                row["focus_area"]
            )

            reason = None

            if not question:
                reason = "EMPTY_QUESTION"

            elif not answer:
                reason = "EMPTY_ANSWER"

            elif (question, answer) in seen_pairs:
                reason = "DUPLICATE_QA"

            if reason:

                reasons[reason] += 1

                removed.append({
                    "original_csv_line": line_number,
                    "reason": reason,
                    "question": question,
                    "answer": answer,
                    "source": source,
                    "focus_area": focus_area,
                })

                continue

            seen_pairs.add(
                (question, answer)
            )

            sources[source] += 1

            parent_id = (
                f"MEDQ{len(cleaned) + 1:06d}"
            )

            cleaned.append({
                "parent_id": parent_id,
                "original_csv_line": line_number,
                "question_en": question,
                "answer_en": answer,
                "source": source,
                "focus_area": focus_area,
            })

    # ======================================
    # SIMPAN DATA BERSIH
    # ======================================

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "parent_id",
                "original_csv_line",
                "question_en",
                "answer_en",
                "source",
                "focus_area",
            ]
        )

        writer.writeheader()
        writer.writerows(cleaned)

    # ======================================
    # SIMPAN DATA YANG DIHAPUS
    # ======================================

    with REMOVED.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "original_csv_line",
                "reason",
                "question",
                "answer",
                "source",
                "focus_area",
            ]
        )

        writer.writeheader()
        writer.writerows(removed)

    # ======================================
    # LAPORAN
    # ======================================

    sha256 = hashlib.sha256(
        INPUT.read_bytes()
    ).hexdigest()

    report = {
        "input_file": str(INPUT),
        "input_sha256": sha256,
        "total_raw": total,
        "total_clean": len(cleaned),
        "total_removed": len(removed),
        "removed_by_reason": dict(reasons),
        "source_distribution": dict(sources),
        "normalization": "collapse_whitespace",
        "deduplication_key": [
            "question_en",
            "answer_en"
        ],
    }

    REPORT.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # ======================================
    # VALIDASI
    # ======================================

    assert total == len(cleaned) + len(removed)

    assert len({
        row["parent_id"]
        for row in cleaned
    }) == len(cleaned)

    assert len({
        (
            row["question_en"],
            row["answer_en"]
        )
        for row in cleaned
    }) == len(cleaned)

    print("===== HASIL PREPROCESSING =====")

    print("Total data awal:", total)
    print("Total data bersih:", len(cleaned))
    print("Total data dibuang:", len(removed))

    print("\nAlasan penghapusan:")

    for reason, count in reasons.items():
        print(reason, ":", count)

    print("\nParent ID pertama:", cleaned[0]["parent_id"])
    print("Parent ID terakhir:", cleaned[-1]["parent_id"])

    print("\nOutput:", OUTPUT)
    print("Audit penghapusan:", REMOVED)
    print("Laporan:", REPORT)

    print("\nSTATUS: LULUS")


if __name__ == "__main__":
    main()