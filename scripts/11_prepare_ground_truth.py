import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/bilingual"

QA_PATH = DATA / "evaluation_pairs_final.csv"

OUTPUT = DATA / "ground_truth_annotation.csv"

FIELDS = [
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
]


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"File sudah ada: {OUTPUT}"
        )

    qa_rows = read_csv(QA_PATH)

    assert len(qa_rows) == 300

    results = []

    for language in ["en", "id"]:

        kb_path = DATA / f"kb_{language}_final.csv"

        kb_rows = read_csv(kb_path)

        assert len(kb_rows) == 31041

        parent_lookup = {}

        for row in kb_rows:

            parent_lookup.setdefault(
                row["parent_id"],
                []
            ).append(row)

        for qa in qa_rows:

            pair_id = qa["pair_id"]
            parent_id = qa["parent_id"]

            question = qa[f"question_{language}"]

            chunks = parent_lookup.get(
                parent_id,
                []
            )

            if not chunks:
                raise ValueError(
                    f"Tidak ada chunk: {pair_id}"
                )

            for chunk in chunks:

                results.append({
                    "pair_id": pair_id,
                    "language": language,
                    "parent_id": parent_id,
                    "question": question,
                    "chunk_id": chunk["chunk_id"],
                    "content_id": chunk["content_id"],
                    "chunk_text": chunk["chunk_text"],
                    "source_match": 1,
                    "relevant": "",
                    "annotation_notes": "",
                    "annotation_method": "",
                })

    assert len(results) == 1250

    keys = [
        (
            row["pair_id"],
            row["language"],
            row["content_id"],
        )
        for row in results
    ]

    assert len(keys) == len(set(keys))

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(results)

    print("===== EXP-14B: GROUND TRUTH =====")

    print("Total QA:", len(qa_rows))
    print("Total anotasi:", len(results))

    print(
        "Bahasa:",
        dict(Counter(
            r["language"] for r in results
        ))
    )

    print("Label relevansi: BELUM DIISI")

    print("Output:", OUTPUT.resolve())

    print("STATUS: SIAP ANOTASI")


if __name__ == "__main__":
    main()