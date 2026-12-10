import csv
import json
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/bilingual"
INDEX_DIR = ROOT / "indexes"

EXPECTED_DOCUMENTS = 31041


def tokenize(text):
    return re.findall(
        r"\w+",
        text.lower(),
        flags=re.UNICODE
    )


def build_index(language):

    print(f"\n===== INDEXING BM25 {language.upper()} =====")

    input_path = DATA / f"kb_{language}_final.csv"

    with input_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == EXPECTED_DOCUMENTS

    corpus = []
    metadata = []

    for row in rows:

        tokens = tokenize(row["chunk_text"])

        if not tokens:
            raise ValueError(
                f"Chunk tanpa token: {row['chunk_id']}"
            )

        corpus.append(tokens)

        metadata.append({
            "chunk_id": row["chunk_id"],
            "content_id": row["content_id"],
            "parent_id": row["parent_id"],
            "language": row["language"],
            "source": row["source"],
            "focus_area": row["focus_area"],
        })

    print("Jumlah dokumen:", len(corpus))
    print(
        "Jumlah token:",
        sum(len(tokens) for tokens in corpus)
    )

    print("Membangun BM25...", flush=True)

    bm25 = BM25Okapi(corpus)

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    index_path = INDEX_DIR / f"bm25_{language}.pkl"

    metadata_path = (
        INDEX_DIR / f"bm25_{language}_metadata.json"
    )

    for path in [index_path, metadata_path]:
        if path.exists():
            raise FileExistsError(
                f"File sudah ada: {path}"
            )

    with index_path.open("wb") as f:
        pickle.dump(
            bm25,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("Indeks:", index_path)
    print("Metadata:", metadata_path)

    assert len(metadata) == EXPECTED_DOCUMENTS

    print("STATUS: BERHASIL")


def main():

    print("===== EXP-11: BM25 BILINGUAL =====")

    build_index("en")
    build_index("id")

    print("\n===== RINGKASAN =====")
    print("BM25 EN: 31041")
    print("BM25 ID: 31041")
    print("STATUS: SELESAI")


if __name__ == "__main__":
    main()