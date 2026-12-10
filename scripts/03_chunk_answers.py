import csv
import json
import hashlib

from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/qa_pairs_en.csv"

OUTPUT = ROOT / "data/chunks/chunks_en.csv"

REPORT = (
    ROOT / "outputs/evaluation/chunking_report.json"
)

MODEL_NAME = "intfloat/multilingual-e5-base"

CHUNK_SIZE = 256
OVERLAP = 64

# Sisakan ruang untuk prefix E5 dan special tokens.
CONTENT_TOKENS = 248

STRIDE = CONTENT_TOKENS - OVERLAP

PREFIX = "passage: "

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)


def main():

    print("===== CHUNKING MEDQUAD =====")

    print("Memuat tokenizer E5...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    with INPUT.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        documents = list(csv.DictReader(f))

    print("Jumlah dokumen:", len(documents))

    chunks = []

    documents_with_multiple_chunks = 0

    max_tokens = 0

    for document_number, document in enumerate(
        documents,
        start=1
    ):

        parent_id = document["parent_id"]

        text = document["answer_en"]

        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        if not token_ids:
            raise ValueError(
                f"Dokumen kosong: {parent_id}"
            )

        document_chunks = []

        start = 0

        while start < len(token_ids):

            end = min(
                start + CONTENT_TOKENS,
                len(token_ids)
            )

            # Pastikan teks yang dikirim ke E5,
            # termasuk prefix dan special tokens,
            # tidak melebihi batas chunk.
            while True:

                piece_ids = token_ids[start:end]

                chunk_text = tokenizer.decode(
                    piece_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                ).strip()

                actual_tokens = len(
                    tokenizer.encode(
                        PREFIX + chunk_text,
                        add_special_tokens=True
                    )
                )

                if actual_tokens <= CHUNK_SIZE:
                    break

                end -= 1

                if end <= start:
                    raise RuntimeError(
                        f"Gagal memotong {parent_id}"
                    )

            if not chunk_text:
                raise RuntimeError(
                    f"Chunk kosong: {parent_id}"
                )

            chunk_index = len(document_chunks) + 1

            content_id = (
                f"{parent_id}_C{chunk_index:04d}"
            )

            chunk_id = content_id + "_EN"

            document_chunks.append({
                "chunk_id": chunk_id,
                "content_id": content_id,
                "parent_id": parent_id,
                "language": "en",
                "chunk_index": chunk_index,
                "chunk_text": chunk_text,
                "token_count": actual_tokens,
                "token_start": start,
                "token_end": end,
                "source": document["source"],
                "focus_area": document["focus_area"],
            })

            max_tokens = max(
                max_tokens,
                actual_tokens
            )

            if end == len(token_ids):
                break

            next_start = end - OVERLAP

            if next_start <= start:
                raise RuntimeError(
                    f"Chunking tidak maju: {parent_id}"
                )

            start = next_start

        if len(document_chunks) > 1:
            documents_with_multiple_chunks += 1

        # Audit cakupan menggunakan posisi token sumber.
        assert document_chunks[0]["token_start"] == 0
        assert document_chunks[-1]["token_end"] == len(token_ids)

        for previous, current in zip(
            document_chunks,
            document_chunks[1:]
        ):
            assert current["token_start"] <= previous["token_end"]

        chunks.extend(document_chunks)

        if document_number % 2000 == 0:
            print(
                f"Diproses: {document_number} dokumen",
                flush=True
            )

    # ============================================
    # VALIDASI GLOBAL
    # ============================================

    chunk_ids = [
        row["chunk_id"]
        for row in chunks
    ]

    content_ids = [
        row["content_id"]
        for row in chunks
    ]

    parent_ids = {
        row["parent_id"]
        for row in chunks
    }

    assert len(chunk_ids) == len(set(chunk_ids))
    assert len(content_ids) == len(set(content_ids))

    assert len(parent_ids) == len(documents)

    assert max_tokens <= CHUNK_SIZE

    assert all(
        row["chunk_text"].strip()
        for row in chunks
    )

    # ============================================
    # SIMPAN
    # ============================================

    fields = [
        "chunk_id",
        "content_id",
        "parent_id",
        "language",
        "chunk_index",
        "chunk_text",
        "token_count",
        "token_start",
        "token_end",
        "source",
        "focus_area",
    ]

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
        writer.writerows(chunks)

    report = {
        "model": MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "content_tokens_target": CONTENT_TOKENS,
        "documents": len(documents),
        "chunks": len(chunks),
        "multi_chunk_documents": documents_with_multiple_chunks,
        "min_tokens": min(
            row["token_count"]
            for row in chunks
        ),
        "max_tokens": max_tokens,
        "avg_tokens": round(
            sum(
                row["token_count"]
                for row in chunks
            ) / len(chunks),
            2
        ),
        "input_sha256": hashlib.sha256(
            INPUT.read_bytes()
        ).hexdigest(),
    }

    REPORT.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n===== HASIL CHUNKING =====")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nOutput:", OUTPUT)
    print("Laporan:", REPORT)
    print("STATUS: LULUS")


if __name__ == "__main__":
    main()