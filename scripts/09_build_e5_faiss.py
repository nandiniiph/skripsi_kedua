import csv
import gc
import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel


# ============================================================
# KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/bilingual"
INDEX_DIR = ROOT / "indexes"

MODEL_NAME = "intfloat/multilingual-e5-base"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DTYPE = (
    torch.float16
    if DEVICE == "cuda"
    else torch.float32
)

BATCH_SIZE = 8
MAX_LENGTH = 512
EXPECTED_DOCUMENTS = 31041
EMBEDDING_DIM = 768

INDEX_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MEMBACA DATASET
# ============================================================

def load_dataset(language):

    path = DATA_DIR / f"kb_{language}_final.csv"

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if len(rows) != EXPECTED_DOCUMENTS:
        raise RuntimeError(
            f"Jumlah KB {language} tidak sesuai: "
            f"{len(rows)}"
        )

    content_ids = [
        row["content_id"]
        for row in rows
    ]

    if len(set(content_ids)) != len(content_ids):
        raise RuntimeError(
            f"Duplikasi content_id pada KB {language}"
        )

    for row in rows:

        if row["language"] != language:
            raise RuntimeError(
                f"Bahasa tidak sesuai: {row['chunk_id']}"
            )

        if not row["chunk_text"].strip():
            raise RuntimeError(
                f"Chunk kosong: {row['chunk_id']}"
            )

    return rows


# ============================================================
# MEAN POOLING
# ============================================================

def mean_pooling(last_hidden_state, attention_mask):

    mask = attention_mask.unsqueeze(-1)

    sum_embeddings = (
        last_hidden_state * mask
    ).sum(dim=1)

    sum_mask = mask.sum(dim=1).clamp(min=1)

    return sum_embeddings / sum_mask


# ============================================================
# ENCODING PASSAGE
# ============================================================

@torch.inference_mode()
def encode_passages(
    texts,
    tokenizer,
    model,
):

    inputs = tokenizer(
        ["passage: " + text for text in texts],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(DEVICE)

    outputs = model(**inputs)

    embeddings = mean_pooling(
        outputs.last_hidden_state,
        inputs["attention_mask"],
    )

    embeddings = F.normalize(
        embeddings.float(),
        p=2,
        dim=1,
    )

    return (
        embeddings.cpu()
        .numpy()
        .astype("float32")
    )


# ============================================================
# MEMBANGUN FAISS INDEX
# ============================================================

def build_index(
    language,
    rows,
    tokenizer,
    model,
):

    print(
        f"\n===== INDEXING E5 {language.upper()} =====",
        flush=True,
    )

    index_path = (
        INDEX_DIR / f"e5_{language}.faiss"
    )

    metadata_path = (
        INDEX_DIR / f"e5_{language}_metadata.json"
    )

    for path in [index_path, metadata_path]:

        if path.exists():
            raise FileExistsError(
                f"File sudah tersedia: {path}"
            )

    index = faiss.IndexFlatIP(EMBEDDING_DIM)

    metadata = []

    start_time = time.time()

    for start in range(
        0,
        len(rows),
        BATCH_SIZE,
    ):

        batch = rows[start:start + BATCH_SIZE]

        texts = [
            row["chunk_text"]
            for row in batch
        ]

        vectors = encode_passages(
            texts,
            tokenizer,
            model,
        )

        if vectors.shape != (
            len(batch),
            EMBEDDING_DIM,
        ):
            raise RuntimeError(
                "Dimensi embedding tidak sesuai"
            )

        if not np.isfinite(vectors).all():
            raise RuntimeError(
                "Embedding mengandung NaN atau Inf"
            )

        index.add(
            np.ascontiguousarray(vectors)
        )

        for row in batch:

            metadata.append({
                "chunk_id": row["chunk_id"],
                "content_id": row["content_id"],
                "parent_id": row["parent_id"],
                "language": row["language"],
                "source": row["source"],
                "focus_area": row["focus_area"],
            })

        processed = min(
            start + BATCH_SIZE,
            len(rows),
        )

        if processed % 1000 < BATCH_SIZE or processed == len(rows):

            print(
                f"{language}: "
                f"{processed}/{len(rows)}",
                flush=True,
            )

    # ========================================================
    # VALIDASI
    # ========================================================

    assert index.ntotal == EXPECTED_DOCUMENTS
    assert len(metadata) == EXPECTED_DOCUMENTS
    assert index.d == EMBEDDING_DIM

    for i, row in enumerate(rows):
        assert (
            metadata[i]["content_id"]
            == row["content_id"]
        )

    # ========================================================
    # SIMPAN INDEX
    # ========================================================

    faiss.write_index(
        index,
        str(index_path),
    )

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2,
        )

    elapsed = time.time() - start_time

    print("\n===== HASIL INDEX =====")

    print("Bahasa:", language.upper())
    print("Jumlah vektor:", index.ntotal)
    print("Dimensi:", index.d)
    print("Metode:", "IndexFlatIP")
    print("Waktu:", round(elapsed / 60, 2), "menit")
    print("Indeks:", index_path.resolve())
    print("Metadata:", metadata_path.resolve())

    if DEVICE == "cuda":

        print(
            "Peak VRAM:",
            round(
                torch.cuda.max_memory_allocated()
                / 1024**3,
                3,
            ),
            "GiB",
        )

    print("STATUS: BERHASIL", flush=True)


# ============================================================
# MAIN
# ============================================================

def main():

    print("===== EXP-12: MULTILINGUAL-E5 + FAISS =====")

    print("Model:", MODEL_NAME)
    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)
    print("Max length:", MAX_LENGTH)

    if DEVICE != "cuda":
        raise RuntimeError(
            "CUDA tidak tersedia. "
            "EXP-12 direncanakan menggunakan GPU."
        )

    print("\nMemuat dataset...")

    en_rows = load_dataset("en")
    id_rows = load_dataset("id")

    # Pastikan urutan dan identitas dokumen sama.
    for en, id_ in zip(en_rows, id_rows):

        if en["content_id"] != id_["content_id"]:
            raise RuntimeError(
                "Urutan KB EN dan ID tidak sesuai"
            )

    print("KB EN:", len(en_rows))
    print("KB ID:", len(id_rows))

    print("\nMemuat tokenizer...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("Memuat model E5...", flush=True)

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        dtype=DTYPE,
    ).to(DEVICE).eval()

    torch.cuda.reset_peak_memory_stats()

    # ========================================================
    # INDEXING EN
    # ========================================================

    build_index(
        "en",
        en_rows,
        tokenizer,
        model,
    )

    gc.collect()
    torch.cuda.empty_cache()

    # ========================================================
    # INDEXING ID
    # ========================================================

    build_index(
        "id",
        id_rows,
        tokenizer,
        model,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("\n===== RINGKASAN EXP-12 =====")
    print("E5 EN:", EXPECTED_DOCUMENTS)
    print("E5 ID:", EXPECTED_DOCUMENTS)
    print("Dimensi:", EMBEDDING_DIM)
    print("FAISS:", "IndexFlatIP")
    print("STATUS: SELESAI")


if __name__ == "__main__":
    main()