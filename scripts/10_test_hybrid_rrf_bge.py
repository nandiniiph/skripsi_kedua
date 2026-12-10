import csv
import gc
import json
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
)


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/bilingual"
INDEXES = ROOT / "indexes"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

TOP_K = 50
RRF_K = 60
RERANK_K = 10
EVIDENCE_K = 3
BATCH_SIZE = 4


def tokenize_bm25(text):
    return re.findall(
        r"\w+",
        text.lower(),
        flags=re.UNICODE
    )


def load_data(language):

    with (
        INDEXES / f"bm25_{language}.pkl"
    ).open("rb") as f:
        bm25 = pickle.load(f)

    with (
        INDEXES / f"bm25_{language}_metadata.json"
    ).open(encoding="utf-8") as f:
        bm25_meta = json.load(f)

    faiss_index = faiss.read_index(
        str(INDEXES / f"e5_{language}.faiss")
    )

    with (
        INDEXES / f"e5_{language}_metadata.json"
    ).open(encoding="utf-8") as f:
        e5_meta = json.load(f)

    with (
        DATA / f"kb_{language}_final.csv"
    ).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 31041
    assert len(bm25_meta) == 31041
    assert len(e5_meta) == 31041
    assert faiss_index.ntotal == 31041

    for i, row in enumerate(rows):
        cid = row["content_id"]

        assert bm25_meta[i]["content_id"] == cid
        assert e5_meta[i]["content_id"] == cid

    lookup = {
        row["content_id"]: row
        for row in rows
    }

    return {
        "bm25": bm25,
        "bm25_meta": bm25_meta,
        "faiss_index": faiss_index,
        "e5_meta": e5_meta,
        "lookup": lookup,
    }


def mean_pooling(hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1)

    return (
        (hidden * mask).sum(dim=1)
        / mask.sum(dim=1).clamp(min=1)
    )


@torch.inference_mode()
def encode_query(question, tokenizer, model):

    inputs = tokenizer(
        ["query: " + question],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(DEVICE)

    outputs = model(**inputs)

    pooled = mean_pooling(
        outputs.last_hidden_state,
        inputs["attention_mask"],
    )

    vector = F.normalize(
        pooled.float(),
        p=2,
        dim=1,
    )

    return vector.cpu().numpy().astype("float32")


def rrf_fusion(bm25_ids, e5_ids):

    scores = {}

    for ranking in [bm25_ids, e5_ids]:

        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = (
                scores.get(cid, 0)
                + 1 / (RRF_K + rank)
            )

    return sorted(
        scores,
        key=lambda cid: (-scores[cid], cid)
    )


def retrieve_candidates(
    language,
    question,
    data,
    e5_tokenizer,
    e5_model,
):

    bm25 = data["bm25"]

    scores = bm25.get_scores(
        tokenize_bm25(question)
    )

    positions = np.argsort(
        -scores,
        kind="stable",
    )[:TOP_K]

    bm25_ids = [
        data["bm25_meta"][int(i)]["content_id"]
        for i in positions
    ]

    query_vector = encode_query(
        question,
        e5_tokenizer,
        e5_model,
    )

    _, positions = data["faiss_index"].search(
        query_vector,
        TOP_K,
    )

    e5_ids = [
        data["e5_meta"][int(i)]["content_id"]
        for i in positions[0]
        if i >= 0
    ]

    rrf_ids = rrf_fusion(
        bm25_ids,
        e5_ids,
    )

    return {
        "language": language,
        "question": question,
        "lookup": data["lookup"],
        "bm25_ids": bm25_ids,
        "e5_ids": e5_ids,
        "rrf_ids": rrf_ids,
    }


@torch.inference_mode()
def rerank(question, texts, tokenizer, model):

    scores = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            [(question, text) for text in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(DEVICE)

        logits = model(**inputs).logits

        scores.extend(
            logits.float().view(-1).cpu().tolist()
        )

    return scores


def print_results(result, bge_tokenizer, bge_model):

    language = result["language"]
    question = result["question"]
    lookup = result["lookup"]

    bm25_ids = result["bm25_ids"]
    e5_ids = result["e5_ids"]
    rrf_ids = result["rrf_ids"]

    top10 = rrf_ids[:RERANK_K]

    texts = [
        lookup[cid]["chunk_text"]
        for cid in top10
    ]

    bge_scores = rerank(
        question,
        texts,
        bge_tokenizer,
        bge_model,
    )

    reranked = sorted(
        zip(top10, bge_scores),
        key=lambda item: (-item[1], item[0])
    )

    final_ids = (
        [cid for cid, _ in reranked]
        + rrf_ids[RERANK_K:TOP_K]
    )

    assert len(final_ids) == TOP_K
    assert len(set(final_ids)) == TOP_K

    print("\n" + "=" * 65)
    print("BAHASA:", language.upper())
    print("PERTANYAAN:", question)

    print("\n===== BM25 TOP-3 =====")

    for rank, cid in enumerate(bm25_ids[:3], 1):
        print(rank, cid, lookup[cid]["focus_area"])

    print("\n===== E5 TOP-3 =====")

    for rank, cid in enumerate(e5_ids[:3], 1):
        print(rank, cid, lookup[cid]["focus_area"])

    print("\n===== RRF TOP-3 =====")

    for rank, cid in enumerate(rrf_ids[:3], 1):
        print(rank, cid, lookup[cid]["focus_area"])

    print("\n===== BGE RERANKED TOP-10 =====")

    for rank, (cid, score) in enumerate(reranked, 1):
        print(
            rank,
            cid,
            "score:",
            round(score, 4),
            lookup[cid]["focus_area"]
        )

    print("\n===== EVIDENCE TOP-3 =====")

    for rank, cid in enumerate(
        final_ids[:EVIDENCE_K],
        1,
    ):
        print(
            rank,
            cid,
            lookup[cid]["focus_area"]
        )
        print(lookup[cid]["chunk_text"][:200])


def main():

    if DEVICE != "cuda":
        raise RuntimeError("CUDA tidak tersedia")

    print("===== EXP-13B: HYBRID RRF + BGE =====")

    print("GPU:", torch.cuda.get_device_name(0))

    with (
        DATA / "evaluation_pairs_final.csv"
    ).open(encoding="utf-8-sig", newline="") as f:
        qa_rows = list(csv.DictReader(f))

    assert len(qa_rows) == 300

    # Uji menggunakan pertanyaan QA0001.
    qa = qa_rows[0]

    tests = [
        ("en", qa["question_en"]),
        ("id", qa["question_id"]),
    ]

    print("\nMemuat E5...", flush=True)

    e5_tokenizer = AutoTokenizer.from_pretrained(
        "intfloat/multilingual-e5-base"
    )

    e5_model = AutoModel.from_pretrained(
        "intfloat/multilingual-e5-base",
        dtype=DTYPE,
    ).to(DEVICE).eval()

    candidates = []

    for language, question in tests:

        data = load_data(language)

        result = retrieve_candidates(
            language,
            question,
            data,
            e5_tokenizer,
            e5_model,
        )

        candidates.append(result)

    del e5_model
    del e5_tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    print("\nMemuat BGE-reranker...", flush=True)

    bge_tokenizer = AutoTokenizer.from_pretrained(
        "BAAI/bge-reranker-v2-m3"
    )

    bge_model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            "BAAI/bge-reranker-v2-m3",
            dtype=DTYPE,
        )
        .to(DEVICE)
        .eval()
    )

    for result in candidates:

        print_results(
            result,
            bge_tokenizer,
            bge_model,
        )

    print("\n===== HASIL EXP-13B =====")

    print("BM25: BERJALAN")
    print("E5: BERJALAN")
    print("RRF k=60: BERJALAN")
    print("BGE-reranker: BERJALAN")
    print("Evidence Top-3: BERJALAN")
    print("STATUS: SELESAI")


if __name__ == "__main__":
    main()