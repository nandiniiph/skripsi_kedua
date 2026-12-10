import csv
import gc
import json
import pickle
import re
import time
from collections import Counter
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
OUTPUTS = ROOT / "outputs/evaluation"

OUTPUTS.mkdir(parents=True, exist_ok=True)

QA_PATH = DATA / "evaluation_pairs_final.csv"
GT_PATH = DATA / "ground_truth_final.csv"

POOL_PATH = DATA / "retrieval_pool_candidates.csv"
QUEUE_PATH = DATA / "retrieval_pool_review_queue.csv"
REPORT_PATH = OUTPUTS / "exp15b_pooling_report.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

E5_NAME = "intfloat/multilingual-e5-base"
BGE_NAME = "BAAI/bge-reranker-v2-m3"

TOP_K = 50
RRF_K = 60
RERANK_K = 10
POOL_K = 5

METHODS = ["BM25", "E5", "HYBRID_RRF_BGE"]

KEY = ["pair_id", "language", "content_id"]


def read_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def tokenize_bm25(text):
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def write_csv(path, rows, fields):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_retrieval_data(language):

    kb = read_csv(DATA / f"kb_{language}_final.csv")

    # Hanya memuat indeks pickle yang dibuat sendiri.
    with (INDEXES / f"bm25_{language}.pkl").open("rb") as f:
        bm25 = pickle.load(f)

    bm25_meta = read_json(
        INDEXES / f"bm25_{language}_metadata.json"
    )

    e5_index = faiss.read_index(
        str(INDEXES / f"e5_{language}.faiss")
    )

    e5_meta = read_json(
        INDEXES / f"e5_{language}_metadata.json"
    )

    assert len(kb) == 31041
    assert len(bm25_meta) == len(kb)
    assert len(e5_meta) == len(kb)
    assert e5_index.ntotal == len(kb)

    for i, row in enumerate(kb):
        cid = row["content_id"]

        assert bm25_meta[i]["content_id"] == cid
        assert e5_meta[i]["content_id"] == cid

    return (
        kb,
        bm25,
        bm25_meta,
        e5_index,
        e5_meta,
    )


def load_e5():

    tokenizer = AutoTokenizer.from_pretrained(E5_NAME)

    model = AutoModel.from_pretrained(
        E5_NAME,
        dtype=DTYPE
    ).to(DEVICE).eval()

    return tokenizer, model


@torch.inference_mode()
def encode_query(question, tokenizer, model):

    inputs = tokenizer(
        ["query: " + question],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    ).to(DEVICE)

    outputs = model(**inputs)

    hidden = outputs.last_hidden_state

    mask = inputs["attention_mask"].unsqueeze(-1)

    pooled = (
        (hidden * mask).sum(dim=1)
        / mask.sum(dim=1).clamp(min=1)
    )

    vector = F.normalize(
        pooled.float(),
        p=2,
        dim=1
    )

    return vector.cpu().numpy().astype("float32")


def rrf_fusion(bm25_ids, e5_ids):

    scores = {}

    for ranking in (bm25_ids, e5_ids):

        for rank, cid in enumerate(ranking, 1):

            scores[cid] = (
                scores.get(cid, 0)
                + 1 / (RRF_K + rank)
            )

    return sorted(
        scores,
        key=lambda cid: (-scores[cid], cid)
    )[:TOP_K]


def load_bge():

    tokenizer = AutoTokenizer.from_pretrained(BGE_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        BGE_NAME,
        dtype=DTYPE
    ).to(DEVICE).eval()

    return tokenizer, model


@torch.inference_mode()
def rerank(question, candidate_ids, lookup, tokenizer, model):

    scores = []

    for start in range(0, len(candidate_ids), 4):

        batch = candidate_ids[start:start + 4]

        pairs = [
            (question, lookup[cid]["chunk_text"])
            for cid in batch
        ]

        inputs = tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(DEVICE)

        logits = model(**inputs).logits

        scores.extend(
            logits.float().view(-1).cpu().tolist()
        )

    ranking = sorted(
        zip(candidate_ids, scores),
        key=lambda item: (-item[1], item[0])
    )

    return [cid for cid, _ in ranking]


def main():

    start_time = time.time()

    # Lindungi hasil eksperimen sebelumnya.
    for path in [POOL_PATH, QUEUE_PATH, REPORT_PATH]:
        if path.exists():
            raise FileExistsError(
                f"Output sudah ada: {path}"
            )

    print("===== EXP-15B: POOLED RETRIEVAL =====")
    print("Device:", DEVICE)

    qa = read_csv(QA_PATH)
    gt = read_csv(GT_PATH)

    assert len(qa) == 300
    assert len(gt) == 1250

    # Ground truth harus unik.
    gt_lookup = {}

    for row in gt:
        key = (
            row["pair_id"],
            row["language"],
            row["content_id"]
        )

        if key in gt_lookup:
            raise ValueError(f"Duplikasi ground truth: {key}")

        gt_lookup[key] = row

    # Penampung ranking lengkap dan kandidat pool.
    pool = {}
    ranking_count = Counter()

    for language in ["en", "id"]:

        print(f"\n===== RETRIEVAL {language.upper()} =====")

        (
            kb,
            bm25,
            bm25_meta,
            e5_index,
            e5_meta
        ) = load_retrieval_data(language)

        lookup = {
            row["content_id"]: row
            for row in kb
        }

        tokenizer, e5_model = load_e5()

        intermediate = []

        # Tahap pertama: BM25, E5, dan RRF.
        for index, row in enumerate(qa, 1):

            question = row[f"question_{language}"]
            pair_id = row["pair_id"]

            bm25_scores = bm25.get_scores(
                tokenize_bm25(question)
            )

            positions = np.argsort(
                -bm25_scores,
                kind="stable"
            )[:TOP_K]

            bm25_ids = [
                bm25_meta[int(i)]["content_id"]
                for i in positions
            ]

            vector = encode_query(
                question,
                tokenizer,
                e5_model
            )

            _, positions = e5_index.search(
                vector,
                TOP_K
            )

            e5_ids = [
                e5_meta[int(i)]["content_id"]
                for i in positions[0]
                if i >= 0
            ]

            rrf_ids = rrf_fusion(
                bm25_ids,
                e5_ids
            )

            intermediate.append({
                "pair_id": pair_id,
                "language": language,
                "question": question,
                "bm25": bm25_ids,
                "e5": e5_ids,
                "rrf": rrf_ids
            })

            if index % 25 == 0:
                print(
                    f"Retrieval: {index}/300",
                    flush=True
                )

        # Bebaskan GPU sebelum BGE.
        del e5_model
        del tokenizer

        gc.collect()

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        bge_tokenizer, bge_model = load_bge()

        # Tahap kedua: BGE dan pooling.
        for index, item in enumerate(intermediate, 1):

            rrf_ids = item["rrf"]

            top10 = rrf_ids[:RERANK_K]

            reranked = rerank(
                item["question"],
                top10,
                lookup,
                bge_tokenizer,
                bge_model
            )

            hybrid_ids = (
                reranked
                + rrf_ids[RERANK_K:]
            )

            assert len(hybrid_ids) == TOP_K
            assert len(set(hybrid_ids)) == TOP_K

            rankings = {
                "BM25": item["bm25"],
                "E5": item["e5"],
                "HYBRID_RRF_BGE": hybrid_ids
            }

            for method, ranking in rankings.items():

                ranking_count[method] += 1

                for rank, cid in enumerate(ranking, 1):

                    # Simpan ranking hingga Top-50 dalam
                    # kandidat gabungan agar dapat diaudit.
                    key = (
                        item["pair_id"],
                        language,
                        cid
                    )

                    if key not in pool:

                        source = lookup[cid]

                        pool[key] = {
                            "pair_id": item["pair_id"],
                            "language": language,
                            "question": item["question"],
                            "chunk_id": source["chunk_id"],
                            "content_id": cid,
                            "parent_id": source["parent_id"],
                            "source": source["source"],
                            "focus_area": source["focus_area"],
                            "chunk_text": source["chunk_text"],
                            "rank_bm25": "",
                            "rank_e5": "",
                            "rank_hybrid": "",
                            "in_pool_top5": False
                        }

                    rank_col = {
                        "BM25": "rank_bm25",
                        "E5": "rank_e5",
                        "HYBRID_RRF_BGE": "rank_hybrid"
                    }[method]

                    pool[key][rank_col] = rank

                    if rank <= POOL_K:
                        pool[key]["in_pool_top5"] = True

            if index % 25 == 0:
                print(
                    f"Reranking: {index}/300",
                    flush=True
                )

        del bge_model
        del bge_tokenizer

        gc.collect()

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Gabungkan dengan label lama.
    candidates = []
    review_queue = []

    for key, row in pool.items():

        old = gt_lookup.get(key)

        row["existing_relevant"] = (
            old["relevant_final"]
            if old is not None
            else ""
        )

        row["existing_label_source"] = (
            old["label_source"]
            if old is not None
            else ""
        )

        candidates.append(row)

        if row["in_pool_top5"] and old is None:

            review_queue.append({
                **row,
                "final_relevant": "",
                "review_notes": "",
                "review_status": "PENDING_REVIEW"
            })

    candidates.sort(
        key=lambda r: (
            r["pair_id"],
            r["language"],
            r["content_id"]
        )
    )

    review_queue.sort(
        key=lambda r: (
            r["pair_id"],
            r["language"],
            r["content_id"]
        )
    )

    pool_fields = [
        "pair_id",
        "language",
        "question",
        "chunk_id",
        "content_id",
        "parent_id",
        "source",
        "focus_area",
        "chunk_text",
        "rank_bm25",
        "rank_e5",
        "rank_hybrid",
        "in_pool_top5",
        "existing_relevant",
        "existing_label_source"
    ]

    queue_fields = pool_fields + [
        "final_relevant",
        "review_notes",
        "review_status"
    ]

    write_csv(
        POOL_PATH,
        candidates,
        pool_fields
    )

    write_csv(
        QUEUE_PATH,
        review_queue,
        queue_fields
    )

    pool_top5 = [
        row for row in candidates
        if row["in_pool_top5"]
    ]

    report = {
        "experiment": "EXP-15B",
        "device": DEVICE,
        "qa_pairs": len(qa),
        "bilingual_queries": len(qa) * 2,
        "top_k": TOP_K,
        "rrf_k": RRF_K,
        "rerank_k": RERANK_K,
        "pool_k": POOL_K,
        "methods": METHODS,
        "retrieval_queries_per_method": dict(ranking_count),
        "unique_candidates_top50": len(candidates),
        "unique_candidates_top5_pool": len(pool_top5),
        "new_candidates_to_annotate": len(review_queue),
        "elapsed_minutes": round(
            (time.time() - start_time) / 60,
            2
        )
    }

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n===== HASIL EXP-15B =====")
    print("Total QA:", len(qa))
    print("Pertanyaan bilingual:", len(qa) * 2)
    print("Kandidat unik Top-50:", len(candidates))
    print("Kandidat unik pool Top-5:", len(pool_top5))
    print("Kandidat baru perlu anotasi:", len(review_queue))
    print("Waktu (menit):", report["elapsed_minutes"])

    print("\nOutput kandidat:", POOL_PATH)
    print("Output antrean:", QUEUE_PATH)
    print("Laporan:", REPORT_PATH)

    print("\nSTATUS: SELESAI")


if __name__ == "__main__":
    main()