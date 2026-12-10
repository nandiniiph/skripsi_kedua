import csv
import gc
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
)


# ============================================================
# KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/bilingual"
INDEXES = ROOT / "indexes"
OUTPUT = ROOT / "outputs/retrieval"

OUTPUT.mkdir(parents=True, exist_ok=True)

QA_PATH = DATA / "evaluation_pairs_final.csv"
GT_PATH = DATA / "ground_truth_final.csv"

RANKING_PATH = OUTPUT / "retrieval_rankings_exp15.jsonl"
METRICS_PATH = OUTPUT / "retrieval_metrics_exp15.csv"
SUMMARY_PATH = OUTPUT / "retrieval_summary_exp15.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

E5_NAME = "intfloat/multilingual-e5-base"
BGE_NAME = "BAAI/bge-reranker-v2-m3"

TOP_K = 50
RRF_K = 60
RERANK_K = 10

SCENARIOS = [
    "BM25",
    "E5",
    "HYBRID_RRF_BGE",
]

METRICS = [
    "recall@1",
    "recall@3",
    "recall@5",
    "precision@3",
    "mrr@50",
]


# ============================================================
# LOAD DATA
# ============================================================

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

    return re.findall(
        r"\w+",
        text.lower(),
        flags=re.UNICODE
    )


def load_indexes(language):

    kb = read_csv(
        DATA / f"kb_{language}_final.csv"
    )

    # Hanya memuat pickle indeks yang dibuat sendiri.
    with (
        INDEXES / f"bm25_{language}.pkl"
    ).open("rb") as f:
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

    lookup = {
        row["content_id"]: row
        for row in kb
    }

    return (
        bm25,
        bm25_meta,
        e5_index,
        e5_meta,
        lookup
    )


# ============================================================
# E5 QUERY ENCODING
# ============================================================

def load_e5():

    tokenizer = AutoTokenizer.from_pretrained(
        E5_NAME
    )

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

    mask = inputs[
        "attention_mask"
    ].unsqueeze(-1)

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


# ============================================================
# RRF
# ============================================================

def rrf_fusion(bm25_ids, e5_ids):

    scores = {}

    for ranking in [bm25_ids, e5_ids]:

        for rank, cid in enumerate(
            ranking,
            start=1
        ):

            scores[cid] = (
                scores.get(cid, 0)
                + 1 / (RRF_K + rank)
            )

    return sorted(
        scores,
        key=lambda cid: (-scores[cid], cid)
    )[:TOP_K]


# ============================================================
# BGE RERANKING
# ============================================================

def load_bge():

    tokenizer = AutoTokenizer.from_pretrained(
        BGE_NAME
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            BGE_NAME,
            dtype=DTYPE
        )
        .to(DEVICE)
        .eval()
    )

    return tokenizer, model


@torch.inference_mode()
def rerank(
    question,
    candidate_ids,
    lookup,
    tokenizer,
    model
):

    scores = []

    for start in range(
        0,
        len(candidate_ids),
        4
    ):

        batch = candidate_ids[
            start:start + 4
        ]

        pairs = [
            (
                question,
                lookup[cid]["chunk_text"]
            )
            for cid in batch
        ]

        inputs = tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(DEVICE)

        logits = model(
            **inputs
        ).logits

        scores.extend(
            logits.float()
            .view(-1)
            .cpu()
            .tolist()
        )

    ranking = sorted(
        zip(candidate_ids, scores),
        key=lambda x: (-x[1], x[0])
    )

    return [
        cid
        for cid, _ in ranking
    ]


# ============================================================
# METRIK RETRIEVAL
# ============================================================

def calculate_metrics(ranking, relevant_ids):

    if len(relevant_ids) == 0:

        return {
            "recall@1": np.nan,
            "recall@3": np.nan,
            "recall@5": np.nan,
            "precision@3": np.nan,
            "mrr@50": np.nan,
            "evaluation_status": "NO_POSITIVE_LABEL",
        }

    result = {}

    for k in [1, 3, 5]:

        retrieved = set(ranking[:k])

        hits = len(
            retrieved & relevant_ids
        )

        result[f"recall@{k}"] = (
            hits / len(relevant_ids)
        )

    result["precision@3"] = (
        len(
            set(ranking[:3]) & relevant_ids
        ) / 3
    )

    reciprocal_rank = 0.0

    for rank, cid in enumerate(
        ranking[:50],
        start=1
    ):

        if cid in relevant_ids:

            reciprocal_rank = 1 / rank
            break

    result["mrr@50"] = reciprocal_rank

    result["evaluation_status"] = "EVALUATED"

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("===== EXP-15: EVALUASI RETRIEVAL =====")
    print("Device:", DEVICE)

    # Hindari menimpa hasil eksperimen sebelumnya.
    for path in [
        RANKING_PATH,
        METRICS_PATH,
        SUMMARY_PATH
    ]:
        if path.exists():
            raise FileExistsError(
                f"Output sudah ada: {path}"
            )

    qa = read_csv(QA_PATH)
    gt = read_csv(GT_PATH)

    assert len(qa) == 300
    assert len(gt) == 1250

    relevant_lookup = defaultdict(set)

    gt_keys = set()

    for row in gt:

        key = (
            row["pair_id"],
            row["language"],
            row["content_id"]
        )

        assert key not in gt_keys
        gt_keys.add(key)

        assert row["relevant_final"] in ["0", "1"]

        if row["relevant_final"] == "1":

            relevant_lookup[
                (
                    row["pair_id"],
                    row["language"]
                )
            ].add(row["content_id"])

    # Simpan hasil sementara dalam memori.
    retrieval_results = []

    for language in ["en", "id"]:

        print(
            f"\n===== RETRIEVAL {language.upper()} =====",
            flush=True
        )

        (
            bm25,
            bm25_meta,
            e5_index,
            e5_meta,
            lookup
        ) = load_indexes(language)

        e5_tokenizer, e5_model = load_e5()

        intermediate = []

        for index, row in enumerate(qa, 1):

            pair_id = row["pair_id"]
            question = row[f"question_{language}"]

            # BM25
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

            # E5
            vector = encode_query(
                question,
                e5_tokenizer,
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

            # RRF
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

            if index % 50 == 0:
                print(
                    f"Retrieval: {index}/300",
                    flush=True
                )

        # Bebaskan E5 sebelum memuat BGE.
        del e5_model
        del e5_tokenizer

        gc.collect()

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        bge_tokenizer, bge_model = load_bge()

        print("Memuat BGE selesai.", flush=True)

        for index, item in enumerate(
            intermediate,
            start=1
        ):

            top10 = item["rrf"][:RERANK_K]

            reranked = rerank(
                item["question"],
                top10,
                lookup,
                bge_tokenizer,
                bge_model
            )

            hybrid_ids = (
                reranked
                + item["rrf"][RERANK_K:]
            )

            rankings = {
                "BM25": item["bm25"],
                "E5": item["e5"],
                "HYBRID_RRF_BGE": hybrid_ids
            }

            relevant_ids = relevant_lookup[
                (
                    item["pair_id"],
                    language
                )
            ]

            for scenario, ranking in rankings.items():

                assert len(ranking) == TOP_K
                assert len(set(ranking)) == TOP_K

                metrics = calculate_metrics(
                    ranking,
                    relevant_ids
                )

                retrieval_results.append({
                    "pair_id": item["pair_id"],
                    "language": language,
                    "scenario": scenario,
                    "question": item["question"],
                    "ranking_ids": ranking,
                    "evidence_ids": ranking[:3],
                    "positive_count": len(relevant_ids),
                    **metrics
                })

            if index % 50 == 0:
                print(
                    f"Evaluasi: {index}/300",
                    flush=True
                )

        del bge_model
        del bge_tokenizer

        gc.collect()

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # ========================================================
    # SIMPAN RANKING
    # ========================================================

    assert len(retrieval_results) == 1800

    with RANKING_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        for row in retrieval_results:

            clean = {}

            for key, value in row.items():

                if isinstance(value, float) and np.isnan(value):
                    clean[key] = None
                else:
                    clean[key] = value

            f.write(
                json.dumps(
                    clean,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )

    # ========================================================
    # SIMPAN METRIK
    # ========================================================

    metric_rows = []

    for row in retrieval_results:

        metric_rows.append({
            key: value
            for key, value in row.items()
            if key not in [
                "ranking_ids",
                "evidence_ids"
            ]
        })

    df = pd.DataFrame(metric_rows)

    assert len(df) == 1800

    assert not df.duplicated(
        ["pair_id", "language", "scenario"]
    ).any()

    df.to_csv(
        METRICS_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    summary = (
        df.groupby(
            ["language", "scenario"]
        )[METRICS]
        .agg(["mean", "std", "count"])
    )

    summary.to_csv(
        SUMMARY_PATH,
        encoding="utf-8-sig"
    )

    print("\n===== RINGKASAN HASIL =====")

    print(
        df.groupby(
            ["language", "scenario"]
        )[METRICS]
        .mean()
        .round(4)
    )

    print("\n===== CAKUPAN EVALUASI =====")

    print(
        df.groupby(
            [
                "language",
                "scenario",
                "evaluation_status"
            ]
        ).size()
    )

    print("\n===== VALIDASI =====")

    print("Total record:", len(df))

    print(
        "Job unik:",
        df[
            ["pair_id", "language", "scenario"]
        ].drop_duplicates().shape[0]
    )

    valid = df[
        df["evaluation_status"] == "EVALUATED"
    ]

    print(
        "Skor kosong pada data valid:",
        valid[METRICS].isna().sum().to_dict()
    )

    assert valid[METRICS].notna().all().all()

    print("\n===== FILE OUTPUT =====")
    print("Ranking:", RANKING_PATH)
    print("Metrik:", METRICS_PATH)
    print("Ringkasan:", SUMMARY_PATH)

    print("\nSTATUS: SELESAI")


if __name__ == "__main__":
    main()