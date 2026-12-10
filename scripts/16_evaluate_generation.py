import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from bert_score import BERTScorer
from rouge_score import rouge_scorer


# ============================================================
# KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "outputs/generation/exp17_qwen_generation_checkpoint.jsonl"
)

OUTPUT_DIR = ROOT / "outputs/evaluation"

MODEL_NAME = "bert-base-multilingual-cased"

BATCH_SIZE = 4

LANGUAGES = ["en", "id"]

SCENARIOS = [
    "BM25",
    "E5",
    "HYBRID_RRF_BGE",
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# ARGUMEN
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    return parser.parse_args()


# ============================================================
# MEMUAT DATA
# ============================================================

def load_data():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    rows = []

    with INPUT.open(encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            rows.append(json.loads(line))

    return rows


# ============================================================
# VALIDASI INPUT
# ============================================================

def validate_data(rows):

    required = {
        "job_id",
        "pair_id",
        "language",
        "scenario",
        "question",
        "reference",
        "answer",
        "status",
        "eos_detected",
    }

    job_ids = []

    for row in rows:

        missing = required - set(row)

        if missing:
            raise ValueError(
                f"Kolom hilang pada record: {missing}"
            )

        job_ids.append(row["job_id"])

        if row["language"] not in LANGUAGES:
            raise ValueError(
                f"Bahasa tidak valid: {row['language']}"
            )

        if row["scenario"] not in SCENARIOS:
            raise ValueError(
                f"Skenario tidak valid: {row['scenario']}"
            )

        if not isinstance(row["answer"], str):
            raise TypeError(
                f"Answer bukan string: {row['job_id']}"
            )

        if not isinstance(row["reference"], str):
            raise TypeError(
                f"Reference bukan string: {row['job_id']}"
            )

        if not row["reference"].strip():
            raise ValueError(
                f"Reference kosong: {row['job_id']}"
            )

    if len(job_ids) != len(set(job_ids)):
        raise RuntimeError("Ditemukan job_id duplikat")


# ============================================================
# ROUGE-L
# ============================================================

def calculate_rouge(rows):

    print("\nMenghitung ROUGE-L...", flush=True)

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=False,
    )

    results = []

    for index, row in enumerate(rows, 1):

        reference = row["reference"].strip()
        answer = row["answer"].strip()

        if not answer:
            score = 0.0

        else:

            score = scorer.score(
                reference,
                answer,
            )["rougeL"].fmeasure

        results.append(float(score))

        if index % 100 == 0:
            print(
                f"ROUGE-L: {index}/{len(rows)}",
                flush=True,
            )

    return results


# ============================================================
# BERTSCORE
# ============================================================

def calculate_bertscore(rows):

    print("\nMenghitung BERTScore...", flush=True)

    print("Model:", MODEL_NAME)
    print("Device:", DEVICE)

    scorer = BERTScorer(
        model_type=MODEL_NAME,
        num_layers=9,
        device=DEVICE,
        batch_size=BATCH_SIZE,
        rescale_with_baseline=False,
        lang="en",
    )

    results = [None] * len(rows)

    for language in LANGUAGES:

        indices = [
            i
            for i, row in enumerate(rows)
            if row["language"] == language
        ]

        if not indices:
            continue

        predictions = [
            rows[i]["answer"].strip()
            for i in indices
        ]

        references = [
            rows[i]["reference"].strip()
            for i in indices
        ]

        print(
            f"\nEvaluasi {language.upper()}: "
            f"{len(indices)} jawaban",
            flush=True,
        )

        with torch.inference_mode():

            _, _, f1 = scorer.score(
                predictions,
                references,
                batch_size=BATCH_SIZE,
                verbose=True,
            )

        scores = f1.cpu().tolist()

        for index, value in zip(indices, scores):
            results[index] = float(value)

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    print("===== EXP-18: EVALUASI GENERATIF QWEN =====")

    print("GPU tersedia:", torch.cuda.is_available())

    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    rows = load_data()

    validate_data(rows)

    full_count = len(rows)

    if args.limit is not None:

        if args.limit <= 0:
            raise ValueError("--limit harus > 0")

        rows = rows[:args.limit]

    print("\n===== DATA =====")

    print("Total checkpoint:", full_count)
    print("Jumlah dievaluasi:", len(rows))

    print(
        "Status:",
        dict(Counter(r["status"] for r in rows)),
    )

    print(
        "Bahasa:",
        dict(Counter(r["language"] for r in rows)),
    )

    print(
        "Skenario:",
        dict(Counter(r["scenario"] for r in rows)),
    )

    # ============================================
    # METRIK
    # ============================================

    rouge_scores = calculate_rouge(rows)

    bert_scores = calculate_bertscore(rows)

    # ============================================
    # DATAFRAME
    # ============================================

    records = []

    for row, rouge, bert in zip(
        rows,
        rouge_scores,
        bert_scores,
    ):

        records.append({
            "job_id": row["job_id"],
            "pair_id": row["pair_id"],
            "language": row["language"],
            "scenario": row["scenario"],
            "question": row["question"],
            "reference": row["reference"],
            "answer": row["answer"],
            "status": row["status"],
            "eos_detected": row["eos_detected"],
            "input_tokens": row.get("input_tokens"),
            "output_tokens": row.get("output_tokens"),
            "rouge_l_f1": rouge,
            "bertscore_f1": bert,
        })

    df = pd.DataFrame(records)

    # ============================================
    # VALIDASI
    # ============================================

    if df["job_id"].duplicated().any():
        raise RuntimeError("Duplikasi job_id")

    if df[[
        "rouge_l_f1",
        "bertscore_f1",
    ]].isna().any().any():

        raise RuntimeError(
            "Ditemukan skor evaluasi kosong"
        )

    # ============================================
    # RINGKASAN
    # ============================================

    summary = (
        df.groupby(
            ["language", "scenario"]
        )[[
            "rouge_l_f1",
            "bertscore_f1",
        ]]
        .agg(["mean", "std", "count"])
    )

    # ============================================
    # OUTPUT
    # ============================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        f"pilot_{args.limit}"
        if args.limit is not None
        else "full_1800"
    )

    metrics_path = (
        OUTPUT_DIR
        / f"exp18_generation_metrics_{suffix}.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / f"exp18_generation_summary_{suffix}.csv"
    )

    if metrics_path.exists() or summary_path.exists():
        raise FileExistsError(
            "File output sudah ada. "
            "Pindahkan atau beri nama lain sebelum menjalankan ulang."
        )

    df.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        summary_path,
    )

    print("\n===== RINGKASAN HASIL =====")

    print(summary.round(4))

    print("\n===== VALIDASI =====")

    print("Total record:", len(df))

    print(
        "Job unik:",
        df["job_id"].nunique(),
    )

    print(
        "Skor kosong:",
        df[[
            "rouge_l_f1",
            "bertscore_f1",
        ]].isna().sum().to_dict(),
    )

    print("\n===== OUTPUT =====")

    print("Metrik:", metrics_path)

    print("Ringkasan:", summary_path)

    print("\nSTATUS: SELESAI")


if __name__ == "__main__":
    main()