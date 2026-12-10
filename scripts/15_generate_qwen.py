import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)


# ============================================================
# KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/bilingual"
RETRIEVAL = ROOT / "outputs/retrieval"
OUTPUT = ROOT / "outputs/generation"

OUTPUT.mkdir(parents=True, exist_ok=True)

RANKING_PATH = (
    RETRIEVAL / "retrieval_rankings_exp15.jsonl"
)

QA_PATH = DATA / "evaluation_pairs_final.csv"

CHECKPOINT = (
    OUTPUT / "exp17_qwen_generation_checkpoint.jsonl"
)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DTYPE = (
    torch.float16
    if DEVICE == "cuda"
    else torch.float32
)

MAX_INPUT_TOKENS = 3072
MAX_NEW_TOKENS = 256

SCENARIOS = [
    "BM25",
    "E5",
    "HYBRID_RRF_BGE",
]


# ============================================================
# MEMBACA DATA
# ============================================================

def read_jsonl(path):

    rows = []

    with path.open(encoding="utf-8") as f:

        for line in f:

            if line.strip():
                rows.append(json.loads(line))

    return rows


def read_csv(path):

    import csv

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def prepare_data():

    rankings = read_jsonl(RANKING_PATH)

    assert len(rankings) == 1800

    qa_rows = read_csv(QA_PATH)

    assert len(qa_rows) == 300

    qa_lookup = {
        row["pair_id"]: row
        for row in qa_rows
    }

    kb_lookup = {}

    for language in ["en", "id"]:

        kb_rows = read_csv(
            DATA / f"kb_{language}_final.csv"
        )

        assert len(kb_rows) == 31041

        kb_lookup[language] = {
            row["content_id"]: row
            for row in kb_rows
        }

    records = []

    for row in rankings:

        pair_id = row["pair_id"]
        language = row["language"]
        scenario = row["scenario"]

        assert scenario in SCENARIOS
        assert pair_id in qa_lookup

        question = qa_lookup[
            pair_id
        ][f"question_{language}"]

        reference = qa_lookup[
            pair_id
        ][f"answer_{language}"]

        assert question.strip()
        assert reference.strip()

        # Pastikan pertanyaan sesuai dengan retrieval.
        assert question.strip() == row["question"].strip()

        evidence_ids = row["evidence_ids"]

        assert len(evidence_ids) == 3

        evidence_texts = []

        for cid in evidence_ids:

            assert cid in kb_lookup[language]

            evidence_texts.append(
                kb_lookup[language][cid]["chunk_text"]
            )

        job_id = (
            f"{pair_id}:{language}:{scenario}"
        )

        records.append({
            "job_id": job_id,
            "pair_id": pair_id,
            "language": language,
            "scenario": scenario,
            "question": question,
            "reference": reference,
            "evidence_ids": evidence_ids,
            "evidence_texts": evidence_texts,
        })

    records.sort(
        key=lambda row: (
            row["pair_id"],
            row["language"],
            SCENARIOS.index(row["scenario"])
        )
    )

    assert len(records) == 1800

    assert len({
        row["job_id"]
        for row in records
    }) == 1800

    return records


# ============================================================
# PROMPT
# ============================================================

def build_messages(language, question, evidence_texts):

    context = "\n\n".join(
        f"[Evidence {i}]\n{text}"
        for i, text in enumerate(
            evidence_texts,
            start=1
        )
    )

    if language == "id":

        system = (
            "Anda adalah asisten informasi kesehatan. "
            "Jawab pertanyaan dalam bahasa Indonesia. "
            "Gunakan hanya fakta yang didukung oleh evidence. "
            "Jangan menambahkan penyakit, gejala, obat, "
            "angka, atau hubungan medis yang tidak ada "
            "dalam evidence. "
            "Jawab secara langsung dan ringkas, "
            "sebaiknya 2 sampai 4 kalimat. "
            "Jangan menampilkan instruksi, proses berpikir, "
            "atau analisis internal. "
            "Jika informasi tidak cukup, katakan bahwa "
            "informasi yang tersedia tidak cukup "
            "untuk menjawab pertanyaan."
        )

        user = (
            f"Evidence:\n{context}\n\n"
            f"Pertanyaan:\n{question}\n\n"
            "Berikan hanya jawaban akhir."
        )

    else:

        system = (
            "You are a medical information assistant. "
            "Answer in English using only facts supported "
            "by the provided evidence. "
            "Do not introduce unsupported medical claims, "
            "diseases, symptoms, treatments, or numbers. "
            "Answer directly and concisely, preferably "
            "in 2 to 4 sentences. "
            "Do not output instructions, internal reasoning, "
            "or analysis. "
            "If the evidence is insufficient, say that "
            "the available information is insufficient."
        )

        user = (
            f"Evidence:\n{context}\n\n"
            f"Question:\n{question}\n\n"
            "Provide only the final answer."
        )

    return [
        {
            "role": "system",
            "content": system
        },
        {
            "role": "user",
            "content": user
        }
    ]


# ============================================================
# CHECKPOINT
# ============================================================

def load_completed():

    if not CHECKPOINT.exists():
        return {}

    saved = {}

    for row in read_jsonl(CHECKPOINT):

        job_id = row["job_id"]

        if job_id in saved:
            raise RuntimeError(
                f"Duplikasi checkpoint: {job_id}"
            )

        saved[job_id] = row

    return saved


def save_result(result):

    with CHECKPOINT.open(
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            json.dumps(
                result,
                ensure_ascii=False
            ) + "\n"
        )

        f.flush()


# ============================================================
# GENERASI
# ============================================================

@torch.inference_mode()
def generate_answer(
    tokenizer,
    model,
    language,
    question,
    evidence_texts
):

    messages = build_messages(
        language,
        question,
        evidence_texts
    )

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(DEVICE)

    input_tokens = inputs["input_ids"].shape[-1]

    if input_tokens > MAX_INPUT_TOKENS:

        return {
            "answer": "",
            "input_tokens": input_tokens,
            "output_tokens": 0,
            "eos_detected": False,
            "status": "SKIPPED_LONG_INPUT",
            "flags": ["LONG_INPUT"]
        }

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    generated = outputs[0][input_tokens:]

    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    eos_ids = model.generation_config.eos_token_id

    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id

    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    eos_detected = any(
        (generated == eos_id).any().item()
        for eos_id in eos_ids
    )

    flags = []

    if not answer:
        flags.append("EMPTY_ANSWER")

    if not eos_detected:
        flags.append("NO_EOS")

    status = (
        "COMPLETED"
        if not flags
        else "NEEDS_REVIEW"
    )

    return {
        "answer": answer,
        "input_tokens": input_tokens,
        "output_tokens": len(generated),
        "eos_detected": eos_detected,
        "status": status,
        "flags": flags
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=18
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA tidak tersedia. "
            "Eksperimen ini dikonfigurasi menggunakan GPU."
        )

    if not 1 <= args.limit <= 1800:
        raise ValueError(
            "--limit harus berada antara 1 dan 1800"
        )

    print("===== EXP-17: RAG GENERATION QWEN =====")

    print("Model:", MODEL_NAME)
    print("GPU:", torch.cuda.get_device_name(0))

    records = prepare_data()

    selected = records[:args.limit]

    saved = load_completed()

    print("\n===== DATA =====")

    print("Total seluruh job:", len(records))
    print("Target run:", len(selected))
    print("Checkpoint tersedia:", len(saved))
    print("Checkpoint:", CHECKPOINT)

    # Jangan memuat model jika semua job terpilih sudah ada.
    pending = [
        row for row in selected
        if row["job_id"] not in saved
    ]

    print("Belum diproses:", len(pending))

    if pending:

        print("\nMemuat Qwen...", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=DTYPE
        ).to(DEVICE).eval()

        for index, row in enumerate(
            pending,
            start=1
        ):

            started = time.time()

            torch.cuda.reset_peak_memory_stats()

            generated = generate_answer(
                tokenizer,
                model,
                row["language"],
                row["question"],
                row["evidence_texts"]
            )

            elapsed = time.time() - started

            result = {
                **row,
                **generated,
                "model": MODEL_NAME,
                "max_new_tokens": MAX_NEW_TOKENS,
                "do_sample": False,
                "generation_seconds": round(
                    elapsed,
                    3
                ),
                "peak_vram_gib": round(
                    torch.cuda.max_memory_allocated()
                    / 1024**3,
                    3
                ),
                "timestamp_utc": datetime.now(
                    timezone.utc
                ).isoformat()
            }

            save_result(result)

            print(
                f"{index}/{len(pending)} "
                f"{row['job_id']} "
                f"{result['status']} "
                f"tokens={result['output_tokens']}",
                flush=True
            )

    # ========================================================
    # RINGKASAN
    # ========================================================

    final_saved = load_completed()

    selected_ids = {
        row["job_id"]
        for row in selected
    }

    selected_results = [
        row
        for job_id, row in final_saved.items()
        if job_id in selected_ids
    ]

    status_counts = Counter(
        row["status"]
        for row in selected_results
    )

    flag_counts = Counter(
        flag
        for row in selected_results
        for flag in row.get("flags", [])
    )

    print("\n===== HASIL GENERASI =====")

    print("Target:", len(selected))
    print("Tersimpan:", len(selected_results))

    print("Status:", dict(status_counts))
    print("Flags:", dict(flag_counts))

    print("Checkpoint:", CHECKPOINT)

    assert len(selected_results) == len(selected)

    print("\nSTATUS KELENGKAPAN: LULUS")
    print(
        "Catatan: status COMPLETED bukan bukti "
        "ketepatan medis jawaban."
    )


if __name__ == "__main__":
    main()