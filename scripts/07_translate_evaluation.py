import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/evaluation/qa_sample_en.csv"

OUTPUT = (
    ROOT / "data/bilingual/evaluation_translation_checkpoint.jsonl"
)

MODEL_NAME = "facebook/nllb-200-distilled-600M"

DEVICE = "cuda"

MAX_NEW_TOKENS = 512
NUM_BEAMS = 4


# =====================================================
# GUNAKAN SEGMENTASI DARI SCRIPT KB
# =====================================================

module_path = ROOT / "scripts/05_translate_kb.py"

spec = importlib.util.spec_from_file_location(
    "translate_kb",
    module_path
)

translate_kb = importlib.util.module_from_spec(spec)

spec.loader.exec_module(translate_kb)

segment_text = translate_kb.segment_text


# =====================================================
# MEMBACA CHECKPOINT
# =====================================================

def load_checkpoint():

    completed = {}

    if not OUTPUT.exists():
        return completed

    with OUTPUT.open(encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            row = json.loads(line)

            completed[row["job_id"]] = row

    return completed


# =====================================================
# MENYIAPKAN JOB
# =====================================================

def prepare_jobs():

    with INPUT.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    if len(rows) != 300:
        raise RuntimeError(
            f"Jumlah QA tidak sesuai: {len(rows)}"
        )

    jobs = []

    for row in rows:

        pair_id = row["pair_id"]

        jobs.append({
            "job_id": f"Q:{pair_id}",
            "kind": "Q",
            "pair_id": pair_id,
            "parent_id": row["parent_id"],
            "text_en": row["question_en"],
        })

        jobs.append({
            "job_id": f"REF:{pair_id}",
            "kind": "REF",
            "pair_id": pair_id,
            "parent_id": row["parent_id"],
            "text_en": row["answer_en"],
        })

    if len(jobs) != 600:
        raise RuntimeError(
            "Jumlah job harus 600."
        )

    ids = [job["job_id"] for job in jobs]

    if len(set(ids)) != 600:
        raise RuntimeError(
            "Terdapat job ID duplikat."
        )

    return jobs


# =====================================================
# MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 untuk seluruh job"
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU CUDA tidak tersedia."
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    jobs = prepare_jobs()

    completed = load_checkpoint()

    print("===== PENERJEMAHAN EVALUASI =====")
    print("Total job:", len(jobs))
    print("Checkpoint tersedia:", len(completed))
    print("GPU:", torch.cuda.get_device_name(0))

    print("\nMemuat NLLB...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        src_lang="eng_Latn",
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
    ).to(DEVICE).eval()

    target_lang_id = tokenizer.convert_tokens_to_ids(
        "ind_Latn"
    )

    processed = 0

    for index, job in enumerate(jobs, 1):

        job_id = job["job_id"]

        if job_id in completed:
            continue

        if args.limit and processed >= args.limit:
            break

        try:

            segments = segment_text(
                job["text_en"],
                tokenizer
            )

            translations = []
            segment_eos = []

            for segment in segments:

                inputs = tokenizer(
                    segment,
                    return_tensors="pt",
                    truncation=False,
                ).to(DEVICE)

                with torch.inference_mode():

                    output = model.generate(
                        **inputs,
                        forced_bos_token_id=target_lang_id,
                        max_new_tokens=MAX_NEW_TOKENS,
                        num_beams=NUM_BEAMS,
                        do_sample=False,
                    )

                generated = output[0]

                translated = tokenizer.decode(
                    generated,
                    skip_special_tokens=True,
                ).strip()

                eos = bool(
                    (
                        generated == tokenizer.eos_token_id
                    ).any().item()
                )

                translations.append(translated)
                segment_eos.append(eos)

            final_translation = " ".join(
                translations
            ).strip()

            flags = []

            if not final_translation:
                flags.append("EMPTY_TRANSLATION")

            if not all(segment_eos):
                flags.append("NO_EOS")

            status = (
                "NEEDS_REVIEW"
                if flags
                else "COMPLETED"
            )

        except Exception as error:

            final_translation = ""
            segment_eos = []
            segments = []

            flags = [
                f"ERROR: {type(error).__name__}: {error}"
            ]

            status = "ERROR"

        result = {
            "job_id": job_id,
            "kind": job["kind"],
            "pair_id": job["pair_id"],
            "parent_id": job["parent_id"],
            "text_en": job["text_en"],
            "text_id": final_translation,
            "segment_count": len(segments),
            "segment_eos": segment_eos,
            "status": status,
            "flags": flags,
            "model": MODEL_NAME,
            "max_source_tokens": 128,
            "max_new_tokens": MAX_NEW_TOKENS,
            "num_beams": NUM_BEAMS,
            "do_sample": False,
        }

        with OUTPUT.open(
            "a",
            encoding="utf-8"
        ) as f:

            f.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

        processed += 1

        if processed <= 10 or processed % 50 == 0:

            print(
                f"{processed} baru | "
                f"{index}/{len(jobs)} | "
                f"{job_id} | "
                f"{status}",
                flush=True
            )

    print("\n===== SELESAI =====")
    print("Diproses pada run ini:", processed)
    print("Checkpoint:", OUTPUT)
    print(
        "Catatan: COMPLETED bukan bukti "
        "akurasi medis."
    )


if __name__ == "__main__":
    main()