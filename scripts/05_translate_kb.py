import argparse
import csv
import json
import re
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/chunks/chunks_en.csv"
EXCLUSIONS = ROOT / "data/processed/kb_exclusions.csv"

OUTPUT = (
    ROOT / "data/bilingual/kb_translation_checkpoint.jsonl"
)

MODEL_NAME = "facebook/nllb-200-distilled-600M"

MAX_SOURCE_TOKENS = 128
MAX_NEW_TOKENS = 512
NUM_BEAMS = 4

DEVICE = "cuda"


def load_completed():

    completed = {}

    if not OUTPUT.exists():
        return completed

    with OUTPUT.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                completed[row["chunk_id"]] = row

    return completed


def load_exclusions():

    with EXCLUSIONS.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return {
            row["parent_id"]
            for row in csv.DictReader(f)
        }


def count_tokens(tokenizer, text):

    return len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
    )


def split_long_sentence(text, tokenizer):

    words = text.split()
    result = []
    current = []

    for word in words:

        candidate = " ".join(current + [word])

        if count_tokens(tokenizer, candidate) <= MAX_SOURCE_TOKENS:
            current.append(word)
            continue

        if current:
            result.append(" ".join(current))
            current = []

        if count_tokens(tokenizer, word) <= MAX_SOURCE_TOKENS:
            current = [word]
        else:
            raise ValueError(
                f"Token tunggal terlalu panjang: {word[:50]}"
            )

    if current:
        result.append(" ".join(current))

    return result


def segment_text(text, tokenizer):

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip()
    )

    segments = []
    current = ""

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        candidate = (
            f"{current} {sentence}".strip()
            if current else sentence
        )

        if count_tokens(tokenizer, candidate) <= MAX_SOURCE_TOKENS:
            current = candidate
            continue

        if current:
            segments.append(current)
            current = ""

        if count_tokens(tokenizer, sentence) <= MAX_SOURCE_TOKENS:
            current = sentence
        else:
            segments.extend(
                split_long_sentence(sentence, tokenizer)
            )

    if current:
        segments.append(current)

    if not segments:
        raise ValueError("Segmentasi kosong.")

    if any(
        count_tokens(tokenizer, s) > MAX_SOURCE_TOKENS
        for s in segments
    ):
        raise ValueError("Batas token segmentasi terlampaui.")

    return segments


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 berarti seluruh dataset"
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia")

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    excluded = load_exclusions()

    with INPUT.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = [
            row
            for row in csv.DictReader(f)
            if row["parent_id"] not in excluded
        ]

    if len(rows) != 31041:
        raise RuntimeError(
            f"Jumlah KB tidak sesuai: {len(rows)}"
        )

    completed = load_completed()

    print("===== PENERJEMAHAN NLLB =====")
    print("Target KB:", len(rows))
    print("Checkpoint tersedia:", len(completed))
    print("GPU:", torch.cuda.get_device_name(0))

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

    processed_this_run = 0

    for index, row in enumerate(rows, 1):

        chunk_id = row["chunk_id"]

        if chunk_id in completed:
            continue

        if args.limit and processed_this_run >= args.limit:
            break

        source = row["chunk_text"]

        try:

            segments = segment_text(
                source,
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

                translations.append(translated)

                segment_eos.append(
                    bool(
                        (
                            generated == tokenizer.eos_token_id
                        ).any().item()
                    )
                )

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

            segments = []
            final_translation = ""
            segment_eos = []

            flags = [f"ERROR: {type(error).__name__}: {error}"]
            status = "ERROR"

        result = {
            "chunk_id": chunk_id,
            "parent_id": row["parent_id"],
            "content_id": row["content_id"],
            "source": row["source"],
            "focus_area": row["focus_area"],
            "text_en": source,
            "text_id": final_translation,
            "segment_count": len(segments),
            "segment_eos": segment_eos,
            "status": status,
            "flags": flags,
            "model": MODEL_NAME,
            "max_source_tokens": MAX_SOURCE_TOKENS,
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

        processed_this_run += 1

        if (
            processed_this_run <= 10
            or processed_this_run % 100 == 0
        ):
            print(
                f"{processed_this_run} baru | "
                f"{index}/{len(rows)} | "
                f"{chunk_id} | {status}",
                flush=True
            )

    print("\n===== SELESAI =====")
    print("Diproses pada run ini:", processed_this_run)
    print("Checkpoint:", OUTPUT)
    print("Catatan: status bukan bukti akurasi medis.")


if __name__ == "__main__":
    main()