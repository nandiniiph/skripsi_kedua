import csv
import json
import random
import hashlib

from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/qa_pairs_en.csv"

OUTPUT = ROOT / "data/evaluation/qa_sample_en.csv"

RESERVE = ROOT / "data/evaluation/qa_reserve_order.csv"

REPORT = ROOT / "outputs/evaluation/sampling_report.json"

SAMPLE_SIZE = 300
SEED = 42

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)


def save_csv(path, rows, fieldnames):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    with INPUT.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        population = list(csv.DictReader(f))

    total = len(population)

    if total < SAMPLE_SIZE:
        raise ValueError(
            "Populasi lebih kecil dari sampel."
        )

    # =====================================
    # RANDOM SAMPLING
    # =====================================

    rng = random.Random(SEED)

    randomized_indices = list(range(total))

    rng.shuffle(randomized_indices)

    selected_indices = randomized_indices[:SAMPLE_SIZE]

    reserve_indices = randomized_indices[SAMPLE_SIZE:]

    # =====================================
    # SAMPEL UTAMA
    # =====================================

    samples = []

    for index, population_index in enumerate(
        selected_indices,
        start=1
    ):

        row = population[population_index]

        samples.append({
            "pair_id": f"QA{index:04d}",
            "parent_id": row["parent_id"],
            "question_en": row["question_en"],
            "answer_en": row["answer_en"],
            "source": row["source"],
            "focus_area": row["focus_area"],
            "original_csv_line": row["original_csv_line"],
            "sample_order": index,
            "population_index": population_index,
        })

    # =====================================
    # SAMPEL CADANGAN
    # =====================================

    reserve = []

    for rank, population_index in enumerate(
        reserve_indices,
        start=1
    ):

        row = population[population_index]

        reserve.append({
            "reserve_rank": rank,
            "parent_id": row["parent_id"],
            "population_index": population_index,
            "source": row["source"],
            "focus_area": row["focus_area"],
        })

    # =====================================
    # SIMPAN
    # =====================================

    sample_fields = [
        "pair_id",
        "parent_id",
        "question_en",
        "answer_en",
        "source",
        "focus_area",
        "original_csv_line",
        "sample_order",
        "population_index",
    ]

    reserve_fields = [
        "reserve_rank",
        "parent_id",
        "population_index",
        "source",
        "focus_area",
    ]

    save_csv(
        OUTPUT,
        samples,
        sample_fields
    )

    save_csv(
        RESERVE,
        reserve,
        reserve_fields
    )

    # =====================================
    # VALIDASI
    # =====================================

    sample_ids = {
        r["parent_id"]
        for r in samples
    }

    reserve_ids = {
        r["parent_id"]
        for r in reserve
    }

    assert len(samples) == SAMPLE_SIZE
    assert len(sample_ids) == SAMPLE_SIZE

    assert not sample_ids.intersection(
        reserve_ids
    )

    assert len(sample_ids | reserve_ids) == total

    # =====================================
    # LAPORAN
    # =====================================

    distribution = Counter(
        row["source"]
        for row in samples
    )

    report = {
        "population": total,
        "sample_size": SAMPLE_SIZE,
        "reserve_size": len(reserve),
        "seed": SEED,
        "sampling_method": "simple_random_sampling",
        "source_distribution": dict(distribution),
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

    print("===== HASIL SAMPLING =====")

    print("Populasi:", total)
    print("Jumlah sampel:", len(samples))
    print("Seed:", SEED)

    print(
        "Parent ID unik:",
        len(sample_ids)
    )

    print("Pair ID pertama:", samples[0]["pair_id"])
    print("Pair ID terakhir:", samples[-1]["pair_id"])

    print("\n===== DISTRIBUSI SOURCE =====")

    for source, count in distribution.most_common():
        print(source, ":", count)

    print("\n===== SAMPEL CADANGAN =====")

    print("Jumlah cadangan:", len(reserve))
    print("Total cakupan:", len(sample_ids | reserve_ids))

    print("\nOutput:", OUTPUT)
    print("Cadangan:", RESERVE)
    print("Laporan:", REPORT)

    print("\nSTATUS: LULUS")


if __name__ == "__main__":
    main()