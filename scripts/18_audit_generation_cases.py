import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

GENERATION = (
    ROOT
    / "outputs/generation/exp17_qwen_generation_checkpoint.jsonl"
)

METRICS = (
    ROOT
    / "outputs/evaluation/exp18_generation_metrics_full_1800.csv"
)

OUTPUT = (
    ROOT
    / "outputs/evaluation/exp20e_case_comparison.csv"
)

TARGETS = {
    "QA0224": ["en", "id"],
    "QA0055": ["en", "id"],
    "QA0288": ["id"],
    "QA0061": ["en"],
}

SCENARIOS = [
    "E5",
    "HYBRID_RRF_BGE",
]


def main():

    print("===== EXP-20E: AUDIT KASUS =====")

    with GENERATION.open(encoding="utf-8") as f:

        generation = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    metrics = pd.read_csv(METRICS)

    records = []

    for pair_id, languages in TARGETS.items():

        for language in languages:

            selected = [
                row
                for row in generation
                if row["pair_id"] == pair_id
                and row["language"] == language
                and row["scenario"] in SCENARIOS
            ]

            assert len(selected) == 2

            print("\n" + "=" * 75)
            print("PAIR ID:", pair_id)
            print("BAHASA:", language.upper())

            print("\nPERTANYAAN:")
            print(selected[0]["question"])

            print("\nREFERENSI:")
            print(selected[0]["reference"])

            for row in selected:

                scenario = row["scenario"]

                score = metrics[
                    (metrics["pair_id"] == pair_id)
                    & (metrics["language"] == language)
                    & (metrics["scenario"] == scenario)
                ]

                assert len(score) == 1

                score = score.iloc[0]

                print("\n" + "-" * 75)
                print("METODE:", scenario)

                print("STATUS:", row["status"])

                print(
                    "ROUGE-L:",
                    round(score["rouge_l_f1"], 4),
                )

                print(
                    "BERTScore:",
                    round(score["bertscore_f1"], 4),
                )

                print("\nJAWABAN:")
                print(row["answer"])

                print("\nEVIDENCE:")

                for index, text in enumerate(
                    row["evidence_texts"],
                    1,
                ):

                    print(f"\nEvidence {index}:")
                    print(text)

                records.append({
                    "pair_id": pair_id,
                    "language": language,
                    "scenario": scenario,
                    "question": row["question"],
                    "reference": row["reference"],
                    "answer": row["answer"],
                    "evidence_ids": json.dumps(
                        row["evidence_ids"],
                        ensure_ascii=False,
                    ),
                    "status": row["status"],
                    "rouge_l_f1": score["rouge_l_f1"],
                    "bertscore_f1": score["bertscore_f1"],
                })

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output sudah ada: {OUTPUT}"
        )

    df = pd.DataFrame(records)

    assert len(df) == 12
    assert not df.duplicated(
        ["pair_id", "language", "scenario"]
    ).any()

    df.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n===== HASIL =====")
    print("Total record:", len(df))
    print("Output:", OUTPUT)
    print("STATUS: SELESAI")


if __name__ == "__main__":
    main()