
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd


# ============================================================
# KONFIGURASI EXP-22
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

GT_PATH = ROOT / "data/bilingual/ground_truth_final.csv"

RANKING_PATH = (
    ROOT / "outputs/retrieval/retrieval_rankings_exp15.jsonl"
)

OUTPUT = ROOT / "outputs/sensitivity/exp22_recall"

ALL_K = list(range(1, 51))

SELECTED_K = [
    1, 3, 5, 10, 15, 20,
    25, 30, 35, 40, 45, 50
]

BASELINE_K = [1, 3, 5]

LANGUAGES = ["en", "id"]

SCENARIOS = [
    "BM25",
    "E5",
    "HYBRID_RRF_BGE"
]

OUTPUT_FILES = [
    "recall_per_query.csv",
    "recall_summary.csv",
    "recall_summary_en.csv",
    "recall_summary_id.csv",
    "validation_report.txt"
]


# ============================================================
# LOAD GROUND TRUTH
# ============================================================

def load_ground_truth():

    with GT_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1250, (
        f"Jumlah ground truth tidak sesuai: {len(rows)}"
    )

    relevant_lookup = defaultdict(set)
    gt_keys = set()

    for row in rows:

        pair_id = row["pair_id"]
        language = row["language"]
        content_id = row["content_id"]
        label = row["relevant_final"]

        assert language in LANGUAGES
        assert label in ["0", "1"]

        key = (pair_id, language, content_id)

        assert key not in gt_keys, (
            f"Duplikasi ground truth: {key}"
        )

        gt_keys.add(key)

        if label == "1":

            relevant_lookup[
                (pair_id, language)
            ].add(content_id)

    print("Ground truth rows:", len(rows))
    print("Duplicate ground truth: 0")

    return relevant_lookup


# ============================================================
# LOAD RANKING EXP-15
# ============================================================

def load_rankings():

    with RANKING_PATH.open(
        encoding="utf-8"
    ) as f:

        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    assert len(rows) == 1800

    keys = set()

    for row in rows:

        key = (
            row["pair_id"],
            row["language"],
            row["scenario"]
        )

        assert key not in keys
        keys.add(key)

        assert row["language"] in LANGUAGES
        assert row["scenario"] in SCENARIOS

        ranking = row["ranking_ids"]

        assert len(ranking) == 50
        assert len(set(ranking)) == 50

    pair_ids = {row["pair_id"] for row in rows}

    assert len(pair_ids) == 300

    expected_keys = {
        (pair_id, language, scenario)
        for pair_id in pair_ids
        for language in LANGUAGES
        for scenario in SCENARIOS
    }

    assert keys == expected_keys

    print("Ranking records:", len(rows))
    print("Unique pair IDs:", len(pair_ids))
    print("Ranking length: 50")
    print("Duplicate records: 0")

    return rows


# ============================================================
# CALCULATE EXTENDED RECALL
# ============================================================

def calculate_extended_recall(
    ranking,
    relevant_ids
):

    if not relevant_ids:

        return {
            f"recall@{k}": float("nan")
            for k in ALL_K
        }

    result = {}

    hits = 0

    for k, content_id in enumerate(
        ranking,
        start=1
    ):

        if content_id in relevant_ids:
            hits += 1

        result[f"recall@{k}"] = (
            hits / len(relevant_ids)
        )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("EXP-22: EXTENDED RECALL EVALUATION")
    print("=" * 65)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Jangan menimpa hasil eksperimen.
    for filename in OUTPUT_FILES:

        path = OUTPUT / filename

        if path.exists():

            raise FileExistsError(
                f"Output sudah tersedia: {path}"
            )

    print("\n[1] LOAD GROUND TRUTH")

    relevant_lookup = load_ground_truth()

    print("\n[2] LOAD RANKING EXP-15")

    rankings = load_rankings()

    print("\n[3] CALCULATE RECALL@1 UNTIL RECALL@50")

    results = []

    baseline_checks = 0

    evaluated_count = 0

    no_positive_count = 0

    for row in rankings:

        pair_id = row["pair_id"]
        language = row["language"]
        scenario = row["scenario"]

        ranking = row["ranking_ids"]

        relevant_ids = relevant_lookup[
            (pair_id, language)
        ]

        # Validasi jumlah label positif.
        assert len(relevant_ids) == row["positive_count"], (
            f"Positive count berbeda: "
            f"{pair_id}, {language}, {scenario}"
        )

        status = (
            "EVALUATED"
            if relevant_ids
            else "NO_POSITIVE_LABEL"
        )

        assert status == row["evaluation_status"]

        recall_scores = calculate_extended_recall(
            ranking,
            relevant_ids
        )

        # ====================================================
        # VALIDASI BASELINE EXP-15
        # ====================================================

        for k in BASELINE_K:

            metric = f"recall@{k}"

            old_score = row[metric]
            new_score = recall_scores[metric]

            if old_score is None:

                assert math.isnan(new_score)

            else:

                assert math.isclose(
                    old_score,
                    new_score,
                    rel_tol=0,
                    abs_tol=1e-12
                ), (
                    f"Baseline mismatch: "
                    f"{pair_id}, {language}, "
                    f"{scenario}, {metric}"
                )

            baseline_checks += 1

        # ====================================================
        # VALIDASI RENTANG DAN MONOTONICITY
        # ====================================================

        if status == "EVALUATED":

            evaluated_count += 1

            values = [
                recall_scores[f"recall@{k}"]
                for k in ALL_K
            ]

            assert all(
                0 <= value <= 1
                for value in values
            )

            assert all(
                values[i] <= values[i + 1]
                for i in range(len(values) - 1)
            )

        else:

            no_positive_count += 1

            assert all(
                math.isnan(value)
                for value in recall_scores.values()
            )

        results.append({

            "pair_id": pair_id,
            "language": language,
            "scenario": scenario,
            "question": row["question"],
            "positive_count": len(relevant_ids),
            "evaluation_status": status,

            **recall_scores

        })

    # ========================================================
    # DATAFRAME
    # ========================================================

    df = pd.DataFrame(results)

    assert len(df) == 1800

    assert evaluated_count == 1593

    assert no_positive_count == 207

    assert baseline_checks == 5400

    assert not df.duplicated([
        "pair_id",
        "language",
        "scenario"
    ]).any()

    valid = df[
        df["evaluation_status"] == "EVALUATED"
    ].copy()

    recall_columns = [
        f"recall@{k}"
        for k in ALL_K
    ]

    assert valid[recall_columns].notna().all().all()

    counts = valid.groupby(
        ["language", "scenario"]
    ).size()

    for language in LANGUAGES:

        expected_count = (
            266 if language == "en" else 265
        )

        for scenario in SCENARIOS:

            assert counts.loc[
                (language, scenario)
            ] == expected_count

    # ========================================================
    # SUMMARY ALL K
    # ========================================================

    summary = (
        valid.groupby(
            ["language", "scenario"]
        )[recall_columns]
        .agg(["mean", "std", "count"])
    )

    # ========================================================
    # SUMMARY SELECTED K
    # ========================================================

    selected_columns = [
        f"recall@{k}"
        for k in SELECTED_K
    ]

    mean_summary = (
        valid.groupby(
            ["language", "scenario"]
        )[selected_columns]
        .mean()
    )

    summary_en = (
        mean_summary
        .loc["en"]
        .reindex(SCENARIOS)
        .T
    )

    summary_id = (
        mean_summary
        .loc["id"]
        .reindex(SCENARIOS)
        .T
    )

    summary_en.index.name = "metric"
    summary_id.index.name = "metric"

    # ========================================================
    # SAVE OUTPUT
    # ========================================================

    df.to_csv(
        OUTPUT / "recall_per_query.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        OUTPUT / "recall_summary.csv",
        encoding="utf-8-sig"
    )

    summary_en.to_csv(
        OUTPUT / "recall_summary_en.csv",
        encoding="utf-8-sig"
    )

    summary_id.to_csv(
        OUTPUT / "recall_summary_id.csv",
        encoding="utf-8-sig"
    )

    # ========================================================
    # VALIDATION REPORT
    # ========================================================

    report = [
        "EXP-22: EXTENDED RECALL VALIDATION",
        "=" * 65,
        f"Total records: {len(df)}",
        f"Evaluated records: {evaluated_count}",
        f"No positive label: {no_positive_count}",
        f"Baseline checks: {baseline_checks}",
        "Baseline mismatch: 0",
        "Positive count mismatch: 0",
        "Evaluation status mismatch: 0",
        "Recall range violations: 0",
        "Recall monotonicity violations: 0",
        "Duplicate records: 0",
        "",
        "STATUS: PASSED"
    ]

    report_text = "\n".join(report)

    (
        OUTPUT / "validation_report.txt"
    ).write_text(
        report_text + "\n",
        encoding="utf-8"
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n===== RECALL SUMMARY: ENGLISH =====")

    print(
        summary_en.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== RECALL SUMMARY: INDONESIA =====")

    print(
        summary_id.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + report_text)

    print("\n===== OUTPUT FILES =====")

    for filename in OUTPUT_FILES:

        print(OUTPUT / filename)

    print("\nSTATUS: SELESAI")


if __name__ == "__main__":
    main()
