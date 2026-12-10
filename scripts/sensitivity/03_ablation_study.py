
import csv
import json
import math

from collections import defaultdict
from pathlib import Path

import pandas as pd


# ============================================================
# KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

GT_PATH = ROOT / "data/bilingual/ground_truth_final.csv"

RANKING_PATH = (
    ROOT / "outputs/retrieval/retrieval_rankings_exp15.jsonl"
)

OUTPUT = ROOT / "outputs/sensitivity/exp23_ablation"

RRF_K = 60
TOP_K = 50
RERANK_K = 10

ALL_K = list(range(1, 51))

SELECTED_K = [
    1, 3, 5, 10, 15, 20,
    25, 30, 35, 40, 45, 50
]

SCENARIOS = [
    "BM25",
    "E5",
    "HYBRID_RRF",
    "HYBRID_RRF_BGE"
]

OUTPUT_FILES = [
    "ablation_rankings.jsonl",
    "ablation_per_query.csv",
    "ablation_summary.csv",
    "ablation_summary_en.csv",
    "ablation_summary_id.csv",
    "relevant_document_analysis.csv",
    "relevant_document_summary.csv",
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

    assert len(rows) == 1250

    relevant_lookup = defaultdict(set)

    seen = set()

    for row in rows:

        key = (
            row["pair_id"],
            row["language"],
            row["content_id"]
        )

        assert key not in seen
        seen.add(key)

        assert row["relevant_final"] in ["0", "1"]

        if row["relevant_final"] == "1":

            relevant_lookup[
                (
                    row["pair_id"],
                    row["language"]
                )
            ].add(row["content_id"])

    return relevant_lookup


# ============================================================
# LOAD RANKING EXP-15
# ============================================================

def load_rankings():

    groups = defaultdict(dict)

    with RANKING_PATH.open(
        encoding="utf-8"
    ) as f:

        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    assert len(rows) == 1800

    for row in rows:

        key = (
            row["pair_id"],
            row["language"]
        )

        scenario = row["scenario"]

        assert scenario not in groups[key]

        ranking = row["ranking_ids"]

        assert len(ranking) == TOP_K
        assert len(set(ranking)) == TOP_K

        groups[key][scenario] = row

    assert len(groups) == 600

    for key, scenarios in groups.items():

        assert set(scenarios) == {
            "BM25",
            "E5",
            "HYBRID_RRF_BGE"
        }

    return groups


# ============================================================
# RRF RECONSTRUCTION
# Identik dengan fungsi RRF pada EXP-15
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

    ranking = sorted(
        scores,
        key=lambda cid: (-scores[cid], cid)
    )[:TOP_K]

    return ranking


# ============================================================
# METRIK RETRIEVAL
# ============================================================

def calculate_metrics(ranking, relevant_ids):

    if not relevant_ids:

        result = {
            f"recall@{k}": None
            for k in ALL_K
        }

        result["precision@3"] = None
        result["mrr@50"] = None

        return result

    result = {}

    hits = 0
    reciprocal_rank = 0.0

    for rank, cid in enumerate(
        ranking,
        start=1
    ):

        if cid in relevant_ids:

            hits += 1

            if reciprocal_rank == 0:

                reciprocal_rank = 1 / rank

        result[f"recall@{rank}"] = (
            hits / len(relevant_ids)
        )

    result["precision@3"] = (
        len(set(ranking[:3]) & relevant_ids)
        / 3
    )

    result["mrr@50"] = reciprocal_rank

    return result


# ============================================================
# ANALISIS DOKUMEN RELEVAN
# ============================================================

def analyze_relevant_documents(
    pair_id,
    language,
    relevant_ids,
    rankings
):

    rank_maps = {

        scenario: {
            cid: rank
            for rank, cid in enumerate(
                ranking,
                start=1
            )
        }

        for scenario, ranking in rankings.items()
    }

    results = []

    for cid in sorted(relevant_ids):

        bm25_rank = rank_maps["BM25"].get(cid)

        e5_rank = rank_maps["E5"].get(cid)

        rrf_rank = rank_maps["HYBRID_RRF"].get(cid)

        bge_rank = rank_maps[
            "HYBRID_RRF_BGE"
        ].get(cid)

        # Pengaruh RRF terhadap dokumen E5.

        if e5_rank is not None:

            if rrf_rank is None:

                fusion_status = "REMOVED"

            elif rrf_rank < e5_rank:

                fusion_status = "PROMOTED"

            elif rrf_rank > e5_rank:

                fusion_status = "DEMOTED"

            else:

                fusion_status = "UNCHANGED"

        elif rrf_rank is not None:

            fusion_status = "ADDED_BY_FUSION"

        else:

            fusion_status = "NOT_RETRIEVED"

        # Pengaruh BGE terhadap ranking RRF.

        if rrf_rank is None:

            rerank_status = "NOT_RETRIEVED"

        elif bge_rank < rrf_rank:

            rerank_status = "PROMOTED"

        elif bge_rank > rrf_rank:

            rerank_status = "DEMOTED"

        else:

            rerank_status = "UNCHANGED"

        results.append({

            "pair_id": pair_id,
            "language": language,
            "content_id": cid,

            "bm25_rank": bm25_rank,
            "e5_rank": e5_rank,
            "rrf_rank": rrf_rank,
            "bge_rank": bge_rank,

            "fusion_status": fusion_status,
            "rerank_status": rerank_status,

            "e5_only_candidate": (
                e5_rank is not None
                and bm25_rank is None
            ),

            "found_by_both": (
                e5_rank is not None
                and bm25_rank is not None
            ),

            "e5_top10_lost_after_rrf": (
                e5_rank is not None
                and e5_rank <= 10
                and (
                    rrf_rank is None
                    or rrf_rank > 10
                )
            ),

            "rrf_top10_gain_over_e5": (
                rrf_rank is not None
                and rrf_rank <= 10
                and (
                    e5_rank is None
                    or e5_rank > 10
                )
            )

        })

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("EXP-23: ABLATION STUDY")
    print("=" * 65)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    for filename in OUTPUT_FILES:

        path = OUTPUT / filename

        if path.exists():

            raise FileExistsError(
                f"Output sudah tersedia: {path}"
            )

    relevant_lookup = load_ground_truth()

    groups = load_rankings()

    print("Total query-language:", len(groups))

    results = []

    document_results = []

    reconstruction_checks = 0
    baseline_checks = 0
    recall_invariance_checks = 0

    # ========================================================
    # EVALUASI EMPAT SKENARIO
    # ========================================================

    for key, original in sorted(groups.items()):

        pair_id, language = key

        relevant_ids = relevant_lookup[key]

        bm25 = original["BM25"]["ranking_ids"]

        e5 = original["E5"]["ranking_ids"]

        hybrid = original[
            "HYBRID_RRF_BGE"
        ]["ranking_ids"]

        rrf = rrf_fusion(bm25, e5)

        assert len(rrf) == TOP_K
        assert len(set(rrf)) == TOP_K

        # ====================================================
        # VALIDASI REKONSTRUKSI RRF
        # ====================================================

        assert set(rrf[:RERANK_K]) == set(
            hybrid[:RERANK_K]
        ), f"Top-10 mismatch: {key}"

        assert rrf[RERANK_K:] == hybrid[
            RERANK_K:
        ], f"Ranking tail mismatch: {key}"

        reconstruction_checks += 1

        rankings = {

            "BM25": bm25,
            "E5": e5,
            "HYBRID_RRF": rrf,
            "HYBRID_RRF_BGE": hybrid
        }

        metrics_lookup = {}

        for scenario, ranking in rankings.items():

            metrics = calculate_metrics(
                ranking,
                relevant_ids
            )

            metrics_lookup[scenario] = metrics

            # Validasi terhadap hasil EXP-15.

            if scenario in original:

                old = original[scenario]

                assert old["positive_count"] == len(
                    relevant_ids
                )

                for metric in [
                    "recall@1",
                    "recall@3",
                    "recall@5",
                    "precision@3",
                    "mrr@50"
                ]:

                    old_value = old[metric]
                    new_value = metrics[metric]

                    if old_value is None:

                        assert new_value is None

                    else:

                        assert math.isclose(
                            old_value,
                            new_value,
                            rel_tol=0,
                            abs_tol=1e-12
                        ), (
                            f"Baseline mismatch: "
                            f"{key}, {scenario}, "
                            f"{metric}"
                        )

                    baseline_checks += 1

            results.append({

                "pair_id": pair_id,
                "language": language,
                "scenario": scenario,

                "question": original["BM25"][
                    "question"
                ],

                "ranking_ids": ranking,

                "positive_count": len(relevant_ids),

                "evaluation_status": (
                    "EVALUATED"
                    if relevant_ids
                    else "NO_POSITIVE_LABEL"
                ),

                **metrics

            })

        # ====================================================
        # VALIDASI RECALL@10–50
        # Reranking Top-10 tidak mengubah anggota Top-10.
        # ====================================================

        for k in range(10, 51):

            metric = f"recall@{k}"

            assert (
                metrics_lookup["HYBRID_RRF"][metric]
                ==
                metrics_lookup["HYBRID_RRF_BGE"][metric]
            ), f"Recall invariance mismatch: {key}, {k}"

            recall_invariance_checks += 1

        document_results.extend(

            analyze_relevant_documents(
                pair_id,
                language,
                relevant_ids,
                rankings
            )
        )

    # ========================================================
    # VALIDASI DATA
    # ========================================================

    assert len(results) == 2400

    assert reconstruction_checks == 600

    assert baseline_checks == 9000

    assert recall_invariance_checks == 24600

    df = pd.DataFrame([

        {
            key: value
            for key, value in row.items()
            if key != "ranking_ids"
        }

        for row in results
    ])

    assert not df.duplicated([
        "pair_id",
        "language",
        "scenario"
    ]).any()

    valid = df[
        df["evaluation_status"] == "EVALUATED"
    ].copy()

    assert len(valid) == 2124

    assert len(df) - len(valid) == 276

    metric_columns = [

        f"recall@{k}"
        for k in ALL_K

    ] + [
        "precision@3",
        "mrr@50"
    ]

    assert valid[
        metric_columns
    ].notna().all().all()

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = (

        valid.groupby(
            ["language", "scenario"]
        )[metric_columns]

        .agg(["mean", "std", "count"])
    )

    selected_metrics = [

        f"recall@{k}"
        for k in SELECTED_K

    ] + [
        "precision@3",
        "mrr@50"
    ]

    means = (

        valid.groupby(
            ["language", "scenario"]
        )[selected_metrics]

        .mean()
    )

    summary_en = (
        means.loc["en"]
        .reindex(SCENARIOS)
        .T
    )

    summary_id = (
        means.loc["id"]
        .reindex(SCENARIOS)
        .T
    )

    summary_en.index.name = "metric"
    summary_id.index.name = "metric"

    # ========================================================
    # DOCUMENT ANALYSIS
    # ========================================================

    documents = pd.DataFrame(document_results)

    document_summary = (

        documents.groupby([
            "language",
            "fusion_status"
        ])

        .size()

        .unstack(fill_value=0)
    )

    # ========================================================
    # SAVE FILES
    # ========================================================

    with (
        OUTPUT / "ablation_rankings.jsonl"
    ).open("w", encoding="utf-8") as f:

        for row in results:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )

    df.to_csv(
        OUTPUT / "ablation_per_query.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        OUTPUT / "ablation_summary.csv",
        encoding="utf-8-sig"
    )

    summary_en.to_csv(
        OUTPUT / "ablation_summary_en.csv",
        encoding="utf-8-sig"
    )

    summary_id.to_csv(
        OUTPUT / "ablation_summary_id.csv",
        encoding="utf-8-sig"
    )

    documents.to_csv(
        OUTPUT / "relevant_document_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    document_summary.to_csv(
        OUTPUT / "relevant_document_summary.csv",
        encoding="utf-8-sig"
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n===== ABLATION: ENGLISH =====")

    print(
        summary_en.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== ABLATION: INDONESIA =====")

    print(
        summary_id.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== RELEVANT DOCUMENT ANALYSIS =====")

    print(document_summary.to_string())

    for language in ["en", "id"]:

        subset = documents[
            documents["language"] == language
        ]

        print(f"\n===== {language.upper()} =====")

        print(
            "Total relevant document instances:",
            len(subset)
        )

        print(
            "Relevant documents found by E5:",
            subset["e5_rank"].notna().sum()
        )

        print(
            "Relevant documents found by RRF:",
            subset["rrf_rank"].notna().sum()
        )

        print(
            "E5-only relevant candidates:",
            subset["e5_only_candidate"].sum()
        )

        print(
            "Relevant documents found by both:",
            subset["found_by_both"].sum()
        )

        print(
            "E5 top-10 lost after RRF:",
            subset["e5_top10_lost_after_rrf"].sum()
        )

        print(
            "RRF top-10 gain over E5:",
            subset["rrf_top10_gain_over_e5"].sum()
        )

        print("\nBGE reranking status:")

        print(
            subset["rerank_status"]
            .value_counts()
            .to_string()
        )

    # ========================================================
    # VALIDATION REPORT
    # ========================================================

    report = "\n".join([

        "EXP-23: ABLATION VALIDATION",
        "=" * 65,

        f"Total records: {len(df)}",

        f"Evaluated records: {len(valid)}",

        f"No positive label: {len(df) - len(valid)}",

        f"RRF reconstruction checks: "
        f"{reconstruction_checks}",

        "RRF reconstruction mismatch: 0",

        f"Baseline checks: {baseline_checks}",

        "Baseline mismatch: 0",

        f"Recall invariance checks: "
        f"{recall_invariance_checks}",

        "Recall invariance mismatch: 0",

        "Duplicate records: 0",

        "",

        "STATUS: PASSED"
    ])

    (
        OUTPUT / "validation_report.txt"
    ).write_text(
        report + "\n",
        encoding="utf-8"
    )

    print("\n" + report)

    print("\n===== OUTPUT FILES =====")

    for filename in OUTPUT_FILES:

        print(OUTPUT / filename)

    print("\nSTATUS: SELESAI")


if __name__ == "__main__":
    main()
