import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "outputs/evaluation/exp18_generation_metrics_full_1800.csv"
)

OUTPUT_DIR = ROOT / "outputs/evaluation"

METRICS = [
    "rouge_l_f1",
    "bertscore_f1",
]

SCENARIOS = [
    "BM25",
    "E5",
    "HYBRID_RRF_BGE",
]

ALPHA = 0.05


def holm_adjust(p_values):

    p = np.asarray(p_values, dtype=float)

    order = np.argsort(p)

    adjusted = np.empty(len(p), dtype=float)

    running_max = 0.0
    n = len(p)

    for rank, index in enumerate(order):

        value = min(
            (n - rank) * p[index],
            1.0,
        )

        running_max = max(
            running_max,
            value,
        )

        adjusted[index] = running_max

    return adjusted


def analyze(df, analysis_name):

    results = []

    for language in ["en", "id"]:

        subset = df[
            df["language"] == language
        ].copy()

        for metric in METRICS:

            pivot = subset.pivot(
                index="pair_id",
                columns="scenario",
                values=metric,
            )

            comparisons = []
            p_values = []

            for method_a, method_b in itertools.combinations(
                SCENARIOS, 2
            ):

                paired = pivot[
                    [method_a, method_b]
                ].dropna()

                a = paired[method_a].to_numpy()
                b = paired[method_b].to_numpy()

                diff = b - a

                if len(diff) == 0:
                    raise RuntimeError(
                        "Tidak ada pasangan untuk dianalisis"
                    )

                if np.allclose(diff, 0, rtol=0, atol=1e-12):
                    p_value = 1.0
                else:
                    p_value = float(
                        wilcoxon(
                            diff,
                            zero_method="wilcox",
                            alternative="two-sided",
                            method="auto",
                        ).pvalue
                    )

                comparisons.append({
                    "analysis": analysis_name,
                    "language": language,
                    "metric": metric,
                    "method_a": method_a,
                    "method_b": method_b,
                    "n_pairs": len(diff),
                    "mean_a": float(np.mean(a)),
                    "mean_b": float(np.mean(b)),
                    "mean_difference_b_minus_a": float(
                        np.mean(diff)
                    ),
                    "median_difference": float(
                        np.median(diff)
                    ),
                    "b_higher": int((diff > 0).sum()),
                    "a_higher": int((diff < 0).sum()),
                    "equal": int((diff == 0).sum()),
                    "p_value": p_value,
                })

                p_values.append(p_value)

            adjusted = holm_adjust(p_values)

            for row, p_holm in zip(
                comparisons,
                adjusted,
            ):

                row["p_value_holm"] = float(p_holm)

                row["decision"] = (
                    "SIGNIFIKAN"
                    if p_holm < ALPHA
                    else "TIDAK SIGNIFIKAN"
                )

                results.append(row)

    return results


def main():

    print("===== EXP-19: STATISTIK GENERATIF =====")

    df = pd.read_csv(INPUT)

    assert len(df) == 1800
    assert df["job_id"].is_unique

    print("Total jawaban:", len(df))

    # Analisis utama: semua jawaban.
    main_results = analyze(
        df,
        "ALL_OUTPUTS",
    )

    # Analisis sensitivitas:
    # Pertahankan hanya QA-bahasa yang ketiga
    # metodenya berstatus COMPLETED.
    status_pivot = df.pivot(
        index=["pair_id", "language"],
        columns="scenario",
        values="status",
    )

    complete_pairs = status_pivot[
        SCENARIOS
    ].eq("COMPLETED").all(axis=1)

    valid_keys = set(
        complete_pairs[
            complete_pairs
        ].index.tolist()
    )

    df_complete = df[
        [
            (row.pair_id, row.language) in valid_keys
            for row in df.itertuples()
        ]
    ].copy()

    sensitivity_results = analyze(
        df_complete,
        "COMPLETED_ONLY",
    )

    results = pd.DataFrame(
        main_results + sensitivity_results
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        OUTPUT_DIR
        / "exp19_generation_statistics.csv"
    )

    if output.exists():
        raise FileExistsError(
            f"Output sudah tersedia: {output}"
        )

    results.to_csv(
        output,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n===== CAKUPAN =====")

    print("Seluruh jawaban:", len(df))
    print("Jawaban sensitivitas:", len(df_complete))

    print("\n===== HASIL UTAMA =====")

    main_df = results[
        results["analysis"] == "ALL_OUTPUTS"
    ]

    for row in main_df.itertuples():

        print("\n" + "-" * 60)

        print("Bahasa:", row.language.upper())
        print("Metrik:", row.metric)

        print(
            "Perbandingan:",
            row.method_a,
            "vs",
            row.method_b,
        )

        print("Jumlah pasangan:", row.n_pairs)

        print(
            "Selisih rata-rata:",
            round(row.mean_difference_b_minus_a, 6),
        )

        print(
            "p-value:",
            f"{row.p_value:.8g}",
        )

        print(
            "p-value Holm:",
            f"{row.p_value_holm:.8g}",
        )

        print("Keputusan:", row.decision)

    print("\n===== VALIDASI =====")

    print("Total perbandingan:", len(results))
    print("Output:", output)

    assert len(results) == 24
    assert results["p_value_holm"].notna().all()

    print("STATUS: SELESAI")


if __name__ == "__main__":
    main()