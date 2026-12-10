from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "outputs/retrieval/retrieval_metrics_exp15.csv"
)

OUTPUT = (
    ROOT
    / "outputs/evaluation/exp16_retrieval_statistics.csv"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

METRICS = [
    "recall@1",
    "recall@3",
    "recall@5",
    "precision@3",
    "mrr@50",
]

COMPARISONS = [
    ("BM25", "E5"),
    ("BM25", "HYBRID_RRF_BGE"),
    ("E5", "HYBRID_RRF_BGE"),
]

ALPHA = 0.05


def main():

    print("===== EXP-16: UJI STATISTIK RETRIEVAL =====")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output sudah ada: {OUTPUT}"
        )

    df = pd.read_csv(INPUT)

    assert len(df) == 1800

    results = []

    for language in ["en", "id"]:

        data = df[
            (df["language"] == language)
            & (df["evaluation_status"] == "EVALUATED")
        ]

        for metric in METRICS:

            pivot = data.pivot(
                index="pair_id",
                columns="scenario",
                values=metric
            )

            assert pivot.notna().all().all()

            for model_a, model_b in COMPARISONS:

                first = pivot[model_a].to_numpy()
                second = pivot[model_b].to_numpy()

                differences = second - first

                nonzero = np.count_nonzero(differences)

                if nonzero == 0:
                    p_value = 1.0
                else:
                    p_value = wilcoxon(
                        second,
                        first,
                        zero_method="wilcox",
                        alternative="two-sided"
                    ).pvalue

                results.append({
                    "language": language,
                    "metric": metric,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_pairs": len(pivot),
                    "mean_a": first.mean(),
                    "mean_b": second.mean(),
                    "mean_difference_b_minus_a": (
                        differences.mean()
                    ),
                    "model_b_better": int(
                        (differences > 0).sum()
                    ),
                    "model_a_better": int(
                        (differences < 0).sum()
                    ),
                    "equal": int(
                        (differences == 0).sum()
                    ),
                    "p_value": p_value
                })

    result = pd.DataFrame(results)

    # Holm dalam setiap kombinasi bahasa dan metrik:
    # tiga perbandingan metode.
    result["p_value_holm"] = np.nan
    result["significant"] = False

    for (language, metric), indices in result.groupby(
        ["language", "metric"]
    ).groups.items():

        adjusted = multipletests(
            result.loc[indices, "p_value"],
            alpha=ALPHA,
            method="holm"
        )

        result.loc[indices, "p_value_holm"] = adjusted[1]
        result.loc[indices, "significant"] = adjusted[0]

    result["decision"] = np.where(
        result["significant"],
        "SIGNIFIKAN",
        "TIDAK SIGNIFIKAN"
    )

    result.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    for _, row in result.iterrows():

        print("\n" + "-" * 60)

        print("Bahasa:", row["language"].upper())
        print("Metrik:", row["metric"])

        print(
            "Perbandingan:",
            row["model_a"],
            "vs",
            row["model_b"]
        )

        print("N:", row["n_pairs"])

        print(
            "Selisih rata-rata:",
            round(
                row["mean_difference_b_minus_a"],
                6
            )
        )

        print(
            "p-value:",
            f"{row['p_value']:.8g}"
        )

        print(
            "p-value Holm:",
            f"{row['p_value_holm']:.8g}"
        )

        print("Keputusan:", row["decision"])

    print("\n===== RINGKASAN =====")

    print(
        result[
            [
                "language",
                "metric",
                "model_a",
                "model_b",
                "p_value_holm",
                "decision"
            ]
        ].to_string(index=False)
    )

    print("\nOutput:", OUTPUT)
    print("STATUS: SELESAI")


if __name__ == "__main__":
    main()