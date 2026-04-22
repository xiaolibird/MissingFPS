import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
import scipy.stats as stats


class StatisticalTester:
    """
    General purpose external statistical testing suite for MF experiments.
    Supports local pairwise tests (Wilcoxon), global ranking (Friedman+Nemenyi),
    Critical Difference (CD) diagrams, and Bootstrap Confidence Intervals.
    """

    def __init__(self, df: pd.DataFrame, output_dir: str, methods: list | None = None):
        self.df = df
        self.output_dir = output_dir
        self.methods = methods or list(df["method"].unique())

    def run_all_tests(self):
        print("\n" + "=" * 70)
        print("Running Statistical Tests...")
        print("=" * 70)

        try:
            self.test_local_significance()
        except Exception as e:
            print(f"  ⚠ Local significance test failed: {e}")

        try:
            self.test_global_significance()
        except Exception as e:
            print(f"  ⚠ Global significance test (Friedman+Nemenyi) failed: {e}")

        try:
            self.calculate_bootstrap_ci()
        except Exception as e:
            print(f"  ⚠ Bootstrap CI calculation failed: {e}")

    def test_local_significance(self):
        """Wilcoxon signed-rank test comparing Winner vs Runner-up per condition."""
        results = []
        # Support any grouping conditions, typically missing_rate and label_rate
        group_cols = [
            c
            for c in ["dataset", "missing_rate", "label_rate", "noise_level"]
            if c in self.df.columns
        ]
        if not group_cols:
            return

        for name, subset in self.df.groupby(group_cols):
            mean_aucs = (
                subset.groupby("method")["auroc"].mean().sort_values(ascending=False)
            )
            if len(mean_aucs) < 2:
                continue

            winner = mean_aucs.index[0]
            runner_up = mean_aucs.index[1]

            winner_scores = subset[subset["method"] == winner]["auroc"].values
            runner_up_scores = subset[subset["method"] == runner_up]["auroc"].values

            if len(winner_scores) == len(runner_up_scores) and len(winner_scores) >= 3:
                diff = winner_scores - runner_up_scores
                if np.all(diff == 0):
                    p_val = 1.0
                else:
                    try:
                        stat, p_val = stats.wilcoxon(
                            winner_scores, runner_up_scores, alternative="greater"
                        )
                    except ValueError:
                        p_val = 1.0
            else:
                p_val = 1.0

            res = {
                c: n
                for c, n in zip(
                    group_cols, name if isinstance(name, tuple) else (name,)
                )
            }
            res.update(
                {
                    "winner": winner,
                    "runner_up": runner_up,
                    "winner_auc": mean_aucs.iloc[0],
                    "runner_up_auc": mean_aucs.iloc[1],
                    "p_value": p_val,
                    "significant": p_val < 0.05,
                }
            )
            results.append(res)

        if results:
            res_df = pd.DataFrame(results)
            res_path = os.path.join(self.output_dir, "statistical_local_tests.csv")
            res_df.to_csv(res_path, index=False)
            print(f"  ✓ Local tests saved: {res_path}")

    def test_global_significance(self):
        """Friedman + Nemenyi post-hoc test."""
        group_cols = [
            c
            for c in ["dataset", "missing_rate", "label_rate", "noise_level"]
            if c in self.df.columns
        ]
        if not group_cols:
            return

        matrix_df = self.df.pivot_table(
            values="auroc", index=group_cols, columns="method", aggfunc="mean"
        ).dropna(axis=0, how="any")

        if len(matrix_df) < 3 or matrix_df.shape[1] < 2:
            print("  ⚠ Sample size too small for Friedman test")
            return

        data = matrix_df.values
        stat, p_val = stats.friedmanchisquare(
            *[data[:, i] for i in range(data.shape[1])]
        )

        print(f"  ✓ Global Friedman test: p-value = {p_val:.2e}")

        if p_val < 0.05:
            flat_df = matrix_df.melt(var_name="method", value_name="auroc")
            nemenyi_p = sp.posthoc_nemenyi(flat_df, val_col="auroc", group_col="method")

            p_path = os.path.join(self.output_dir, "statistical_nemenyi_pvalues.csv")
            nemenyi_p.to_csv(p_path)
            self._plot_cd_diagram(matrix_df, nemenyi_p)

    def _plot_cd_diagram(self, matrix_df: pd.DataFrame, p_values: pd.DataFrame):
        """Generates Critical Difference (CD) Diagram."""
        ranks = matrix_df.rank(axis=1, ascending=False).mean().sort_values()
        fig, ax = plt.subplots(figsize=(10, max(4, round(len(ranks) * 0.6))))

        y_pos = np.arange(len(ranks))
        bars = ax.barh(y_pos, ranks.values, align="center", color="skyblue", alpha=0.8)

        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + 0.1,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.2f}",
                ha="left",
                va="center",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(ranks.index)
        ax.invert_yaxis()
        ax.set_xlabel("Average Rank (Lower is better)")
        ax.set_title("Global Method Ranking (Friedman p<0.05)", fontweight="bold")

        methods = ranks.index.tolist()
        for i in range(len(methods)):
            for j in range(i + 1, len(methods)):
                if p_values.loc[methods[i], methods[j]] >= 0.05:
                    ax.plot(
                        [ranks.max() + 0.5, ranks.max() + 0.5],
                        [i, j],
                        color="gray",
                        linewidth=3,
                        alpha=0.5,
                    )

        plt.tight_layout()
        fig_path = os.path.join(self.output_dir, "statistical_cd_ranking.pdf")
        fig.savefig(fig_path, bbox_inches="tight")
        plt.close(fig)

    def calculate_bootstrap_ci(self, n_bootstrap=1000):
        """1000-resample Bootstrap 95% Confidence Intervals."""
        results = []
        group_cols = [
            c
            for c in ["dataset", "missing_rate", "label_rate", "noise_level"]
            if c in self.df.columns
        ]
        if not group_cols:
            return

        for name, subset in self.df.groupby(group_cols + ["method"]):
            scores = subset["auroc"].values
            if len(scores) < 3:
                continue

            means = np.zeros(n_bootstrap)
            for i in range(n_bootstrap):
                sample = np.random.choice(scores, size=len(scores), replace=True)
                means[i] = np.mean(sample)

            res = {
                c: n
                for c, n in zip(
                    group_cols + ["method"],
                    name if isinstance(name, tuple) else (name,),
                )
            }
            res.update(
                {
                    "mean": np.mean(scores),
                    "ci_lower": np.percentile(means, 2.5),
                    "ci_upper": np.percentile(means, 97.5),
                }
            )
            results.append(res)

        if results:
            res_df = pd.DataFrame(results)
            res_path = os.path.join(self.output_dir, "statistical_bootstrap_ci.csv")
            res_df.to_csv(res_path, index=False)
            print(f"  ✓ Bootstrap 95% CIs saved: {res_path}")
