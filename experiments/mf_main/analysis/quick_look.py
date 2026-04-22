#!/usr/bin/env python3
"""
Quick-Look Analysis: 从已有 checkpoint 提取关键数字
=====================================================
不改任何代码，不跑任何模型，纯读数据 + 计算。
输出一份文本报告到 results/analysis/quick_look_report.txt

Usage:
    python experiments/mf_main/analysis/quick_look.py
"""

import json
import logging
import pickle
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

RESULTS_DIR = PROJECT_ROOT / "results"
SWEEP_DIR = RESULTS_DIR / "sweep_results"
FP_DIR = RESULTS_DIR / "fingerprints"
LODO_DIR = RESULTS_DIR / "lodo_cv"
OUTPUT_DIR = RESULTS_DIR / "analysis"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_lines = []

    def out(msg=""):
        log.info(msg)
        report_lines.append(msg)

    out("=" * 70)
    out("QUICK-LOOK ANALYSIS REPORT")
    out("=" * 70)

    # ── 加载所有 sweep checkpoints ─────────────────────────────────────
    sweep_pkls = sorted(SWEEP_DIR.glob("sweep_*.pkl"))
    out(f"\nFound {len(sweep_pkls)} sweep checkpoints")

    sweeps = {}
    for p in sweep_pkls:
        ds_name = p.stem.replace("sweep_", "")
        with open(p, "rb") as f:
            sweeps[ds_name] = pickle.load(f)

    if not sweeps:
        out("ERROR: No sweep results found. Abort.")
        return

    # ── PART 1: Brier 数据可用性检查 ──────────────────────────────────
    out("\n" + "=" * 70)
    out("PART 1: BRIER DATA AVAILABILITY")
    out("=" * 70)

    n_with_brier = 0
    n_without_brier = 0
    for ds_name, sr in sweeps.items():
        has_brier = hasattr(sr, 'brier_mean') and bool(sr.brier_mean)
        if has_brier:
            n_with_brier += 1
        else:
            n_without_brier += 1

    out(f"  Datasets with brier_mean: {n_with_brier}/{len(sweeps)}")
    out(f"  Datasets without: {n_without_brier}/{len(sweeps)}")

    if n_with_brier == 0:
        out("  WARNING: No Brier data available. Clinical metrics spec 不可行。")
    else:
        # 取一个有 brier 的 dataset 做 sample inspection
        sample_ds = next(ds for ds, sr in sweeps.items()
                         if hasattr(sr, 'brier_mean') and sr.brier_mean)
        sample_sr = sweeps[sample_ds]
        sample_keys = list(sample_sr.brier_mean.keys())[:5]
        out(f"\n  Sample dataset: {sample_ds}")
        out(f"  Sample brier_mean keys (first 5): {sample_keys}")
        out(f"  Sample brier_mean values: {[round(sample_sr.brier_mean[k], 4) for k in sample_keys]}")
        out(f"  Total brier_mean entries: {len(sample_sr.brier_mean)}")
        out(f"  Total auc_mean entries: {len(sample_sr.auc_mean)}")
        out(f"  Ratio (should be ~1.0): {len(sample_sr.brier_mean)/max(len(sample_sr.auc_mean),1):.2f}")

    # ── PART 2: AUROC vs Brier Winner 一致性 ─────────────────────────
    out("\n" + "=" * 70)
    out("PART 2: AUROC vs BRIER WINNER CONCORDANCE")
    out("=" * 70)

    if n_with_brier > 0:
        # 在 eval condition (mr≈0.3, lr≈0.2, MCAR) 下比较
        concordance_count = 0
        discordance_count = 0
        discordance_examples = []

        for ds_name, sr in sweeps.items():
            if not (hasattr(sr, 'brier_mean') and sr.brier_mean):
                continue

            methods = sorted(set(k[0] for k in sr.auc_mean))

            # 找 eval condition 下各方法的 AUC 和 Brier
            method_auc = {}
            method_brier = {}
            for m in methods:
                # 取最接近 (0.3, 0.2, MCAR) 的 key
                best_key = None
                best_dist = float("inf")
                for k in sr.auc_mean:
                    if k[0] != m or k[3] != "MCAR":
                        continue
                    d = abs(k[1] - 0.3) + abs(k[2] - 0.2)
                    if d < best_dist:
                        best_dist = d
                        best_key = k
                if best_key:
                    method_auc[m] = sr.auc_mean[best_key]
                    if best_key in sr.brier_mean:
                        method_brier[m] = sr.brier_mean[best_key]

            if not method_auc or not method_brier:
                continue

            auc_winner = max(method_auc, key=method_auc.get)
            brier_winner = min(method_brier, key=method_brier.get)  # Brier: lower is better

            if auc_winner == brier_winner:
                concordance_count += 1
            else:
                discordance_count += 1
                discordance_examples.append({
                    "dataset": ds_name,
                    "auc_winner": auc_winner,
                    "auc_val": round(method_auc[auc_winner], 4),
                    "brier_winner": brier_winner,
                    "brier_val": round(method_brier[brier_winner], 4),
                    "auc_winner_brier": round(method_brier.get(auc_winner, -1), 4),
                    "brier_winner_auc": round(method_auc.get(brier_winner, -1), 4),
                })

        total = concordance_count + discordance_count
        out(f"  Concordant (same winner): {concordance_count}/{total}")
        out(f"  Discordant (different winner): {discordance_count}/{total}")
        if total > 0:
            out(f"  Discordance rate: {discordance_count/total:.1%}")

        out(f"\n  Discordance examples (first 5):")
        for ex in discordance_examples[:5]:
            out(f"    {ex['dataset']}:")
            out(f"      AUC winner: {ex['auc_winner']} (AUC={ex['auc_val']}, Brier={ex['auc_winner_brier']})")
            out(f"      Brier winner: {ex['brier_winner']} (AUC={ex['brier_winner_auc']}, Brier={ex['brier_val']})")

        out(f"\n  INTERPRETATION:")
        if total > 0 and discordance_count / total > 0.3:
            out(f"  Discordance > 30% → Multi-objective selection 有搞头。")
            out(f"  不同 clinical context 下 winner 不同 → SBS-VBS gap 在 multi-objective 下更大。")
        elif total > 0 and discordance_count / total > 0.1:
            out(f"  Discordance 10-30% → 有一定价值但不是 dramatic。")
        else:
            out(f"  Discordance < 10% → AUROC 和 Brier 基本一致，multi-objective 改动收益小。")
    else:
        out("  SKIPPED: No Brier data available.")

    # ── PART 3: SBS-VBS Gap 的真实大小 ───────────────────────────────
    out("\n" + "=" * 70)
    out("PART 3: SBS-VBS GAP ANALYSIS")
    out("=" * 70)

    # 对每个 dataset 在 eval condition 下，收集所有方法的 AUC
    per_ds_aucs = {}
    for ds_name, sr in sweeps.items():
        methods = sorted(set(k[0] for k in sr.auc_mean))
        method_auc = {}
        for m in methods:
            best_key = None
            best_dist = float("inf")
            for k in sr.auc_mean:
                if k[0] != m or k[3] != "MCAR":
                    continue
                d = abs(k[1] - 0.3) + abs(k[2] - 0.2)
                if d < best_dist:
                    best_dist = d
                    best_key = k
            if best_key:
                method_auc[m] = sr.auc_mean[best_key]
        if method_auc:
            per_ds_aucs[ds_name] = method_auc

    if per_ds_aucs:
        # SBS = method with best mean AUC across all datasets
        method_means = defaultdict(list)
        for ds_name, ma in per_ds_aucs.items():
            for m, a in ma.items():
                method_means[m].append(a)

        sbs_method = max(method_means, key=lambda m: np.mean(method_means[m]))
        sbs_auc = np.mean(method_means[sbs_method])

        # VBS = per-dataset oracle
        vbs_aucs = [max(ma.values()) for ma in per_ds_aucs.values()]
        vbs_auc = np.mean(vbs_aucs)

        # SBS performance per dataset
        sbs_aucs = [ma.get(sbs_method, 0.5) for ma in per_ds_aucs.values()]

        gap = vbs_auc - sbs_auc
        regret_per_ds = [v - s for v, s in zip(vbs_aucs, sbs_aucs)]

        out(f"  SBS method: {sbs_method}")
        out(f"  SBS mean AUC: {sbs_auc:.4f}")
        out(f"  VBS mean AUC: {vbs_auc:.4f}")
        out(f"  SBS-VBS gap: {gap:.4f}")
        out(f"  Max per-dataset regret: {max(regret_per_ds):.4f}")
        out(f"  Median per-dataset regret: {np.median(regret_per_ds):.4f}")
        out(f"  Datasets where SBS = VBS: {sum(1 for r in regret_per_ds if r < 0.001)}/{len(regret_per_ds)}")

        out(f"\n  Per-method mean AUC:")
        for m in sorted(method_means, key=lambda m: np.mean(method_means[m]), reverse=True):
            out(f"    {m:25s}: {np.mean(method_means[m]):.4f} (n={len(method_means[m])})")

        out(f"\n  Top 5 datasets with largest regret:")
        ds_names = list(per_ds_aucs.keys())
        sorted_regret = sorted(zip(ds_names, regret_per_ds), key=lambda x: -x[1])
        for ds, reg in sorted_regret[:5]:
            vbs_m = max(per_ds_aucs[ds], key=per_ds_aucs[ds].get)
            out(f"    {ds}: regret={reg:.4f} (SBS={sbs_method}→{per_ds_aucs[ds].get(sbs_method,0):.4f}, VBS={vbs_m}→{per_ds_aucs[ds][vbs_m]:.4f})")

    # ── PART 4: Augmentation Fingerprint 变化预测 ─────────────────────
    out("\n" + "=" * 70)
    out("PART 4: AUGMENTATION FEASIBILITY CHECK")
    out("=" * 70)

    # 加载 static fingerprints
    sfp_path = FP_DIR / "static_fingerprints.npy"
    names_path = FP_DIR / "dataset_names.json"

    if sfp_path.exists() and names_path.exists():
        static_fps = np.load(sfp_path)
        with open(names_path) as f:
            ds_names = json.load(f)

        out(f"  Loaded {len(ds_names)} static fingerprints, shape={static_fps.shape}")

        # 对第一个 dataset 模拟 augmentation:
        # 看 sweep 里不同 condition 的 winner 是否变化
        sample_ds = ds_names[0]
        if sample_ds in sweeps:
            sr = sweeps[sample_ds]
            methods = sorted(set(k[0] for k in sr.auc_mean))

            out(f"\n  Sample augmentation analysis for: {sample_ds}")
            out(f"  Methods: {methods}")

            conditions = [
                (0.0, 1.0, "MCAR", "baseline"),
                (0.1, 0.6, "MCAR", "light_mcar"),
                (0.3, 0.2, "MCAR", "moderate_mcar"),
                (0.5, 0.1, "MCAR", "heavy_mcar"),
                (0.2, 0.4, "MNAR", "moderate_mnar"),
                (0.4, 0.1, "MNAR", "heavy_mnar"),
            ]

            winners_differ = 0
            out(f"\n  {'Condition':<20} {'Winner':<20} {'AUC':>8} {'Brier':>8}")
            out(f"  {'-'*58}")

            baseline_winner = None
            for mr, lr, mech, tag in conditions:
                method_auc = {}
                method_brier = {}
                for m in methods:
                    best_key = None
                    best_dist = float("inf")
                    for k in sr.auc_mean:
                        if k[0] != m:
                            continue
                        if mech != "natural" and k[3] != mech:
                            continue
                        d = abs(k[1] - mr) + abs(k[2] - lr)
                        if d < best_dist:
                            best_dist = d
                            best_key = k
                    if best_key:
                        method_auc[m] = sr.auc_mean[best_key]
                        if hasattr(sr, 'brier_mean') and sr.brier_mean and best_key in sr.brier_mean:
                            method_brier[m] = sr.brier_mean[best_key]

                if method_auc:
                    winner = max(method_auc, key=method_auc.get)
                    auc_val = method_auc[winner]
                    brier_val = method_brier.get(winner, float('nan'))

                    if baseline_winner is None:
                        baseline_winner = winner
                    if winner != baseline_winner:
                        winners_differ += 1

                    out(f"  {tag:<20} {winner:<20} {auc_val:>8.4f} {brier_val:>8.4f}")

            out(f"\n  Winner changes from baseline: {winners_differ}/{len(conditions)-1}")
            if winners_differ >= 2:
                out(f"  → Winner changes across conditions → Augmented instances 确实是不同的 problem instances")
            else:
                out(f"  → Winner stable → Augmentation 对这个 dataset 可能收益有限")

        # Fingerprint 维度的变化范围
        out(f"\n  Static fingerprint dimension statistics:")
        dim_names = ["f1_miss_rate", "f2_label_rate", "f3_miss_var", "f4_max_miss",
                     "f5_miss_corr", "f6_max_corr", "f7_miss_label", "f8_imbalance",
                     "f9_diversity", "f10_dominant"]
        for i, name in enumerate(dim_names[:static_fps.shape[1]]):
            vals = static_fps[:, i]
            out(f"    {name:<15}: min={vals.min():.4f}, max={vals.max():.4f}, "
                f"std={vals.std():.4f}, range={vals.max()-vals.min():.4f}")

        # 估计 augmentation 后 fingerprint 会怎么变
        out(f"\n  PREDICTION: Augmentation 对哪些维度影响最大:")
        out(f"    f1 (miss_rate): 会从 current range 向上扩展到 0.5+")
        out(f"    f2 (label_rate): 会从 current range 向下收缩到 0.05-0.10")
        out(f"    f5 (miss_corr): MNAR 注入会显著提升, MCAR 注入变化小")
        out(f"    f9 (diversity): 缺失率提高会增加 pattern 多样性")
    else:
        out("  Static fingerprints not found. Run experiment 03 first.")

    # ── PART 5: 现有 LODO 结果概览 ───────────────────────────────────
    out("\n" + "=" * 70)
    out("PART 5: EXISTING LODO RESULTS")
    out("=" * 70)

    lodo_json = LODO_DIR / "lodo_summary.json"
    if lodo_json.exists():
        with open(lodo_json) as f:
            lodo = json.load(f)
        out(f"  Eval condition: {lodo.get('eval_condition', 'unknown')}")
        out(f"  N datasets: {lodo.get('n_datasets', 'unknown')}")
        out(f"\n  {'Strategy':<25} {'AUC':>10} {'Regret':>10}")
        out(f"  {'-'*47}")
        for s, r in sorted(lodo.get("strategy_results", {}).items(),
                           key=lambda x: -x[1].get("mean_auc", 0)):
            auc = r.get("mean_auc", 0)
            reg = r.get("regret", 0)
            out(f"  {s:<25} {auc:>10.4f} {reg:>10.4f}")
    else:
        out("  LODO summary not found. Run experiment 06 first.")

    # ── PART 6: 汇总建议 ────────────────────────────────────────────
    out("\n" + "=" * 70)
    out("PART 6: RECOMMENDATIONS")
    out("=" * 70)
    out("""
  根据以上数据，以下决策树帮助确定哪些 spec 值得执行:

  Q1: Brier data available? (看 PART 1)
      YES → CLINICAL_METRICS_SPEC 优先级 1 和 2 可以做
      NO  → 跳过 clinical metrics，focus on augmentation

  Q2: AUROC-Brier discordance > 20%? (看 PART 2)
      YES → Multi-objective (优先级 3) 有搞头，可能产生 positive result
      NO  → Multi-objective 收益小，不值得在 deadline 前做

  Q3: SBS-VBS gap > 0.02? (看 PART 3)
      YES → Meta-learning 有理论空间，augmentation 值得做
      NO  → Gap 太窄，即使 augmentation 也不太可能 beat SBS

  Q4: Winner changes across conditions >= 2? (看 PART 4)
      YES → Augmented instances 确实是不同的 problem instances
      NO  → Winner 太稳定，augmentation 只是增加了 similar instances

  最终执行建议:
  - Q1=YES & Q3=YES → 做 augmentation + clinical metrics
  - Q1=YES & Q2=YES → 重点做 multi-objective
  - Q3=NO → 仍然做 augmentation (for the paper's narrative) 但管理预期
  - Q4=NO on most datasets → 重新考虑 augmentation grid 的 condition 选择
    """)

    # ── 保存报告 ─────────────────────────────────────────────────────
    report_path = OUTPUT_DIR / "quick_look_report.txt"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    out(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
