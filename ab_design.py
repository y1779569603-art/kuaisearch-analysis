from __future__ import annotations

import argparse
import math

import duckdb
import numpy as np
import pandas as pd
from scipy import stats


def calc_sample_size_per_arm(
    mean: float,
    std: float,
    rel_mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """按用户级连续/比例指标（人均点击率）计算单组所需用户数。"""
    delta = mean * rel_mde
    if delta <= 0 or std <= 0:
        return 0
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    n = 2 * ((z_alpha + z_beta) ** 2) * (std ** 2) / (delta ** 2)
    return int(math.ceil(n))


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B 实验样本量测算与 A/A 校验")
    parser.add_argument("--db_path", type=str, default="data/kuaisearch.duckdb")
    parser.add_argument("--daily_active_users", type=int, default=50_000, help="假设线上日均搜索活跃用户数（用于换算实验天数）")
    args = parser.parse_args()

    con = duckdb.connect(args.db_path)
    user_stats = con.execute(
        """
        WITH user_ctr AS (
            SELECT
                user_id,
                COUNT(*) AS impr_cnt,
                SUM(is_clicked) AS click_cnt,
                SUM(is_clicked) * 1.0 / COUNT(*) AS user_ctr
            FROM model_eval_results
            WHERE model_ver = 'M0'
            GROUP BY user_id
        )
        SELECT * FROM user_ctr;
        """
    ).fetchdf()
    con.close()

    n_users = len(user_stats)
    mean_ctr = float(user_stats["user_ctr"].mean())
    std_ctr = float(user_stats["user_ctr"].std(ddof=1))
    mean_clicks = float(user_stats["click_cnt"].mean())

    print("=== 1. 离线测试集用户级基线统计（分流粒度: user_id） ===")
    print(f"测试集独立用户数: {n_users:,}")
    print(f"用户级平均搜索 CTR: {mean_ctr:.4%} | 用户级 CTR 标准差: {std_ctr:.4%}")
    print(f"用户级平均点击次数: {mean_clicks:.2f}")

    print("\n=== 2. 线上 A/B 实验 MDE 与样本量测算（alpha=0.05, Power=0.80, 50/50分流） ===")
    rows = []
    for rel_mde in [0.01, 0.02, 0.05, 0.10]:
        n_arm = calc_sample_size_per_arm(mean_ctr, std_ctr, rel_mde)
        total_n = n_arm * 2
        est_days = math.ceil(total_n / max(args.daily_active_users, 1))
        rows.append(
            {
                "相对 MDE": f"+{rel_mde * 100:.0f}%",
                "绝对 CTR 变化": f"+{mean_ctr * rel_mde:.4%}",
                "单组所需用户数": f"{n_arm:,}",
                "双组总用户数": f"{total_n:,}",
                f"预计实验天数(按日活{args.daily_active_users:,})": f"{est_days} 天",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 3. 历史用户 A/A 随机分流校验（验证假阳性与方差稳定性） ===")
    rng = np.random.default_rng(42)
    group = rng.integers(0, 2, size=n_users)
    g0 = user_stats.loc[group == 0, "user_ctr"]
    g1 = user_stats.loc[group == 1, "user_ctr"]
    t_stat, p_val = stats.ttest_ind(g0, g1, equal_var=False)
    print(f"A 组人数: {len(g0):,} (均值={g0.mean():.4%}) | A' 组人数: {len(g1):,} (均值={g1.mean():.4%})")
    print(f"Welch t-test: t={t_stat:.4f}, p={p_val:.4f} -> {'通过（无显著差异）' if p_val >= 0.05 else '异常（需检查分流）'}")


if __name__ == "__main__":
    main()