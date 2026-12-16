from __future__ import annotations

import argparse
import math
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


def load_and_build_features(db_path: str) -> pd.DataFrame:
    """在 DuckDB 中完成防穿越关联与基础特征提取，返回完整事件级 DataFrame。"""
    print("1/5 正在从 DuckDB 构建防穿越特征宽表...")
    con = duckdb.connect(db_path)

    # 先按 session 级别计算全局时间切分点 (70% / 85%)
    cutoffs = con.execute(
        """
        WITH sess AS (
            SELECT DISTINCT session_id, time_index
            FROM search_events
        )
        SELECT
            QUANTILE_CONT(time_index, 0.70) AS t_train_end,
            QUANTILE_CONT(time_index, 0.85) AS t_val_end
        FROM sess;
        """
    ).fetchone()
    t_train_end, t_val_end = float(cutoffs[0]), float(cutoffs[1])
    print(f"    全局时间切分点: train <= {t_train_end:.0f} < val <= {t_val_end:.0f} < test")

    # 仅用训练集计算商品历史热度（带平滑），防止验证/测试集泄露
    df = con.execute(
        f"""
        WITH item_train_stats AS (
            SELECT
                item_id,
                COUNT(*) AS item_train_impr,
                SUM(is_clicked) AS item_train_clicks,
                (SUM(is_clicked) + 1.0) / (COUNT(*) + 20.0) AS item_train_ctr
            FROM search_events
            WHERE time_index <= {t_train_end}
            GROUP BY item_id
        ),
        -- 严格早于当前会话的（用户, 类目）与（用户, 品牌）历史点击统计
        session_seq AS (
            SELECT DISTINCT
                user_id,
                session_id,
                time_index,
                ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY time_index, session_id) AS sess_seq
            FROM search_events
        ),
        user_cat_hist AS (
            SELECT
                curr.user_id,
                curr.session_id AS cutoff_sid,
                m.cat1_id,
                SUM(e.is_clicked) AS cat_clicks,
                SUM(CASE WHEN prev_s.sess_seq >= curr.sess_seq - 3 THEN e.is_clicked ELSE 0 END) AS recent3_cat_clicks
            FROM session_seq curr
            JOIN search_events e
                ON curr.user_id = e.user_id AND e.time_index < curr.time_index AND e.is_clicked = 1
            JOIN session_seq prev_s
                ON e.user_id = prev_s.user_id AND e.session_id = prev_s.session_id
            JOIN item_metadata m
                ON e.item_id = m.item_id
            GROUP BY 1, 2, 3
        ),
        user_brand_hist AS (
            SELECT
                curr.user_id,
                curr.session_id AS cutoff_sid,
                m.brand_id,
                SUM(e.is_clicked) AS brand_clicks
            FROM session_seq curr
            JOIN search_events e
                ON curr.user_id = e.user_id AND e.time_index < curr.time_index AND e.is_clicked = 1
            JOIN item_metadata m
                ON e.item_id = m.item_id
            GROUP BY 1, 2, 3
        )
        SELECT
            e.user_id,
            e.session_id,
            e.time_index,
            CASE
                WHEN e.time_index <= {t_train_end} THEN 'train'
                WHEN e.time_index <= {t_val_end} THEN 'val'
                ELSE 'test'
            END AS time_split,
            e.query,
            e.item_id,
            e.is_clicked,
            COALESCE(m.item_title, '') AS item_title,
            COALESCE(m.cat1_id, -1) AS cat1_id,
            COALESCE(m.cat2_id, -1) AS cat2_id,
            COALESCE(m.brand_id, -1) AS brand_id,
            COALESCE(its.item_train_impr, 0) AS item_train_impr,
            COALESCE(its.item_train_ctr, 0.05) AS item_train_ctr,
            s.hist_session_cnt,
            s.hist_impressed_cnt,
            s.hist_click_cnt,
            s.recent3_click_cnt,
            s.is_missing_history,
            s.top_cat1_id,
            s.top_cat1_share,
            s.recent3_top_cat1_id,
            s.hist_cat1_entropy,
            s.hist_cat1_nunique,
            CASE WHEN m.cat1_id = s.top_cat1_id AND s.top_cat1_id != -1 THEN 1 ELSE 0 END AS match_top_cat1,
            CASE WHEN m.cat1_id = s.recent3_top_cat1_id AND s.recent3_top_cat1_id != -1 THEN 1 ELSE 0 END AS match_recent3_top_cat1,
            CASE WHEN s.top_cat1_id != -1 AND s.recent3_top_cat1_id != -1 AND s.top_cat1_id != s.recent3_top_cat1_id THEN 1 ELSE 0 END AS is_recent_shift,
            CASE WHEN s.hist_click_cnt > 0 THEN COALESCE(uch.cat_clicks, 0) * 1.0 / s.hist_click_cnt ELSE 0.0 END AS user_item_cat1_share,
            CASE WHEN s.recent3_click_cnt > 0 THEN COALESCE(uch.recent3_cat_clicks, 0) * 1.0 / s.recent3_click_cnt ELSE 0.0 END AS user_recent3_cat1_share,
            CASE WHEN s.hist_click_cnt > 0 THEN COALESCE(ubh.brand_clicks, 0) * 1.0 / s.hist_click_cnt ELSE 0.0 END AS user_item_brand_share
        FROM search_events e
        JOIN user_profile_snapshots s
            ON e.user_id = s.user_id AND e.session_id = s.profile_cutoff_session_id
        LEFT JOIN item_metadata m
            ON e.item_id = m.item_id
        LEFT JOIN item_train_stats its
            ON e.item_id = its.item_id
        LEFT JOIN user_cat_hist uch
            ON e.user_id = uch.user_id AND e.session_id = uch.cutoff_sid AND m.cat1_id = uch.cat1_id
        LEFT JOIN user_brand_hist ubh
            ON e.user_id = ubh.user_id AND e.session_id = ubh.cutoff_sid AND m.brand_id = ubh.brand_id;
        """
    ).fetchdf()
    con.close()

    # 轻量文本匹配特征（字符级 Jaccard 重合度，无需大模型向量）
    def char_jaccard(q: str, t: str) -> float:
        sq, st = set(q.strip()), set(t.strip())
        if not sq or not st:
            return 0.0
        return len(sq & st) / len(sq | st)

    df["query_len"] = df["query"].astype(str).str.len()
    df["title_len"] = df["item_title"].astype(str).str.len()
    df["query_title_jaccard"] = [
        char_jaccard(q, t) for q, t in zip(df["query"].astype(str), df["item_title"].astype(str))
    ]
    print(
        f"    数据加载完成：总行数 {len(df):,} | "
        f"train={(df['time_split']=='train').sum():,} | "
        f"val={(df['time_split']=='val').sum():,} | "
        f"test={(df['time_split']=='test').sum():,}"
    )
    return df


def compute_ndcg_at_k(df_eval: pd.DataFrame, score_col: str, k: int = 5) -> tuple[float, int]:
    """按 session 计算同一曝光候选集上的 NDCG@K（仅统计至少有 1 次点击的会话）。"""
    ndcgs = []
    for _, grp in df_eval.groupby("session_id", sort=False):
        labels = grp["is_clicked"].to_numpy()
        if labels.sum() == 0:
            continue
        scores = grp[score_col].to_numpy()
        order = np.argsort(-scores, kind="mergesort")[:k]
        ideal_order = np.argsort(-labels, kind="mergesort")[:k]

        dcg = sum(labels[idx] / math.log2(rank + 2) for rank, idx in enumerate(order))
        idcg = sum(labels[idx] / math.log2(rank + 2) for rank, idx in enumerate(ideal_order))
        if idcg > 0:
            ndcgs.append(dcg / idcg)
    return (float(np.mean(ndcgs)) if ndcgs else 0.0), len(ndcgs)


def eval_metrics(df_test: pd.DataFrame, score_col: str) -> dict[str, Any]:
    """计算 ROC-AUC、PR-AUC、LogLoss 与 NDCG@5/10。"""
    y = df_test["is_clicked"].to_numpy()
    p = np.clip(df_test[score_col].to_numpy(), 1e-6, 1 - 1e-6)
    ndcg5, valid_sess = compute_ndcg_at_k(df_test, score_col, k=5)
    ndcg10, _ = compute_ndcg_at_k(df_test, score_col, k=10)
    return {
        "ROC-AUC": round(roc_auc_score(y, p), 4),
        "PR-AUC": round(average_precision_score(y, p), 4),
        "LogLoss": round(log_loss(y, p), 4),
        "NDCG@5": round(ndcg5, 4),
        "NDCG@10": round(ndcg10, 4),
        "有效正反馈会话数": valid_sess,
    }


def user_bootstrap_diff(
    df_test: pd.DataFrame,
    col_a: str,
    col_b: str,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, float, float]:
    """按 user_id 整户重采样，计算 (col_b - col_a) 的 AUC 差值均值与 95% 置信区间。"""
    rng = np.random.default_rng(seed)
    users = df_test["user_id"].unique()
    grouped = {u: g for u, g in df_test.groupby("user_id", sort=False)}
    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(users, size=len(users), replace=True)
        sub = pd.concat([grouped[u] for u in sampled], ignore_index=True)
        y = sub["is_clicked"].to_numpy()
        if len(np.unique(y)) < 2:
            continue
        diffs.append(roc_auc_score(y, sub[col_b]) - roc_auc_score(y, sub[col_a]))
    arr = np.array(diffs)
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def train_models(df: pd.DataFrame) -> pd.DataFrame:
    """运行 LR 基线与 LightGBM M0/M1/M2 对照实验，返回附带预测分数的 test_df。"""
    m0_cols = ["query_len", "title_len", "query_title_jaccard", "cat1_id", "cat2_id", "brand_id", "item_train_impr", "item_train_ctr"]
    m1_cols = m0_cols + [
        "is_missing_history", "hist_session_cnt", "hist_click_cnt", "hist_cat1_entropy",
        "hist_cat1_nunique", "top_cat1_share", "match_top_cat1", "user_item_cat1_share", "user_item_brand_share",
    ]
    m2_cols = m1_cols + ["recent3_click_cnt", "match_recent3_top_cat1", "is_recent_shift", "user_recent3_cat1_share"]

    train_df = df[df["time_split"] == "train"].copy()
    val_df = df[df["time_split"] == "val"].copy()
    test_df = df[df["time_split"] == "test"].copy()

    # 1. 逻辑回归 Sanity Check（仅用于核验特征方向）
    print("\n2/5 正在运行逻辑回归 (LR) 基线检查...")
    lr_num_cols = [c for c in m2_cols if c not in {"cat1_id", "cat2_id", "brand_id"}]
    for name, cols in [("LR_M0", [c for c in m0_cols if c in lr_num_cols]), ("LR_M1", [c for c in m1_cols if c in lr_num_cols]), ("LR_M2", [c for c in m2_cols if c in lr_num_cols])]:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(train_df[cols].fillna(0))
        X_te = scaler.transform(test_df[cols].fillna(0))
        clf = LogisticRegression(max_iter=300, C=1.0)
        clf.fit(X_tr, train_df["is_clicked"])
        test_df[f"pred_{name}"] = clf.predict_proba(X_te)[:, 1]
        print(f"    {name} Test ROC-AUC = {roc_auc_score(test_df['is_clicked'], test_df[f'pred_{name}']):.4f}")

    # 2. LightGBM 统一框架对比 M0 / M1 / M2
    print("\n3/5 正在运行 LightGBM 控制变量对照实验 (M0 / M1 / M2)...")
    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_estimators": 600,
        "verbose": -1,
    }
    cat_cols = ["cat1_id", "cat2_id", "brand_id"]

    results = []
    for name, cols in [("M0", m0_cols), ("M1", m1_cols), ("M2", m2_cols)]:
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            train_df[cols],
            train_df["is_clicked"],
            eval_set=[(val_df[cols], val_df["is_clicked"])],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        test_df[f"pred_{name}"] = model.predict_proba(test_df[cols])[:, 1]
        metrics = eval_metrics(test_df, f"pred_{name}")
        metrics["模型"] = f"LGBM_{name} (best_iter={model.best_iteration_})"
        results.append(metrics)

    print("\n=== 全局测试集指标对比 ===")
    print(pd.DataFrame(results)[["模型", "ROC-AUC", "PR-AUC", "LogLoss", "NDCG@5", "NDCG@10", "有效正反馈会话数"]].to_string(index=False))

    # 3. 人群切片评估（阈值仅由训练集确定）
    print("\n4/5 正在进行人群切片对比与用户级 Bootstrap 置信区间测算...")
    entropy_med = float(train_df.loc[train_df["hist_click_cnt"] > 0, "hist_cat1_entropy"].median())
    test_df["cohort_sparsity"] = np.where(test_df["hist_click_cnt"] < 3, "稀疏历史(<3次点击)", "丰富历史(>=3次点击)")
    test_df["cohort_entropy"] = np.where(
        test_df["hist_click_cnt"] == 0,
        "零历史",
        np.where(test_df["hist_cat1_entropy"] <= entropy_med, "兴趣集中", "兴趣分散"),
    )
    test_df["cohort_shift"] = np.where(test_df["is_recent_shift"] == 1, "近期偏好漂移", "近期稳定/无历史")

    for slice_col in ["cohort_sparsity", "cohort_entropy", "cohort_shift"]:
        print(f"\n--- 切片维度: {slice_col} ---")
        rows = []
        for val_name, sub in test_df.groupby(slice_col):
            auc0 = roc_auc_score(sub["is_clicked"], sub["pred_M0"])
            auc1 = roc_auc_score(sub["is_clicked"], sub["pred_M1"])
            auc2 = roc_auc_score(sub["is_clicked"], sub["pred_M2"])
            d10_m, d10_l, d10_h = user_bootstrap_diff(sub, "pred_M0", "pred_M1", n_boot=100)
            d21_m, d21_l, d21_h = user_bootstrap_diff(sub, "pred_M1", "pred_M2", n_boot=100)
            rows.append(
                {
                    "人群": val_name,
                    "曝光行数": len(sub),
                    "用户数": sub["user_id"].nunique(),
                    "M0_AUC": round(auc0, 4),
                    "M1_AUC": round(auc1, 4),
                    "M2_AUC": round(auc2, 4),
                    "M1-M0 (95% CI)": f"{d10_m:+.4f} [{d10_l:+.4f}, {d10_h:+.4f}]",
                    "M2-M1 (95% CI)": f"{d21_m:+.4f} [{d21_l:+.4f}, {d21_h:+.4f}]",
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))

    return test_df


def save_eval_to_duckdb(db_path: str, test_df: pd.DataFrame) -> None:
    """将测试集 M0/M1/M2 预测分写入 DuckDB model_eval_results 表。"""
    print("\n5/5 正在将测试集预测结果写入 DuckDB `model_eval_results` ...")
    records = []
    for ver in ["M0", "M1", "M2"]:
        sub = test_df[["user_id", "session_id", "item_id", "is_clicked", "cohort_sparsity"]].copy()
        sub["model_ver"] = ver
        sub["pred_score"] = test_df[f"pred_{ver}"].values
        sub = sub.rename(columns={"cohort_sparsity": "cohort_label"})
        records.append(sub[["user_id", "session_id", "item_id", "model_ver", "pred_score", "is_clicked", "cohort_label"]])

    out_df = pd.concat(records, ignore_index=True)
    con = duckdb.connect(db_path)
    con.execute("DELETE FROM model_eval_results;")
    con.register("eval_view", out_df)
    con.execute("INSERT INTO model_eval_results SELECT * FROM eval_view;")
    con.close()
    print(f"    写入完成，共 {len(out_df):,} 条预测记录。")


def main() -> None:
    parser = argparse.ArgumentParser(description="KuaiSearch M0/M1/M2 控制变量建模与评估")
    parser.add_argument("--db_path", type=str, default="data/kuaisearch.duckdb")
    args = parser.parse_args()

    df = load_and_build_features(args.db_path)
    test_df = train_models(df)
    save_eval_to_duckdb(args.db_path, test_df)


if __name__ == "__main__":
    main()