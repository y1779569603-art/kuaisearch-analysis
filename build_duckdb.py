from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

REPO_ID = "benchen4395/KuaiSearch"


def download_recall_lite(cache_dir: str) -> str:
    """下载 recall_lite/train.jsonl（245.85 MB）到本地。"""
    print("1/5 正在检查/下载 recall_lite/train.jsonl ...")
    local_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="recall_lite/train.jsonl",
        repo_type="dataset",
        local_dir=cache_dir,
    )
    print(f"    已就绪: {local_path}")
    return local_path


def sample_users_and_events(
    recall_path: str,
    n_users: int,
    seed: int = 42,
) -> tuple[pd.DataFrame, set[int]]:
    """按 user_id 整户抽样并展开为 (user_id, session_id, item_id) 事件表。"""
    print(f"2/5 正在扫描全部用户并随机抽取 {n_users:,} 名用户（seed={seed}）...")
    all_users: set[int] = set()
    with open(recall_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            all_users.add(int(row["user_id"]))

    rng = random.Random(seed)
    sorted_users = sorted(all_users)
    sampled_users = set(rng.sample(sorted_users, min(n_users, len(sorted_users))))
    print(f"    总用户数: {len(all_users):,} | 抽取用户数: {len(sampled_users):,}")

    events: list[dict[str, Any]] = []
    needed_items: set[int] = set()
    session_cnt = 0

    with open(recall_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            uid = int(row["user_id"])
            if uid not in sampled_users:
                continue
            session_cnt += 1
            sid = int(row["session_id"])
            t_idx = int(row["time_index"])
            query = str(row["query"])
            split = str(row["split"])
            impressed = row["impressed_item_ids"] or []
            clicked = set(row["clicked_item_ids"] or [])
            purchased = set(row["purchased_item_ids"] or [])

            for iid in impressed:
                iid_int = int(iid)
                needed_items.add(iid_int)
                events.append(
                    {
                        "user_id": uid,
                        "session_id": sid,
                        "time_index": t_idx,
                        "query": query,
                        "split": split,
                        "item_id": iid_int,
                        "is_clicked": 1 if iid_int in clicked else 0,
                        "is_purchased": 1 if iid_int in purchased else 0,
                    }
                )

    events_df = pd.DataFrame(events)
    print(
        f"    抽样会话数: {session_cnt:,} | 展开曝光行: {len(events_df):,} | "
        f"涉及唯一商品数: {len(needed_items):,}"
    )
    return events_df, needed_items


def stream_filter_items(needed_items: set[int]) -> pd.DataFrame:
    """流式扫描 items_lite/train.jsonl，仅保留抽样样本中出现的商品。"""
    print("3/5 正在流式过滤 items_lite/train.jsonl（仅保留匹配商品）...")
    ds = load_dataset(
        REPO_ID,
        data_files="items_lite/train.jsonl",
        split="train",
        streaming=True,
    )
    matched: list[dict[str, Any]] = []
    scanned = 0
    for row in ds:
        scanned += 1
        iid = int(row["item_id"])
        if iid in needed_items:
            matched.append(
                {
                    "item_id": iid,
                    "item_title": row.get("item_title", ""),
                    "brand_id": int(row.get("brand_id", 0)),
                    "brand_name": row.get("brand_name", "UNKNOWN"),
                    "seller_id": int(row.get("seller_id", 0)),
                    "seller_name": row.get("seller_name", "UNKNOWN"),
                    "cat1_id": int(row.get("category_level1_id", 0)),
                    "cat1_name": row.get("category_level1_name", "UNKNOWN"),
                    "cat2_id": int(row.get("category_level2_id", 0)),
                    "cat2_name": row.get("category_level2_name", "UNKNOWN"),
                    "cat3_id": int(row.get("category_level3_id", 0)),
                    "cat3_name": row.get("category_level3_name", "UNKNOWN"),
                }
            )
            if len(matched) == len(needed_items):
                break
        if scanned % 500_000 == 0:
            print(f"    已扫描商品 {scanned:,} 条，命中 {len(matched):,}/{len(needed_items):,} ...")

    items_df = pd.DataFrame(matched)
    cov = len(items_df) / max(len(needed_items), 1) * 100
    print(f"    扫描完成：共扫描 {scanned:,} 条，命中 {len(items_df):,} 条（商品覆盖率 {cov:.2f}%）")
    return items_df


def build_base_tables(
    db_path: str,
    events_df: pd.DataFrame,
    items_df: pd.DataFrame,
) -> None:
    """写入基础事件表与商品元数据表。"""
    print(f"4/5 正在写入 DuckDB 数据库: {db_path} ...")
    os.makedirs(Path(db_path).parent, exist_ok=True)
    con = duckdb.connect(db_path)

    con.execute("DROP TABLE IF EXISTS search_events;")
    con.execute("DROP TABLE IF EXISTS item_metadata;")
    con.execute("DROP TABLE IF EXISTS model_eval_results;")

    con.register("events_view", events_df)
    con.register("items_view", items_df)

    con.execute("CREATE TABLE search_events AS SELECT * FROM events_view;")
    con.execute("CREATE TABLE item_metadata AS SELECT * FROM items_view;")
    con.execute(
        """
        CREATE TABLE model_eval_results (
            user_id BIGINT,
            session_id BIGINT,
            item_id BIGINT,
            model_ver VARCHAR,
            pred_score DOUBLE,
            is_clicked INTEGER,
            cohort_label VARCHAR
        );
        """
    )
    con.close()


def rebuild_snapshots(db_path: str) -> None:
    """仅用 DuckDB 已有表重建防穿越快照表 `user_profile_snapshots`。"""
    print("5/5 正在用 SQL 构建严格防穿越的 user_profile_snapshots ...")
    con = duckdb.connect(db_path)
    con.execute("DROP TABLE IF EXISTS user_profile_snapshots;")

    # 口径：仅使用 e.time_index < curr.time_index 的历史已完成会话
    con.execute(
        """
        CREATE TABLE user_profile_snapshots AS
        WITH sessions AS (
            SELECT DISTINCT user_id, session_id, time_index
            FROM search_events
        ),
        session_ranked AS (
            SELECT
                user_id,
                session_id,
                time_index,
                ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY time_index, session_id) AS sess_seq
            FROM sessions
        ),
        hist_events AS (
            SELECT
                curr.user_id,
                curr.session_id AS profile_cutoff_session_id,
                curr.time_index AS profile_cutoff_time,
                curr.sess_seq AS curr_seq,
                e.session_id AS prev_session_id,
                prev_sr.sess_seq AS prev_seq,
                e.item_id,
                e.is_clicked,
                e.is_purchased,
                COALESCE(m.cat1_id, -1) AS cat1_id,
                COALESCE(m.cat1_name, 'UNKNOWN') AS cat1_name,
                COALESCE(m.brand_id, -1) AS brand_id,
                COALESCE(m.brand_name, 'UNKNOWN') AS brand_name
            FROM session_ranked curr
            LEFT JOIN search_events e
                ON curr.user_id = e.user_id
               AND e.time_index < curr.time_index
            LEFT JOIN session_ranked prev_sr
                ON e.user_id = prev_sr.user_id
               AND e.session_id = prev_sr.session_id
            LEFT JOIN item_metadata m
                ON e.item_id = m.item_id
        ),
        user_agg AS (
            SELECT
                user_id,
                profile_cutoff_session_id,
                profile_cutoff_time,
                COUNT(DISTINCT CASE WHEN prev_session_id IS NOT NULL THEN prev_session_id END) AS hist_session_cnt,
                COUNT(item_id) AS hist_impressed_cnt,
                COALESCE(SUM(is_clicked), 0) AS hist_click_cnt,
                COALESCE(SUM(is_purchased), 0) AS hist_purchase_cnt,
                COALESCE(SUM(CASE WHEN prev_seq >= curr_seq - 3 THEN is_clicked ELSE 0 END), 0) AS recent3_click_cnt
            FROM hist_events
            GROUP BY 1, 2, 3
        ),
        cat_counts AS (
            SELECT
                user_id,
                profile_cutoff_session_id,
                cat1_id,
                cat1_name,
                SUM(is_clicked) AS cat_clicks,
                SUM(CASE WHEN prev_seq >= curr_seq - 3 THEN is_clicked ELSE 0 END) AS recent3_cat_clicks
            FROM hist_events
            WHERE is_clicked = 1
            GROUP BY 1, 2, 3, 4
        ),
        cat_ranked AS (
            SELECT
                *,
                SUM(cat_clicks) OVER (PARTITION BY user_id, profile_cutoff_session_id) AS total_clicks,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id, profile_cutoff_session_id
                    ORDER BY cat_clicks DESC, cat1_id ASC
                ) AS rn_all,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id, profile_cutoff_session_id
                    ORDER BY recent3_cat_clicks DESC, cat1_id ASC
                ) AS rn_recent
            FROM cat_counts
        ),
        cat_entropy AS (
            SELECT
                user_id,
                profile_cutoff_session_id,
                -SUM((cat_clicks * 1.0 / total_clicks) * LN(cat_clicks * 1.0 / total_clicks)) AS hist_cat1_entropy,
                COUNT(DISTINCT cat1_id) AS hist_cat1_nunique
            FROM cat_ranked
            WHERE total_clicks > 0
            GROUP BY 1, 2
        )
        SELECT
            u.user_id,
            u.profile_cutoff_session_id,
            u.profile_cutoff_time,
            u.hist_session_cnt,
            u.hist_impressed_cnt,
            u.hist_click_cnt,
            u.hist_purchase_cnt,
            u.recent3_click_cnt,
            CASE WHEN u.hist_click_cnt = 0 THEN 1 ELSE 0 END AS is_missing_history,
            COALESCE(c_top.cat1_id, -1) AS top_cat1_id,
            COALESCE(c_top.cat1_name, 'NO_HISTORY') AS top_cat1_name,
            CASE
                WHEN u.hist_click_cnt > 0 THEN ROUND(c_top.cat_clicks * 1.0 / u.hist_click_cnt, 4)
                ELSE 0.0
            END AS top_cat1_share,
            COALESCE(c_rec.cat1_id, -1) AS recent3_top_cat1_id,
            COALESCE(c_rec.cat1_name, 'NO_HISTORY') AS recent3_top_cat1_name,
            COALESCE(ROUND(ce.hist_cat1_entropy, 4), 0.0) AS hist_cat1_entropy,
            COALESCE(ce.hist_cat1_nunique, 0) AS hist_cat1_nunique
        FROM user_agg u
        LEFT JOIN cat_ranked c_top
            ON u.user_id = c_top.user_id
           AND u.profile_cutoff_session_id = c_top.profile_cutoff_session_id
           AND c_top.rn_all = 1
        LEFT JOIN cat_ranked c_rec
            ON u.user_id = c_rec.user_id
           AND u.profile_cutoff_session_id = c_rec.profile_cutoff_session_id
           AND c_rec.rn_recent = 1
           AND c_rec.recent3_cat_clicks > 0
        LEFT JOIN cat_entropy ce
            ON u.user_id = ce.user_id
           AND u.profile_cutoff_session_id = ce.profile_cutoff_session_id;
        """
    )

    stats = con.execute(
        """
        SELECT
            COUNT(*) AS total_snapshots,
            SUM(is_missing_history) AS zero_click_hist_snapshots,
            ROUND(AVG(hist_session_cnt), 2) AS avg_hist_sessions,
            ROUND(AVG(hist_click_cnt), 2) AS avg_hist_clicks
        FROM user_profile_snapshots;
        """
    ).fetchdf()
    print("\n=== DuckDB 快照表验收摘要 ===")
    print(stats.to_string(index=False))
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 KuaiSearch DuckDB 核心表")
    parser.add_argument("--n_users", type=int, default=5000, help="按 user_id 抽取的用户数，默认 5000")
    parser.add_argument("--cache_dir", type=str, default="data/raw", help="原始数据缓存目录")
    parser.add_argument("--db_path", type=str, default="data/kuaisearch.duckdb", help="DuckDB 文件输出路径")
    parser.add_argument("--seed", type=int, default=42, help="随机抽样种子")
    parser.add_argument("--snapshots_only", action="store_true", help="仅重建快照表，不重新读取原始数据")
    args = parser.parse_args()

    if not args.snapshots_only:
        recall_path = download_recall_lite(args.cache_dir)
        events_df, needed_items = sample_users_and_events(recall_path, n_users=args.n_users, seed=args.seed)
        items_df = stream_filter_items(needed_items)
        build_base_tables(args.db_path, events_df, items_df)

    rebuild_snapshots(args.db_path)


if __name__ == "__main__":
    main()