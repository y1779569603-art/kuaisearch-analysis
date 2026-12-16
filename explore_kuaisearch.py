from __future__ import annotations

import argparse
from typing import Any

import pandas as pd
from huggingface_hub import HfApi


REPO_ID = "benchen4395/KuaiSearch"


def list_repo_files(repo_id: str = REPO_ID) -> list[dict[str, Any]]:
    """列出 Hugging Face 数据集仓库中的文件与大小（MB）。"""
    api = HfApi()
    info = api.dataset_info(repo_id=repo_id, files_metadata=True)
    files = []
    for sibling in info.siblings or []:
        size_mb = (sibling.size or 0) / (1024 * 1024)
        files.append({"filename": sibling.rfilename, "size_mb": round(size_mb, 2)})
    return sorted(files, key=lambda x: x["filename"])


def stream_sample(
    repo_id: str,
    data_file: str,
    max_rows: int = 20_000,
) -> pd.DataFrame:
    """流式读取指定数据文件的前 max_rows 行，避免全量下载。"""
    from datasets import load_dataset

    ds = load_dataset(
        repo_id,
        data_files=data_file,
        split="train",
        streaming=True,
    )
    rows = []
    for idx, row in enumerate(ds):
        rows.append(row)
        if idx + 1 >= max_rows:
            break
    return pd.DataFrame(rows)


def inspect_dataframe(df: pd.DataFrame, name: str) -> None:
    """输出字段类型、缺失率、样本值及关键业务核验指标。"""
    print(f"\n{'=' * 60}")
    print(f"[{name}] 抽样行数: {len(df):,} | 列数: {len(df.columns)}")
    print("=" * 60)

    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "null_rate": (df.isna().mean() * 100).round(2),
            "sample_val": [
                repr(df[col].dropna().iloc[0])[:80] if df[col].notna().any() else "ALL_NULL"
                for col in df.columns
            ],
        }
    )
    print("\n--- 字段 Schema 与缺失率 (%) ---")
    print(summary.to_string())

    candidate_user_cols = [c for c in df.columns if "user" in c.lower() or c in {"uid"}]
    candidate_sess_cols = [c for c in df.columns if "session" in c.lower() or "search" in c.lower() or "req" in c.lower()]
    candidate_time_cols = [c for c in df.columns if "time" in c.lower() or "ts" in c.lower() or "day" in c.lower()]
    candidate_label_cols = [c for c in df.columns if any(k in c.lower() for k in ("click", "buy", "pay", "purch", "label", "ctr", "feedback"))]

    print("\n--- 关键业务键核验 ---")
    if candidate_user_cols:
        ucol = candidate_user_cols[0]
        if not df[ucol].apply(lambda x: isinstance(x, (list, dict))).any():
            n_users = df[ucol].nunique(dropna=True)
            print(f"用户列 `{ucol}` 唯一值数: {n_users:,} (平均每人样本行: {len(df) / max(n_users, 1):.2f})")

    if candidate_sess_cols:
        scol = candidate_sess_cols[0]
        if not df[scol].apply(lambda x: isinstance(x, (list, dict))).any():
            n_sess = df[scol].nunique(dropna=True)
            print(f"会话/请求列 `{scol}` 唯一值数: {n_sess:,}")
            if candidate_user_cols:
                ucol = candidate_user_cols[0]
                sess_per_user = df.groupby(scol)[ucol].nunique()
                multi_user_sess = int((sess_per_user > 1).sum())
                print(f"跨多用户的 `{scol}` 数量（若 >0 说明需用 user_id + session_id 联合主键）: {multi_user_sess}")

    if candidate_time_cols:
        for tcol in candidate_time_cols[:2]:
            if pd.api.types.is_numeric_dtype(df[tcol]):
                print(
                    f"时间列 `{tcol}` 范围: min={df[tcol].min()}, max={df[tcol].max()}, "
                    f"median={df[tcol].median()}"
                )

    if candidate_label_cols:
        print("\n--- 标签分布 ---")
        for lcol in candidate_label_cols:
            is_nested = df[lcol].dropna().head(20).apply(lambda x: isinstance(x, (list, dict))).any()
            if is_nested:
                lengths = df[lcol].dropna().apply(len)
                non_empty_rate = (lengths > 0).mean() * 100
                print(f"`{lcol}` (列表字段): 非空比例={non_empty_rate:.2f}%, 平均长度={lengths.mean():.2f}, 最大长度={lengths.max()}")
            else:
                vc = df[lcol].value_counts(dropna=False).head(5).to_dict()
                print(f"`{lcol}` Top 值分布: {vc}")


def check_item_coverage(
    behavior_df: pd.DataFrame,
    item_df: pd.DataFrame,
) -> None:
    """核验行为表与商品元数据表的关联覆盖率（支持 list 与标量 ID）。"""
    m_item_cols = [c for c in item_df.columns if "item" in c.lower() or "pid" in c.lower()]
    if not m_item_cols:
        print("商品元数据中未找到 item_id 列，跳过覆盖率检查。")
        return
    m_col = m_item_cols[0]
    m_items = set(item_df[m_col].dropna().unique())

    if "impressed_item_ids" in behavior_df.columns:
        b_items = {iid for lst in behavior_df["impressed_item_ids"].dropna() for iid in lst}
    elif "target_item_id" in behavior_df.columns:
        b_items = set(behavior_df["target_item_id"].dropna().unique())
    else:
        print("行为表中未找到 impressed_item_ids 或 target_item_id，跳过覆盖率检查。")
        return

    covered = len(b_items & m_items)
    print(
        f"\n[商品元数据抽样覆盖率] 行为样本唯一商品数: {len(b_items):,} | "
        f"当前元数据抽样命中数: {covered:,} ({covered / max(len(b_items), 1) * 100:.2f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="KuaiSearch Day 1 流式探查脚本")
    parser.add_argument("--behavior_file", type=str, default="", help="指定行为文件名（如 recall_lite/train.jsonl），留空则仅列出仓库文件")
    parser.add_argument("--item_file", type=str, default="", help="可选：指定商品元数据文件名（如 items_lite/train.jsonl）")
    parser.add_argument("--max_rows", type=int, default=20_000, help="流式抽样行数，默认 20,000")
    args = parser.parse_args()

    print(f"正在获取 {REPO_ID} 文件目录...")
    files = list_repo_files(REPO_ID)
    print(pd.DataFrame(files).to_string(index=False))

    if not args.behavior_file:
        print(
            "\n提示：请从上方目录中挑选目标子集，然后运行：\n"
            "python explore_kuaisearch.py --behavior_file <文件名> [--item_file <商品文件名>]"
        )
        return

    behavior_df = stream_sample(REPO_ID, args.behavior_file, max_rows=args.max_rows)
    inspect_dataframe(behavior_df, name=args.behavior_file)

    if args.item_file:
        item_df = stream_sample(REPO_ID, args.item_file, max_rows=args.max_rows)
        inspect_dataframe(item_df, name=args.item_file)
        check_item_coverage(behavior_df, item_df)


if __name__ == "__main__":
    main()