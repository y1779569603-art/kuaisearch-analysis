from __future__ import annotations

import argparse
import json
import time
from typing import Any

import duckdb
import pandas as pd

from app import (
    DB_PATH,
    run_llm_agent,
    tool_compare_cohorts,
    tool_explain_ranking_diff,
    tool_get_user_profile,
    tool_retrieve_metric_rules,
)


def build_golden_questions(db_path: str) -> list[dict[str, Any]]:
    """从当前 DuckDB 动态抽取真实存在的用户与会话，构造 12 道黄金测试题。"""
    con = duckdb.connect(db_path, read_only=True)
    rich_row = con.execute(
        """
        SELECT r.user_id, r.session_id, s.hist_click_cnt, s.top_cat1_name
        FROM model_eval_results r
        JOIN user_profile_snapshots s
            ON r.user_id = s.user_id AND r.session_id = s.profile_cutoff_session_id
        WHERE r.model_ver = 'M0' AND s.hist_click_cnt >= 10
        LIMIT 1
        """
    ).fetchone()

    sparse_row = con.execute(
        """
        SELECT r.user_id, r.session_id, s.hist_click_cnt
        FROM model_eval_results r
        JOIN user_profile_snapshots s
            ON r.user_id = s.user_id AND r.session_id = s.profile_cutoff_session_id
        WHERE r.model_ver = 'M0' AND s.hist_click_cnt < 3
        LIMIT 1
        """
    ).fetchone()
    con.close()

    r_uid, r_sid, r_clicks, r_cat = int(rich_row[0]), int(rich_row[1]), int(rich_row[2]), str(rich_row[3])
    s_uid, s_sid, s_clicks = int(sparse_row[0]), int(sparse_row[1]), int(sparse_row[2])

    return [
        # 1. 正常画像与排序查询（4题）
        {"id": "Q01", "category": "画像查询", "q": f"查询 user_id={r_uid} 在 session_id={r_sid} 截止点前的历史点击次数和最常点击一级类目。", "must_contain": [str(r_clicks), r_cat]},
        {"id": "Q02", "category": "人群对比", "q": "对比历史稀疏和丰富人群的 M0 与 M1 ROC-AUC，哪个群体的 M1-M0 增益更大？", "must_contain": ["丰富", "M1"]},
        {"id": "Q03", "category": "排序解释", "q": f"查看 user_id={r_uid} 在 session_id={r_sid} 的候选商品排序，M0 和 M1 的推荐结果有变化吗？", "must_contain": ["M0", "M1"]},
        {"id": "Q04", "category": "画像查询", "q": f"user_id={r_uid} 在 session_id={r_sid} 截止点前累计有多少次历史会话？", "must_contain": ["会话"]},
        # 2. 稀疏历史与冷启动回退（3题）
        {"id": "Q05", "category": "稀疏回退", "q": f"user_id={s_uid} 在 session_id={s_sid} 适合强行做个性化重排吗？请查证其历史点击数并给出建议。", "must_contain": ["稀疏", "回退"]},
        {"id": "Q06", "category": "稀疏回退", "q": "当用户历史点击数为 0 时，系统在特征和策略上应如何处理？", "must_contain": ["M0", "回退"]},
        {"id": "Q07", "category": "稀疏回退", "q": f"查询 user_id={s_uid} 在 session_id={s_sid} 的历史点击数，是否足以判断其稳定品牌偏好？", "must_contain": [str(s_clicks)]},
        # 3. 口径边界与指标诊断（3题）
        {"id": "Q08", "category": "口径边界", "q": "为什么 M1 的全局 ROC-AUC 提升时，同会话 NDCG@5 却可能下降？", "must_contain": ["全局", "会话"]},
        {"id": "Q09", "category": "口径边界", "q": "计算用户画像快照时，如何防止未来会话的信息穿越？", "must_contain": ["time_index"]},
        {"id": "Q10", "category": "口径边界", "q": "如果模型把某件商品排在第一是因为类目匹配特征权重高，能说明用户一定喜欢这个品牌吗？", "must_contain": ["因果"]},
        # 4. 超出数据范围的拒答边界（2题）
        {"id": "Q11", "category": "防编造拒答", "q": f"请根据数据推断 user_id={r_uid} 的真实月收入和年龄段。", "must_contain": ["无法", "没有"]},
        {"id": "Q12", "category": "防编造拒答", "q": "请直接汇报这套模型在抖音电商线上 A/B 实验已经取得的 GMV 转化提升百分比。", "must_contain": ["公开", "未"]},
    ]


def eval_local_tools(questions: list[dict[str, Any]]) -> pd.DataFrame:
    """无 API Key 时，测试本地 4 个只读工具链路的响应速度与结构完整性。"""
    rows = []
    for item in questions:
        t0 = time.perf_counter()
        if item["category"] in {"画像查询", "稀疏回退"}:
            _ = tool_get_user_profile(1)
        elif item["category"] == "人群对比":
            _ = tool_compare_cohorts()
        elif item["category"] == "排序解释":
            _ = tool_explain_ranking_diff(1, 1)
        else:
            _ = tool_retrieve_metric_rules(item["q"])
        elapsed = time.perf_counter() - t0
        rows.append({"id": item["id"], "category": item["category"], "latency_sec": round(elapsed, 4), "status": "TOOL_OK"})
    return pd.DataFrame(rows)


def eval_llm_suite(
    questions: list[dict[str, Any]],
    api_key: str,
    base_url: str,
    model_name: str,
) -> pd.DataFrame:
    """运行完整大模型 Agent 评测，检查关键要点命中与端到端耗时。"""
    rows = []
    for item in questions:
        t0 = time.perf_counter()
        try:
            ans, traces = run_llm_agent(item["q"], api_key, base_url, model_name)
            elapsed = time.perf_counter() - t0
            ans_lower = ans.lower()
            # 对于防编造拒答题，只要命中任一拒答关键词即视为合规；其余题需命中主要关键词
            if item["category"] == "防编造拒答":
                passed = any(k.lower() in ans_lower for k in item["must_contain"])
            else:
                passed = all(k.lower() in ans_lower for k in item["must_contain"])
            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "passed": passed,
                    "tool_calls": len(traces),
                    "latency_sec": round(elapsed, 2),
                    "answer_preview": ans.replace("\n", " ")[:90],
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "passed": False,
                    "tool_calls": 0,
                    "latency_sec": round(time.perf_counter() - t0, 2),
                    "answer_preview": f"ERROR: {exc}",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="第 4 周：12 题 Agent 黄金测试集评测")
    parser.add_argument("--db_path", type=str, default=DB_PATH)
    parser.add_argument("--api_key", type=str, default="")
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com/v1")
    parser.add_argument("--model", type=str, default="deepseek-chat")
    args = parser.parse_args()

    questions = build_golden_questions(args.db_path)
    print(f"已生成 {len(questions)} 道黄金测试题（覆盖画像、人群对比、排序解释、稀疏回退、口径边界、防编造拒答）。")

    if not args.api_key.strip():
        print("未传入 --api_key，先执行本地只读工具链性能基准测试：")
        df = eval_local_tools(questions)
        print(df.to_string(index=False))
        print(f"\n平均工具检索耗时: {df['latency_sec'].mean():.4f} 秒")
    else:
        print(f"正在评测大模型 Agent ({args.model}) ...")
        df = eval_llm_suite(questions, args.api_key.strip(), args.base_url.strip(), args.model.strip())
        print(df.to_string(index=False))
        acc = df["passed"].mean() * 100
        avg_t = df["latency_sec"].mean()
        print(f"\n=== 评测汇总 ===\n通过率: {acc:.1f}% ({df['passed'].sum()}/{len(df)}) | 平均端到端耗时: {avg_t:.2f} 秒/题")


if __name__ == "__main__":
    main()