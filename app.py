from __future__ import annotations

import json
import os
import time
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score

DB_PATH = "data/kuaisearch.duckdb"

# 内置口径与方法论知识库（供 retrieve_metric_rules 检索）
METRIC_DOCS = [
    {
        "topic": "防时间穿越口径 (profile_cutoff)",
        "content": "计算用户在某次搜索会话的画像时，严格只聚合 time_index 小于当前会话的历史已完成会话，禁止使用当前或未来会话的点击/购买结果。",
    },
    {
        "topic": "ROC-AUC 与 NDCG@5 差异解释",
        "content": "ROC-AUC 混同所有用户和会话计算全局区分度，容易受用户历史活跃度等跨用户特征影响；NDCG@5 衡量同一场搜索内部把点击商品排在 Top5 的能力，是搜索排序的核心业务指标。",
    },
    {
        "topic": "稀疏历史与冷启动回退规则",
        "content": "当用户历史点击数 < 3 次（或为零历史）时，个性化特征置信度低，M1-M0 增益在统计上不显著，系统应显式标记缺失并回退至 M0 通用匹配。",
    },
    {
        "topic": "曝光偏差与因果边界",
        "content": "离线日志仅反映既有曝光策略下可观察到的点击行为。未点击不等于绝对不喜欢，模型特征归因仅解释预测分变化，不能直接等同于行为因果。",
    },
]


@st.cache_resource
def get_connection(db_path: str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(db_path, read_only=True)


# ==================== 4 个只读分析工具 ====================

def tool_get_user_profile(user_id: int, session_id: int | None = None) -> dict[str, Any]:
    """工具 1：查询指定用户在截止点前的防穿越画像与历史类目分布。"""
    con = get_connection(DB_PATH)
    if session_id is None:
        row = con.execute(
            """
            SELECT * FROM user_profile_snapshots
            WHERE user_id = ?
            ORDER BY profile_cutoff_time DESC LIMIT 1
            """,
            [user_id],
        ).fetchdf()
    else:
        row = con.execute(
            """
            SELECT * FROM user_profile_snapshots
            WHERE user_id = ? AND profile_cutoff_session_id = ?
            """,
            [user_id, session_id],
        ).fetchdf()

    if row.empty:
        return {"error": f"未找到 user_id={user_id} 的画像快照"}

    snap = row.iloc[0].to_dict()
    cutoff_time = int(snap["profile_cutoff_time"])
    cat_dist = con.execute(
        """
        SELECT
            COALESCE(m.cat1_name, 'UNKNOWN') AS cat1_name,
            COUNT(*) AS click_cnt
        FROM search_events e
        LEFT JOIN item_metadata m ON e.item_id = m.item_id
        WHERE e.user_id = ? AND e.time_index < ? AND e.is_clicked = 1
        GROUP BY 1
        ORDER BY click_cnt DESC
        LIMIT 5
        """,
        [user_id, cutoff_time],
    ).fetchdf()

    return {
        "user_id": int(user_id),
        "cutoff_session_id": int(snap["profile_cutoff_session_id"]),
        "hist_session_cnt": int(snap["hist_session_cnt"]),
        "hist_click_cnt": int(snap["hist_click_cnt"]),
        "is_sparse_history": int(snap["hist_click_cnt"]) < 3,
        "top_cat1_name": snap["top_cat1_name"],
        "top_cat1_share": float(snap["top_cat1_share"]),
        "recent3_top_cat1_name": snap["recent3_top_cat1_name"],
        "hist_cat1_entropy": float(snap["hist_cat1_entropy"]),
        "top5_hist_categories": cat_dist.to_dict(orient="records"),
    }


def tool_compare_cohorts() -> list[dict[str, Any]]:
    """工具 2：返回测试集各人群切片的 M0/M1/M2 ROC-AUC 与样本量。"""
    con = get_connection(DB_PATH)
    df = con.execute(
        """
        SELECT model_ver, cohort_label, pred_score, is_clicked, user_id
        FROM model_eval_results
        """
    ).fetchdf()
    out = []
    for cohort, grp in df.groupby("cohort_label"):
        row: dict[str, Any] = {
            "cohort": cohort,
            "n_users": int(grp["user_id"].nunique()),
            "n_impressions": int(len(grp[grp["model_ver"] == "M0"])),
        }
        for ver in ["M0", "M1", "M2"]:
            sub = grp[grp["model_ver"] == ver]
            if sub["is_clicked"].nunique() > 1:
                row[f"{ver}_AUC"] = round(float(roc_auc_score(sub["is_clicked"], sub["pred_score"])), 4)
            else:
                row[f"{ver}_AUC"] = None
        if row.get("M1_AUC") and row.get("M0_AUC"):
            row["M1_minus_M0"] = round(row["M1_AUC"] - row["M0_AUC"], 4)
        out.append(row)
    return out


def tool_explain_ranking_diff(user_id: int, session_id: int) -> dict[str, Any]:
    """工具 3：解释单次会话中 M0 与 M1/M2 的商品排序差异及真实点击反馈。"""
    con = get_connection(DB_PATH)
    df = con.execute(
        """
        SELECT
            r.item_id,
            r.model_ver,
            r.pred_score,
            r.is_clicked,
            e.query,
            COALESCE(m.item_title, '') AS item_title,
            COALESCE(m.cat1_name, 'UNKNOWN') AS cat1_name,
            COALESCE(m.brand_name, 'UNKNOWN') AS brand_name
        FROM model_eval_results r
        JOIN search_events e
            ON r.user_id = e.user_id AND r.session_id = e.session_id AND r.item_id = e.item_id
        LEFT JOIN item_metadata m ON r.item_id = m.item_id
        WHERE r.user_id = ? AND r.session_id = ?
        """,
        [user_id, session_id],
    ).fetchdf()

    if df.empty:
        return {"error": f"测试集未找到 user_id={user_id}, session_id={session_id} 的评估记录"}

    piv = df.pivot_table(
        index=["item_id", "item_title", "cat1_name", "brand_name", "is_clicked"],
        columns="model_ver",
        values="pred_score",
    ).reset_index()
    for col in ["M0", "M1", "M2"]:
        if col in piv.columns:
            piv[f"{col}_rank"] = piv[col].rank(ascending=False, method="min").astype(int)

    piv = piv.sort_values("M1_rank" if "M1_rank" in piv.columns else "M0_rank")
    return {
        "user_id": int(user_id),
        "session_id": int(session_id),
        "query": str(df["query"].iloc[0]),
        "total_candidates": int(len(piv)),
        "clicked_count": int(piv["is_clicked"].sum()),
        "top8_candidates": piv.head(8).to_dict(orient="records"),
    }


def tool_retrieve_metric_rules(query: str) -> list[dict[str, str]]:
    """工具 4：从口径知识库检索相关规则与解释边界。"""
    q_chars = set(query.lower())
    scored = []
    for doc in METRIC_DOCS:
        text = (doc["topic"] + " " + doc["content"]).lower()
        overlap = sum(1 for ch in q_chars if ch.strip() and ch in text)
        scored.append((overlap, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:2]]


# ==================== OpenAI 工具调用封装 ====================

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_user_profile",
            "description": "查询指定用户在截止点之前的防穿越历史画像和类目分布",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "integer"},
                    "session_id": {"type": "integer", "description": "可选：指定截止会话ID"},
                },
                "required": ["user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_cohorts",
            "description": "获取稀疏历史和丰富历史等人群切片的 M0/M1/M2 模型指标对比",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_ranking_diff",
            "description": "查看某次搜索会话中 M0、M1、M2 的商品排序差异与实际点击",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "integer"},
                    "session_id": {"type": "integer"},
                },
                "required": ["user_id", "session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_metric_rules",
            "description": "检索指标口径、防时间穿越规则、稀疏回退策略与解释边界文档",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]

TOOL_DISPATCH = {
    "get_user_profile": tool_get_user_profile,
    "compare_cohorts": tool_compare_cohorts,
    "explain_ranking_diff": tool_explain_ranking_diff,
    "retrieve_metric_rules": tool_retrieve_metric_rules,
}


def run_llm_agent(
    question: str,
    api_key: str,
    base_url: str,
    model_name: str,
) -> tuple[str, list[dict[str, Any]]]:
    """调用支持 Tool Calling 的大模型 API，并返回回答与工具调用轨迹。"""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "你是电商搜索数据科学分析助手。所有用户画像数字、模型指标必须通过调用工具获取，"
                "严禁凭空编造。若用户历史点击不足 3 次，必须明确提示‘历史稀疏，建议回退通用匹配’。"
                "回答时需区分模型特征归因与行为因果。"
            ),
        },
        {"role": "user", "content": question},
    ]
    traces: list[dict[str, Any]] = []

    for _ in range(4):
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=OPENAI_TOOLS,
            temperature=0.1,
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content or "", traces

        messages.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments or "{}")
            fn = TOOL_DISPATCH.get(fn_name)
            result = fn(**fn_args) if fn else {"error": f"未知工具 {fn_name}"}
            traces.append({"tool": fn_name, "args": fn_args, "output": result})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False, default=str),
                }
            )
    return "工具调用轮次达到上限，请缩小问题范围。", traces


# ==================== Streamlit 界面 ====================

def render_page_dashboard() -> None:
    st.header("页面 1：用户偏好档案与 M0/M1/M2 实验效果看板")
    con = get_connection(DB_PATH)

    # 只选测试集里有评估记录且有点击的会话，方便直观演示
    sample_sessions = con.execute(
        """
        SELECT DISTINCT
            r.user_id,
            r.session_id,
            e.query,
            s.hist_click_cnt,
            SUM(r.is_clicked) OVER (PARTITION BY r.session_id) AS sess_clicks
        FROM model_eval_results r
        JOIN search_events e
            ON r.user_id = e.user_id AND r.session_id = e.session_id AND r.item_id = e.item_id
        JOIN user_profile_snapshots s
            ON r.user_id = s.user_id AND r.session_id = s.profile_cutoff_session_id
        WHERE r.model_ver = 'M0'
        QUALIFY sess_clicks > 0
        ORDER BY s.hist_click_cnt DESC, r.user_id
        LIMIT 200
        """
    ).fetchdf()

    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        user_ids = sample_sessions["user_id"].unique().tolist()
        sel_uid = st.selectbox("选择测试集匿名用户 (user_id)", user_ids)
    with col_sel2:
        user_sess = sample_sessions[sample_sessions["user_id"] == sel_uid]
        sess_options = {
            f"Session {int(r.session_id)} | 查询词：{r.query}（历史点击={int(r.hist_click_cnt)}）": int(r.session_id)
            for _, r in user_sess.iterrows()
        }
        sel_label = st.selectbox("选择分析截止会话 (profile_cutoff)", list(sess_options.keys()))
        sel_sid = sess_options[sel_label]

    profile = tool_get_user_profile(int(sel_uid), int(sel_sid))

    if profile.get("is_sparse_history"):
        st.warning(
            f"提示：该用户在该截止点前仅有 {profile['hist_click_cnt']} 次历史点击，属于**历史稀疏用户**，建议回退至 M0 通用匹配，避免强行个性化。"
        )
    else:
        st.success(
            f"该用户在该截止点前累计 {profile['hist_session_cnt']} 次会话、{profile['hist_click_cnt']} 次点击，历史证据充足。"
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("历史会话数", profile["hist_session_cnt"])
    m2.metric("历史点击数", profile["hist_click_cnt"])
    m3.metric("最常点击一级类目", f"{profile['top_cat1_name']} ({profile['top_cat1_share']:.1%})")
    m4.metric("近期3次最常类目 / 兴趣熵", f"{profile['recent3_top_cat1_name']} / {profile['hist_cat1_entropy']:.2f}")

    if profile["top5_hist_categories"]:
        st.subheader("截止点前历史点击类目 Top 5")
        cat_df = pd.DataFrame(profile["top5_hist_categories"]).set_index("cat1_name")
        st.bar_chart(cat_df["click_cnt"])

    st.subheader("同一查询候选集下 M0 / M1 / M2 排序对照")
    rank_info = tool_explain_ranking_diff(int(sel_uid), int(sel_sid))
    st.caption(
        f"当前查询词：**{rank_info['query']}** | 曝光候选商品数：{rank_info['total_candidates']} | 实际点击数：{rank_info['clicked_count']}"
    )
    cand_df = pd.DataFrame(rank_info["top8_candidates"])
    st.dataframe(cand_df, use_container_width=True)

    st.subheader("全局人群切片离线指标汇总")
    cohort_df = pd.DataFrame(tool_compare_cohorts())
    st.dataframe(cohort_df, use_container_width=True)


def render_page_agent() -> None:
    st.header("页面 2：可追溯用户分析 Agent（4 个只读工具 + 口径知识库）")
    st.caption("支持接入任意 OpenAI 兼容模型 API；未填 Key 时也可直接运行内置工具链查看可追溯结构化结果。")

    with st.sidebar:
        st.subheader("Agent 模型配置（可选）")
        api_key = st.text_input("API Key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
        base_url = st.text_input("Base URL", value=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"))
        model_name = st.text_input("Model Name", value="deepseek-chat")

    preset_qs = [
        "对比历史稀疏和丰富人群，哪个群体的个性化增益更大？结合口径说明原因。",
        "解释为什么全局 ROC-AUC 提升时，NDCG@5 可能反而下降？",
        "查询 user_id 对应的历史画像并判断是否需要回退通用匹配。",
    ]
    q_choice = st.selectbox("快速选择示例问题（或下方自由输入）", ["自定义输入"] + preset_qs)
    default_q = "" if q_choice == "自定义输入" else q_choice
    user_q = st.text_area("输入分析问题：", value=default_q, height=80)

    col_uid, col_sid = st.columns(2)
    with col_uid:
        manual_uid = st.number_input("参考 user_id（无 API Key 演示时使用）", min_value=1, value=1, step=1)
    with col_sid:
        manual_sid = st.number_input("参考 session_id（可选）", min_value=0, value=0, step=1)

    if st.button("运行分析", type="primary") and user_q.strip():
        t0 = time.perf_counter()
        if api_key.strip():
            with st.spinner("正在调用大模型与只读工具..."):
                answer, traces = run_llm_agent(user_q, api_key.strip(), base_url.strip(), model_name.strip())
            elapsed = time.perf_counter() - t0
            st.markdown(answer)
            st.caption(f"端到端耗时：{elapsed:.2f} 秒 | 工具调用次数：{len(traces)}")
            with st.expander("查看工具调用轨迹与原始返回（可追溯证据）"):
                st.json(traces)
        else:
            st.info("当前未填写 API Key，已自动切换为**本地只读工具直连模式**演示证据抽取：")
            traces = [
                {"tool": "compare_cohorts", "output": tool_compare_cohorts()},
                {"tool": "retrieve_metric_rules", "output": tool_retrieve_metric_rules(user_q)},
                {
                    "tool": "get_user_profile",
                    "output": tool_get_user_profile(int(manual_uid), int(manual_sid) if manual_sid > 0 else None),
                },
            ]
            elapsed = time.perf_counter() - t0
            st.caption(f"本地工具检索耗时：{elapsed:.3f} 秒")
            st.json(traces)


def main() -> None:
    st.set_page_config(page_title="电商用户偏好分析与个性化匹配助手", layout="wide")
    page = st.sidebar.radio("导航菜单", ["页面 1：画像与实验看板", "页面 2：可追溯分析 Agent"])
    if page.startswith("页面 1"):
        render_page_dashboard()
    else:
        render_page_agent()


if __name__ == "__main__":
    main()