#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import streamlit as st
from knowledge_retrieval import AdvancedRAGPipeline
from retrieval_utils import format_citation

st.set_page_config(page_title="校知答 - 高校校务 RAG 问答系统", layout="wide")

# =========================
# 基础工具函数
# =========================
def render_badge(label: str, value: str, color: str = "#2563eb"):
    st.markdown(
        f"""
        <div style="
            display:inline-block;
            padding:8px 14px;
            border-radius:999px;
            background:{color};
            color:white;
            font-weight:600;
            font-size:14px;
            margin:4px 0;
        ">
            {label}: {value}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_card(title: str, value: str, subtext: str = "", color: str = "#f8fafc", border: str = "#e2e8f0"):
    st.markdown(
        f"""
        <div style="
            border:1px solid {border};
            background:{color};
            border-radius:16px;
            padding:16px 18px;
            min-height:110px;
            box-shadow:0 1px 3px rgba(0,0,0,0.05);
        ">
            <div style="font-size:14px;color:#475569;margin-bottom:8px;">{title}</div>
            <div style="font-size:26px;font-weight:700;color:#0f172a;">{value}</div>
            <div style="font-size:13px;color:#64748b;margin-top:8px;">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def confidence_color(level: str) -> str:
    if level == "高可信":
        return "#16a34a"
    if level == "中可信":
        return "#f59e0b"
    if level == "低可信":
        return "#ef4444"
    return "#64748b"


def render_confidence_bar(score: float, max_score: float = 5.0):
    ratio = 0 if max_score <= 0 else max(0.0, min(1.0, score / max_score))
    st.markdown(
        f"""
        <div style="margin:8px 0 16px 0;">
            <div style="width:100%;height:14px;background:#e5e7eb;border-radius:999px;overflow:hidden;">
                <div style="width:{ratio*100:.1f}%;height:14px;background:linear-gradient(90deg,#22c55e,#3b82f6);"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_json_if_exists(path: str):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def render_metric_chart(title: str, data_dict: dict, y_title: str = "值"):
    if not data_dict:
        st.info(f"{title} 暂无数据")
        return

    values = [{"name": k, "value": v} for k, v in data_dict.items()]
    spec = {
        "mark": {"type": "bar", "cornerRadiusTopLeft": 6, "cornerRadiusTopRight": 6},
        "encoding": {
            "x": {"field": "name", "type": "nominal", "title": ""},
            "y": {"field": "value", "type": "quantitative", "title": y_title},
            "tooltip": [
                {"field": "name", "type": "nominal", "title": "方法"},
                {"field": "value", "type": "quantitative", "title": y_title},
            ],
        },
        "height": 320,
        "data": {"values": values},
    }
    st.markdown(f"### {title}")
    st.vega_lite_chart(spec, use_container_width=True)


def render_answer_area(result: dict):
    refused = result.get("refused", False)
    confidence = result.get("confidence", {})
    answer = result.get("answer", "")
    docs = result.get("docs", [])

    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        if refused:
            render_status_card(
                "当前决策",
                "已触发拒答",
                "系统判断当前证据不足或问题超出知识库范围，因此没有强行生成答案。",
                color="#fff7ed",
                border="#fdba74",
            )
        else:
            render_status_card(
                "当前决策",
                "正常回答",
                "系统基于证据完成回答，并附带引用与可信度说明。",
                color="#eff6ff",
                border="#93c5fd",
            )

    with col2:
        if refused:
            render_status_card(
                "可信度展示",
                "拒答优先",
                "拒答时不再把高/中/低可信作为主结论展示，避免误导评委。",
                color="#fef2f2",
                border="#fca5a5",
            )
        else:
            render_status_card(
                "可信度等级",
                confidence.get("level", "未知"),
                confidence.get("reason", ""),
                color="#f8fafc",
                border="#cbd5e1",
            )

    with col3:
        render_status_card(
            "证据条数",
            str(len(docs)),
            "最终进入回答阶段的证据数量",
            color="#f8fafc",
            border="#cbd5e1",
        )

    st.markdown("## 回答")
    if refused:
        st.error(answer)
    else:
        st.success(answer)

    if not refused:
        st.markdown("## 可信度")
        level = confidence.get("level", "未知")
        score = float(confidence.get("score", 0.0))
        render_badge("等级", level, confidence_color(level))
        st.write(f"**score** = {score}  \n**原因**：{confidence.get('reason', '')}")
        render_confidence_bar(score)


def render_rewrite_compare(original_query: str, query_bundle: dict):
    rewritten_queries = query_bundle.get("rewritten_queries", [])
    intent = query_bundle.get("intent", "")
    topic = query_bundle.get("topic", "")
    filters = query_bundle.get("filters", {})
    keywords = query_bundle.get("keywords", [])

    st.markdown("## 查询改写前后对比")
    left, right = st.columns(2)

    with left:
        st.markdown("### 原始问题")
        st.code(original_query, language=None)

    with right:
        st.markdown("### 改写后用于检索的问题")
        for idx, q in enumerate(rewritten_queries, start=1):
            st.markdown(f"**{idx}.** {q}")

    st.markdown("### 查询理解结果")
    c1, c2, c3 = st.columns(3)
    with c1:
        render_badge("Intent", intent or "未识别", "#7c3aed")
    with c2:
        render_badge("Topic", topic or "未识别", "#0f766e")
    with c3:
        render_badge("关键词数", str(len(keywords)), "#2563eb")

    with st.expander("展开查看结构化查询理解 JSON", expanded=False):
        st.json(query_bundle)


def render_retrieval_hits(result: dict):
    docs = result.get("docs", [])
    retrieval_debug = result.get("retrieval_debug", [])

    st.markdown("## 最终命中文档")
    if not docs:
        st.warning("当前没有检索到最终证据。")
    else:
        for idx, doc in enumerate(docs, start=1):
            citation = format_citation(doc, idx)
            metadata = doc.get("metadata", {})
            rerank_score = doc.get("_rerank_score", None)
            vector_score = doc.get("_vector_score", None)

            with st.expander(f"{citation}", expanded=(idx == 1)):
                col1, col2 = st.columns([3, 2])

                with col1:
                    st.write(doc.get("page_content", ""))

                with col2:
                    st.markdown("**证据信息**")
                    st.write(f"文件名：{metadata.get('source_file', 'unknown')}")
                    st.write(f"路径：{metadata.get('source_path', 'unknown')}")
                    st.write(f"页码：{metadata.get('page_number', 'None')}")
                    if rerank_score is not None:
                        st.write(f"Rerank Score：{rerank_score}")
                    if vector_score is not None:
                        st.write(f"Vector Score：{vector_score}")

    st.markdown("## 检索链路可视化")
    st.write("原问题 → 查询理解 → 多查询召回 → RRF 融合 → Rerank → 最终证据")

    for item in retrieval_debug:
        with st.expander(f"检索 Query：{item['query']}", expanded=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Child Hits**")
                st.write(item.get("child_hits", []))
            with c2:
                st.markdown("**Summary Hits**")
                st.write(item.get("summary_hits", []))
            with c3:
                st.markdown("**BM25 Hits**")
                st.write(item.get("bm25_hits", []))


def render_memory_case(pipeline: AdvancedRAGPipeline):
    st.markdown("## 多轮记忆与主题继承")

    c1, c2 = st.columns(2)
    with c1:
        render_status_card(
            "当前主题",
            pipeline.memory.current_topic or "暂无",
            "系统会尽量继承最近对话主题，用于理解“那申请时间呢”这类追问。",
            color="#f8fafc",
            border="#cbd5e1",
        )
    with c2:
        render_status_card(
            "当前意图",
            pipeline.memory.current_intent or "暂无",
            "系统会记录当前问题类型，辅助下一轮检索。",
            color="#f8fafc",
            border="#cbd5e1",
        )

    st.markdown("### 最近对话记忆")
    if not pipeline.memory.turns:
        st.info("当前还没有多轮对话记录。建议连续问两到三轮问题。")
    else:
        for i, turn in enumerate(pipeline.memory.turns[-5:], start=1):
            with st.expander(f"第 {i} 轮：{turn.user_query[:30]}"):
                st.write(f"**用户问题**：{turn.user_query}")
                st.write(f"**系统回答**：{turn.answer}")
                st.write(f"**主题**：{turn.topic}")
                st.write(f"**意图**：{turn.intent}")

    st.markdown("### 推荐演示案例")
    st.info(
        "你可以现场连续提问：\n\n"
        "1. 国奖申请需要满足什么条件？\n"
        "2. 那申请时间呢？\n"
        "3. 挂科会影响这个吗？\n\n"
        "这样最能展示多轮主题继承。"
    )


def render_experiment_results():
    st.markdown("## 对照实验结果图")

    eval_result = load_json_if_exists("evaluation_result.json")
    ablation_result = load_json_if_exists("ablation_results.json")

    if not eval_result and not ablation_result:
        st.warning("当前没有检测到 evaluation_result.json 或 ablation_results.json，先跑评测后这里会自动展示图表。")
        st.code(
            "python evaluation.py --eval_file sample_eval.json",
            language="bash"
        )
        return

    if eval_result:
        st.markdown("### 当前评测结果")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Retrieval Hit Rate", eval_result.get("retrieval_hit_rate", 0))
        with c2:
            st.metric("High Confidence Rate", eval_result.get("high_confidence_rate", 0))
        with c3:
            st.metric("Refusal Rate", eval_result.get("refusal_rate", 0))

    if ablation_result:
        st.markdown("### 消融实验对比")
        metrics = ablation_result.get("metrics", {})
        for metric_name, metric_values in metrics.items():
            render_metric_chart(metric_name, metric_values, metric_name)

        with st.expander("展开查看完整消融实验 JSON", expanded=False):
            st.json(ablation_result)


# =========================
# 初始化
# =========================
@st.cache_resource
def get_pipeline():
    return AdvancedRAGPipeline()

pipeline = get_pipeline()

if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""

# =========================
# 页面标题
# =========================
st.title("校知答")
st.caption("基于多路检索与证据约束的高校校务 RAG 问答系统")
st.markdown("""
<div style="background-color: #f0f7ff; padding: 15px; border-radius: 10px; border-left: 5px solid #2563eb; margin-bottom: 20px;">
    <strong>系统特性：</strong>
    <span style="margin-left: 10px;">🔍 <strong>多路检索：</strong> 结合向量、BM25与摘要召回</span>
    <span style="margin-left: 10px;">🛡️ <strong>证据约束：</strong> 自动评分、冲突检测与拒答机制</span>
    <span style="margin-left: 10px;">🧠 <strong>校务大脑：</strong> 深度理解高校场景意图</span>
</div>
""", unsafe_allow_html=True)

# =========================
# 侧边栏
# =========================
with st.sidebar:
    st.header("演示建议")
    st.write("优先演示这 6 个点：")
    st.write("1. 查询改写前后")
    st.write("2. 检索命中文档")
    st.write("3. 可信度等级")
    st.write("4. 拒答案例")
    st.write("5. 多轮记忆")
    st.write("6. 对照实验结果图")

    st.divider()
    st.subheader("推荐问题")
    samples = [
        "国奖申请需要满足什么条件？",
        "那申请时间呢？",
        "挂科会影响这个吗？",
        "你能不能跟我说说你是干嘛的？",
    ]
    for s in samples:
        if st.button(s, key=f"sample_{s}"):
            st.session_state.last_query = s

# =========================
# 主输入区
# =========================
query = st.text_area(
    "请输入你的问题",
    value=st.session_state.last_query,
    height=100,
    placeholder="例如：我挂科了会怎么样？那国奖还能申请吗？"
)

if st.button("开始问答", type="primary"):
    if not query.strip():
        st.warning("请先输入问题。")
    else:
        with st.status("校知答正在思考...", expanded=True) as status:
            # 用于保存最终结果
            final_data = None
            
            for step in pipeline.ask_stream(query):
                event = step["event"]
                msg = step.get("message", "")
                
                if event == "rewrite_start":
                    st.write(f"🔍 {msg}")
                elif event == "rewrite_done":
                    st.write("✅ 查询意图理解完成")
                elif event == "retrieval_start":
                    st.write(f"🚀 {msg}")
                elif event == "retrieval_step":
                    # 可以在这里输出具体的召回动作，但为了界面整洁，我们只写一行
                    pass
                elif event == "retrieval_done":
                    st.write(f"📂 多路召回与重排完成，获取到 {len(step.get('docs', []))} 条核心证据")
                elif event == "confidence_start":
                    st.write(f"🛡️ {msg}")
                elif event == "confidence_done":
                    conf = step["confidence"]
                    st.write(f"📊 证据校验完成：可信度 [{conf['level']}] (得分: {conf['score']})")
                elif event == "answer_start":
                    st.write(f"✍️ {msg}")
                elif event == "final_result":
                    final_data = step["data"]
            
            if final_data:
                st.session_state.last_result = final_data
                st.session_state.last_query = query
                status.update(label="分析处理完成！", state="complete", expanded=False)
            else:
                status.update(label="处理过程出错", state="error")

result = st.session_state.last_result

tabs = st.tabs(["智能问答", "改写对比", "检索命中", "多轮记忆", "实验结果"])

with tabs[0]:
    if not result:
        st.info("先输入一个问题开始演示。")
    else:
        render_answer_area(result)

with tabs[1]:
    if not result:
        st.info("先输入一个问题开始演示。")
    else:
        render_rewrite_compare(st.session_state.last_query, result.get("query_bundle", {}))

with tabs[2]:
    if not result:
        st.info("先输入一个问题开始演示。")
    else:
        render_retrieval_hits(result)

with tabs[3]:
    render_memory_case(pipeline)

with tabs[4]:
    render_experiment_results()