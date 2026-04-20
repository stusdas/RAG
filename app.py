#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import streamlit as st
from knowledge_retrieval import AdvancedRAGPipeline
from retrieval_utils import format_citation

st.set_page_config(page_title="高校知识库问答系统", layout="wide")

@st.cache_resource
def get_pipeline():
    return AdvancedRAGPipeline()

pipeline = get_pipeline()

st.title("高校知识库问答系统")
st.caption("支持查询理解、混合检索、语义重排、可信度评分、拒答机制、多轮记忆")

if "last_result" not in st.session_state:
    st.session_state.last_result = None

tabs = st.tabs(["智能问答", "检索过程", "文档来源", "数据分析"])

with tabs[0]:
    query = st.text_area(
        "请输入你的问题",
        height=100,
        placeholder="例如：我挂科了会怎么样？那国奖还能申请吗？"
    )

    if st.button("开始问答", type="primary"):
        if not query.strip():
            st.warning("请先输入问题。")
        else:
            with st.spinner("正在分析问题、检索证据、生成回答..."):
                result = pipeline.ask(query)
                st.session_state.last_result = result

    result = st.session_state.last_result
    if result:
        st.subheader("回答")
        st.write(result["answer"])

        st.subheader("可信度")
        c = result["confidence"]
        st.info(f"等级：{c['level']} | score={c['score']} | 原因：{c['reason']}")

        st.subheader("查询理解")
        st.json(result["query_bundle"], expanded=False)

with tabs[1]:
    result = st.session_state.last_result
    if not result:
        st.info('先在"智能问答"页提一个问题。')
    else:
        st.subheader("检索链路可视化")
        st.write("原问题 → 查询理解 → 多查询召回 → RRF 融合 → Rerank → 最终证据")

        st.markdown("### 查询改写结果")
        st.json(result["query_bundle"], expanded=False)

        st.markdown("### 多路召回过程")
        for item in result["retrieval_debug"]:
            with st.expander(f"Query: {item['query']}"):
                st.write("Child Hits:", item["child_hits"])
                st.write("Summary Hits:", item["summary_hits"])
                st.write("BM25 Hits:", item["bm25_hits"])

with tabs[2]:
    result = st.session_state.last_result
    if not result:
        st.info('先在"智能问答"页提一个问题。')
    else:
        docs = result["docs"]
        if not docs:
            st.warning("当前没有证据。")
        else:
            for idx, doc in enumerate(docs, start=1):
                citation = format_citation(doc, idx)
                with st.expander(citation, expanded=(idx == 1)):
                    st.write(doc.get("page_content", ""))
                    st.caption(doc.get("metadata", {}))

with tabs[3]:
    result = st.session_state.last_result
    if not result:
        st.info('先在"智能问答"页提一个问题。')
    else:
        docs = result["docs"]
        confidence = result["confidence"]

        st.metric("证据条数", len(docs))
        st.metric("可信度等级", confidence["level"])
        st.metric("可信度分数", confidence["score"])

        source_counter = {}
        for doc in docs:
            source = doc.get("metadata", {}).get("source_file", "unknown")
            source_counter[source] = source_counter.get(source, 0) + 1

        st.markdown("### 文档命中统计")
        st.json(source_counter)

        st.markdown("### 会话主题")
        st.write(pipeline.memory.current_topic or "暂无")
