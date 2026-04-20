#!/usr/bin/env python
# -*- coding: utf-8 -*-

import streamlit as st
from knowledge_retrieval import AdvancedRAGPipeline
from retrieval_utils import format_citation

st.set_page_config(page_title="DocumentQA RAG", layout="wide")

@st.cache_resource
def get_pipeline():
    return AdvancedRAGPipeline()

pipeline = get_pipeline()

st.title("高校知识库问答系统")
st.caption("支持 Query Rewrite / Hybrid Retrieval / Rerank / Citation")

with st.sidebar:
    st.header("使用说明")
    st.write("1. 先执行 knowledge_building.py 建库")
    st.write("2. 在主页面输入问题")
    st.write("3. 查看回答、可信度、证据来源和改写查询")
    st.divider()
    st.write("适合演示的题目：")
    st.write("- 国奖申请条件是什么")
    st.write("- 补考失败后怎么办")
    st.write("- 转专业有哪些要求")

query = st.text_area("请输入你的问题", height=100, placeholder="比如：挂科以后还可以评奖吗？")

if st.button("开始问答", type="primary"):
    if not query.strip():
        st.warning("先输入问题。")
    else:
        with st.spinner("正在检索和生成答案..."):
            result = pipeline.answer(query, stream=False)

        answer = result["answer"]
        docs = result["docs"]
        confidence = result["confidence"]
        query_bundle = result["query_bundle"]

        st.subheader("回答")
        st.write(answer)

        st.subheader("可信度")
        st.info(f"等级：{confidence['level']} | score={confidence['score']} | 原因：{confidence['reason']}")

        st.subheader("查询改写")
        st.json(query_bundle, expanded=False)

        st.subheader("证据来源")
        if not docs:
            st.warning("没有检索到证据。")
        else:
            for idx, doc in enumerate(docs, start=1):
                citation = format_citation(doc, idx)
                with st.expander(citation, expanded=(idx == 1)):
                    st.write(doc.get("page_content", ""))
                    st.caption(doc.get("metadata", {}))
