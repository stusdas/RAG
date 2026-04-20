#!/usr/bin/env python
# -*- coding: utf-8 -*-

from fastapi import FastAPI
from pydantic import BaseModel
from knowledge_retrieval import AdvancedRAGPipeline

app = FastAPI(title="DocumentQA RAG API", version="1.0.0")
pipeline = AdvancedRAGPipeline()


class QueryRequest(BaseModel):
    query: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: QueryRequest):
    result = pipeline.answer(req.query, stream=False)
    return result
