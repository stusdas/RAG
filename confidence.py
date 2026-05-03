#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import Dict, List
from config import settings
from retrieval_utils import detect_possible_conflict


def _is_official_source(doc: Dict) -> bool:
    source_file = str(doc.get("metadata", {}).get("source_file", ""))
    for kw in settings.official_source_keywords:
        if kw.lower() in source_file.lower():
            return True
    return False


def score_confidence(docs: List[Dict]) -> Dict:
    if not docs:
        return {
            "score": 0.0,
            "level": "无足够证据",
            "reason": "没有检索到可用证据",
        }

    score = 0.0
    reasons = []

    evidence_count = len(docs)
    if evidence_count >= 4:
        score += 2.0
        reasons.append("证据数量较充足")
    elif evidence_count >= 2:
        score += 1.2
        reasons.append("证据数量基本够用")
    else:
        score += 0.5
        reasons.append("证据数量偏少")

    top1 = float(docs[0].get("_rerank_score", 0.0))
    top2 = float(docs[1].get("_rerank_score", 0.0)) if len(docs) > 1 else 0.0
    score += max(0.0, min(2.0, top1))

    if top1 - top2 >= 0.5:
        score += 0.8
        reasons.append("Top1 证据优势明显")
    elif len(docs) > 1:
        score += 0.3
        reasons.append("Top1 与 Top2 接近")

    official_hits = sum(1 for d in docs[:3] if _is_official_source(d))
    if official_hits >= 2:
        score += 1.5
        reasons.append("命中高优先级官方文档")
    elif official_hits == 1:
        score += 0.8
        reasons.append("命中部分官方文档")

    has_conflict = detect_possible_conflict(docs)
    if has_conflict:
        score -= 1.2
        reasons.append("证据之间可能存在版本差异或冲突")

    score = round(max(0.0, min(5.0, score)), 4)

    if score >= 3.8:
        level = "高可信"
    elif score >= 2.2:
        level = "中可信"
    elif score > 0.0:
        level = "低可信"
    else:
        level = "无足够证据"

    return {
        "score": score,
        "level": level,
        "reason": "；".join(reasons),
        "conflict": has_conflict,
    }


def should_refuse(query_bundle: Dict, docs: List[Dict], confidence: Dict) -> Dict:
    if query_bundle.get("out_of_scope", False):
        return {
            "refuse": True,
            "message": "这个问题看起来超出了当前知识库范围，我没法基于现有校内资料给你可靠回答。",
        }

    if not docs:
        return {
            "refuse": True,
            "message": "我现在没找到足够可靠的校内文件支持这个答案。你可以查看相关资料，或联系教务处老师进一步确认。",
        }

    if confidence["level"] in {"低可信", "无足够证据"}:
        return {
            "refuse": True,
            "message": "我现在没找到足够可靠的校内文件支持这个答案。你可以先看下面这些相关资料，或者联系相关老师进一步确认。",
        }

    return {
        "refuse": False,
        "message": "",
    }
