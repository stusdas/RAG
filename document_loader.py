#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders.text import TextLoader
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.document_loaders.unstructured import UnstructuredFileLoader


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".docx",
    ".md",
    ".html",
    ".htm",
    ".csv",
    ".xlsx",
    ".xls",
    ".pptx",
}


def _load_single_file(file_path: str) -> List[Document]:
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
        return loader.load()

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        return [Document(page_content=content, metadata={"source": file_path})]

    if ext == ".csv":
        loader = CSVLoader(file_path=file_path, encoding="utf-8")
        return loader.load()

    loader = UnstructuredFileLoader(file_path)
    return loader.load()


def load_documents_from_folder(folder_path: str) -> List[Document]:
    all_docs: List[Document] = []

    for root, _, files in os.walk(folder_path):
        for file_name in sorted(files):
            file_path = os.path.join(root, file_name)
            ext = os.path.splitext(file_name)[1].lower()

            if ext not in SUPPORTED_EXTENSIONS:
                continue

            try:
                docs = _load_single_file(file_path)
                rel_path = os.path.relpath(file_path, folder_path)

                for doc in docs:
                    doc.metadata = doc.metadata or {}
                    doc.metadata["source_file"] = file_name
                    doc.metadata["source_path"] = rel_path
                    doc.metadata["file_ext"] = ext
                    doc.metadata["abs_path"] = file_path

                    if "page" in doc.metadata:
                        doc.metadata["page_number"] = doc.metadata["page"]
                    elif "page_number" not in doc.metadata:
                        doc.metadata["page_number"] = None

                all_docs.extend(docs)
                print(f"[OK] loaded: {rel_path}")
            except Exception as e:
                print(f"[WARN] failed to load {file_path}: {e}")

    return all_docs
