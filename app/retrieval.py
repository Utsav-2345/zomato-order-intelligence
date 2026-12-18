import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from src.paths import DATA

STORE = Path("chroma_store")
SEARCH_METHODS = ("TF-IDF cosine", "BM25", "Hybrid RRF", "Re-ranked fallback")


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def split_text(text, size=300, separators=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    for sep in separators:
        position = text.rfind(sep, 0, size)
        if position > 0:
            cut = position + len(sep)
            return [text[:cut], *split_text(text[cut:], size, separators)]
    return [text[:size], *split_text(text[size:], size, separators)]


class PolicyIndex:
    def __init__(self, build=False, store=STORE):
        records = json.loads((DATA / "help_center.json").read_text(encoding="utf-8"))
        self.documents = {row["doc_id"]: row["text"] for row in records}
        self.ids = list(self.documents)
        self.indexed = [f"{doc}: {self.documents[doc]}" for doc in self.ids]
        fingerprint = hashlib.sha256(json.dumps(self.indexed).encode()).hexdigest()[:12]
        name = "policies_tfidf_v1_" + fingerprint
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, stop_words="english",
                                          ngram_range=(1, 2), sublinear_tf=True, norm="l2", dtype=np.float64)
        vectors = self.vectorizer.fit_transform(self.indexed).toarray()
        self.dimension = len(self.vectorizer.vocabulary_)
        assert vectors.shape == (len(records), self.dimension)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6, rtol=0)
        self.bm25 = BM25Okapi([tokenize(document) for document in self.indexed])
        if not build and not (store / "chroma.sqlite3").is_file():
            raise FileNotFoundError("Rebuild the local policy store using partD_build_index.py")
        self.client = chromadb.PersistentClient(path=str(store), settings=Settings(anonymized_telemetry=False))
        if build:
            self.collection = self.client.get_or_create_collection(
                name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
            self.collection.upsert(ids=self.ids, documents=self.indexed, embeddings=vectors.tolist(),
                                   metadatas=[{"category": doc.split("-")[1]} for doc in self.ids])
        else:
            self.collection = self.client.get_collection(name, embedding_function=None)
        assert self.collection.count() == len(records), "Unexpected policy count"

    def dense(self, question, limit=10, category=None):
        vector = self.vectorizer.transform([question]).toarray()
        assert vector.shape[1] == self.dimension
        if not vector.any():
            return []
        np.testing.assert_allclose(np.linalg.norm(vector, axis=1), 1, atol=1e-6, rtol=0)
        query = {"where": {"category": category}} if category else {}
        count = sum(doc.split("-")[1] == category for doc in self.ids) if category else len(self.ids)
        if not count:
            return []
        results = self.collection.query(query_embeddings=vector.tolist(), n_results=count,
                                        include=["distances"], **query)
        scores = [(doc, 1 - distance) for doc, distance in zip(results["ids"][0], results["distances"][0])]
        return sorted(scores, key=lambda item: (-round(item[1], 7), item[0]))[:limit]

    def keyword(self, question, limit=10):
        scores = self.bm25.get_scores(tokenize(question))
        match = [(doc, score) for doc, score in zip(self.ids, scores) if score > 0]
        return sorted(match, key=lambda item: (-item[1], item[0]))[:limit]

    def rankings(self, question):
        dense = self.dense(question)
        keyword = self.keyword(question)
        fused = defaultdict(float)
        for ranking in (dense, keyword):
            for rank, (doc, _) in enumerate(ranking, 1):
                fused[doc] += 1 / (60 + rank)
        hybrid = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:10]
        return dict(zip(SEARCH_METHODS, (dense, keyword, hybrid, hybrid)))
