"""EV Knowledge Base loader and TF-IDF + cosine similarity retrieval engine."""

import json
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import Config


class KnowledgeBaseRetriever:
    """Retrieves relevant EV charging SOP articles using TF-IDF and cosine similarity."""

    def __init__(self, kb_path: Optional[str] = None) -> None:
        self.kb_path = kb_path or Config.KB_PATH
        self.articles: List[Dict[str, Any]] = []
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.tfidf_matrix = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        """Load JSON knowledge base and fit TF-IDF vectorizer over article corpus."""
        with open(self.kb_path, mode="r", encoding="utf-8") as f:
            self.articles = json.load(f)

        corpus = []
        for art in self.articles:
            keywords = " ".join(art.get("keywords", []))
            steps = " ".join(art.get("steps", []))
            doc = (
                f"{art.get('title', '')} {art.get('category', '')} "
                f"{keywords} {art.get('summary', '')} {steps}"
            )
            corpus.append(doc)

        if corpus:
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Return top_k knowledge base articles ranked by cosine similarity."""
        if not self.articles or self.tfidf_matrix is None or not query_text.strip():
            return []

        query_vec = self.vectorizer.transform([query_text.strip()])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        ranked_indices = similarities.argsort()[::-1][:top_k]
        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            score = float(similarities[idx])
            score = max(0.0, min(1.0, score))
            if score <= 0.0:
                continue
            art = self.articles[int(idx)]
            results.append(
                {
                    "id": art["id"],
                    "title": art["title"],
                    "source_ref": art["source_ref"],
                    "category": art["category"],
                    "similarity": round(score, 4),
                    "summary": art["summary"],
                    "steps": art.get("steps", []),
                }
            )
        return results
