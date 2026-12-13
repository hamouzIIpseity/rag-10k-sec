"""Retrieval hybride : dense (Qdrant) + BM25, fusion RRF, puis reranking.

Étapes pour une question :
1. Si une seule entreprise est citée, on filtre sur son ticker.
2. Option : le LLM local reformule la question en mots-clés de 10-K.
3. Pour la question (et sa reformulation) : recherche dense + recherche BM25.
4. Fusion des listes par RRF.
5. Un cross-encoder reclasse les candidats par rapport à la question d'origine.

Une question qui cite plusieurs entreprises est traitée entreprise par
entreprise, avec un nombre minimal de chunks garanti pour chacune.
"""

import re
from dataclasses import dataclass

from rag10k.companies import CompanyAliases
from rag10k.config import Settings, get_settings
from rag10k.generation.llm import ollama_chat
from rag10k.retrieval.fusion import reciprocal_rank_fusion
from rag10k.retrieval.lexical import BM25Index
from rag10k.store import load_chunks

REWRITE_PROMPT = """Transforme la question en une liste de mots-clés de \
recherche pour retrouver un passage dans un rapport financier 10-K (SEC). \
Ajoute des synonymes et le vocabulaire comptable précis probable (ex: \
"total", "fiscal year", noms de postes comptables). Réponds UNIQUEMENT avec \
les mots-clés séparés par des espaces, rien d'autre.

Question : What was Apple's net sales in 2024?
Mots-clés : Apple total net sales fiscal year 2024 revenue products services

Question : How much did NVIDIA spend on research and development?
Mots-clés : NVIDIA research development expenses R&D spending fiscal year total operating expenses

Question : What are Tesla's main risks?
Mots-clés : Tesla risk factors business risks competition regulatory

Question : {question}
Mots-clés :"""


@dataclass(frozen=True)
class RetrievalConfig:
    """Les étages du retrieval, activables un par un (sert à l'ablation)."""

    dense: bool = True
    bm25: bool = True
    company_filter: bool = True
    rerank: bool = True
    rewrite: bool = True


def parse_rewrite(raw: str, query: str) -> str:
    """Sortie du LLM -> mots-clés (on retire les guillemets et "Mots-clés :")."""
    rewritten = raw.strip().strip('"')
    rewritten = re.sub(r"^mots-clés\s*:\s*", "", rewritten, flags=re.IGNORECASE)
    return rewritten or query


class HybridRetriever:
    def __init__(self, settings: Settings | None = None):
        from qdrant_client import QdrantClient
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.settings = settings or get_settings()
        print("Chargement des modèles (embeddings + reranker)...")
        self.embedding_model = SentenceTransformer(self.settings.embedding_model)
        self.reranker = CrossEncoder(self.settings.reranker_model)
        self.qdrant = QdrantClient(url=self.settings.qdrant_url)

        print("Chargement des chunks et construction de l'index BM25...")
        self.bm25 = BM25Index(load_chunks(self.settings.chunks_path))
        self.companies = CompanyAliases(self.settings.aliases_path)
        self.rewrite_prompt = REWRITE_PROMPT
        self.parse_rewrite = parse_rewrite
        self.last_rewritten_query: str | None = None

    @property
    def chunks(self) -> list[dict]:
        return self.bm25.chunks

    def add_chunks(self, new_chunks: list[dict]) -> None:
        """Rend des chunks fraîchement indexés visibles à BM25 sans redémarrer."""
        self.bm25.add(new_chunks)

    def dense_search(self, query: str, top_k: int, ticker: str | None = None) -> list[str]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        vector = self.embedding_model.encode(
            self.settings.embedding_query_prefix + query, normalize_embeddings=True
        )
        query_filter = None
        if ticker:
            query_filter = Filter(
                must=[FieldCondition(key="ticker", match=MatchValue(value=ticker))]
            )
        response = self.qdrant.query_points(
            collection_name=self.settings.qdrant_collection,
            query=vector.tolist(),
            query_filter=query_filter,
            limit=top_k,
        )
        return [point.payload["chunk_id"] for point in response.points]

    def rerank(self, query: str, candidate_ids: list[str], top_k: int) -> list[dict]:
        """Le cross-encoder lit la paire (question, chunk) ensemble : plus lent que
        les embeddings mais plus précis, donc réservé à la short-list."""
        by_id = self.bm25.by_id
        candidates = [by_id[cid] for cid in candidate_ids if cid in by_id]
        if not candidates:
            return []
        scores = self.reranker.predict([[query, c["content"]] for c in candidates])
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)
        return [{**chunk, "rerank_score": float(score)} for chunk, score in ranked[:top_k]]

    def rewrite_query(self, query: str) -> str:
        """Reformulation en mots-clés par le LLM local. En cas d'échec, la
        question d'origine est gardée : le retrieval ne doit pas planter."""
        try:
            return self.llm_rewrite(query)
        except Exception:
            return query

    def llm_rewrite(self, query: str) -> str:
        """L'appel au LLM lui-même ; lève une exception si Ollama ne répond pas."""
        return self.parse_rewrite(self.llm_rewrite_raw(query), query)

    def llm_rewrite_raw(self, query: str) -> str:
        return ollama_chat(
            [{"role": "user", "content": self.rewrite_prompt.format(question=query)}],
            options={"temperature": 0},
            settings=self.settings,
        )

    def search(self, query: str, top_k: int | None = None, rewrite: bool = True) -> list[dict]:
        top_k = top_k or self.settings.top_k
        self.last_rewritten_query = None
        config = RetrievalConfig(rewrite=rewrite)
        tickers = self.companies.mentioned(query)
        if len(tickers) >= 2:
            per_company = max(2, top_k // len(tickers))
            results = []
            for ticker in sorted(tickers):
                results += self._top(self.rank(query, config, ticker), per_company)
            return results
        return self._top(self.rank(query, config, next(iter(tickers), None)), top_k)

    def _top(self, ranked: list[tuple[str, float | None]], top_k: int) -> list[dict]:
        by_id = self.bm25.by_id
        return [{**by_id[cid], "rerank_score": score} for cid, score in ranked[:top_k]]

    def rank(
        self, query: str, config: RetrievalConfig, ticker: str | None = None
    ) -> list[tuple[str, float | None]]:
        """Tous les candidats, classés : [(chunk_id, score du reranker ou None)].

        `ticker` n'est utilisé que si `config.company_filter` est vrai.
        """
        ticker = ticker if config.company_filter else None
        queries = [query]
        if config.rewrite:
            rewritten = self.rewrite_query(query)
            if rewritten.lower() != query.lower():
                queries.append(rewritten)
                self.last_rewritten_query = rewritten

        ranked_lists = []
        for q in queries:
            if config.dense:
                ranked_lists.append(self.dense_search(q, self.settings.dense_top_k, ticker))
            if config.bm25:
                ranked_lists.append(self.bm25.search(q, self.settings.bm25_top_k, ticker))
        fused = reciprocal_rank_fusion(ranked_lists, k=self.settings.rrf_k)
        if not config.rerank:
            return [(cid, None) for cid in fused if cid in self.bm25.by_id]
        return [(c["chunk_id"], c["rerank_score"]) for c in self.rerank(query, fused, len(fused))]
