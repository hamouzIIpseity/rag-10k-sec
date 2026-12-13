"""Pipeline complet : retrieval hybride -> routage -> génération sourcée."""

from dataclasses import replace

from rag10k.config import Settings, get_settings
from rag10k.generation.llm import call_cloud, call_local
from rag10k.routing.router import LOCAL_MODEL_NAME, estimate_cost, estimate_tokens, route_question

SYSTEM_PROMPT = """Tu es un assistant qui répond à des questions sur des \
rapports financiers (10-K) d'entreprises cotées, en te basant UNIQUEMENT sur \
le contexte fourni ci-dessous.

Règles strictes :
- Réponds uniquement à partir du contexte fourni, jamais de tes connaissances \
générales.
- Si le contexte ne contient pas l'information demandée, dis-le clairement \
plutôt que d'inventer une réponse.
- Cite systématiquement l'entreprise (ticker) et la section source de chaque \
information utilisée.
- Pour les chiffres financiers, sois précis et cite le chiffre exact tel \
qu'il apparaît dans le contexte."""


def build_context_block(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[Extrait {i} — {c['ticker']} / {c['section_title']}]\n{c['content']}"
        for i, c in enumerate(chunks, 1)
    )


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    return f"Contexte :\n{build_context_block(chunks)}\n\nQuestion : {question}"


class RAGPipeline:
    def __init__(self, settings: Settings | None = None, retriever=None):
        self.settings = settings or get_settings()
        if retriever is None:
            from rag10k.retrieval.hybrid import HybridRetriever

            retriever = HybridRetriever(self.settings)
        self.retriever = retriever

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        force_local: bool = False,
        rewrite: bool = True,
    ) -> dict:
        chunks = self.retriever.search(question, top_k=top_k, rewrite=rewrite)
        user_prompt = build_user_prompt(question, chunks)

        routing = route_question(question, force_local=force_local)
        if routing.is_cloud:
            answer, used_cloud = call_cloud(SYSTEM_PROMPT, user_prompt, settings=self.settings)
            if not used_cloud:  # repli sur le modèle local : gratuit, et affiché comme tel
                routing = replace(routing, is_cloud=False, model_name=LOCAL_MODEL_NAME)
        else:
            answer = call_local(SYSTEM_PROMPT, user_prompt, settings=self.settings)

        cost = estimate_cost(
            routing.is_cloud,
            estimate_tokens(SYSTEM_PROMPT + user_prompt),
            estimate_tokens(answer),
        )
        return {
            "question": question,
            "answer": answer,
            "contexts": [c["content"] for c in chunks],
            "rewritten_query": self.retriever.last_rewritten_query,
            "sources": [
                {
                    "ticker": c["ticker"],
                    "section": c["section_title"],
                    "type": c["type"],
                    "chunk_id": c["chunk_id"],
                    "score": c.get("rerank_score"),
                }
                for c in chunks
            ],
            "routing": {
                "complexity": routing.complexity,
                "model_name": routing.model_name,
                "is_cloud": routing.is_cloud,
                "reasoning": routing.reasoning,
                "method": routing.method,
                "estimated_cost_usd": cost,
            },
        }
