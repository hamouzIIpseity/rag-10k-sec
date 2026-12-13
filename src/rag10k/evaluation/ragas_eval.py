"""Évaluation Ragas du pipeline, avec Llama 3 local comme juge.

- faithfulness, answer_relevancy : pas besoin de réponse de référence ;
- context_precision, context_recall : besoin d'une réponse de référence.

Limite connue : un juge 8B local détecte mal les hallucinations chiffrées
(docs/JOURNAL.md, itération 7). Le jeu de questions ci-dessous est un point
de départ ; un vrai jeu d'évaluation vérifié est prévu dans une phase suivante.
"""

import warnings

from rag10k.config import Settings, get_settings

EVAL_SET = [
    {
        "question": "What was Apple's total net sales in 2024?",
        "reference": "Apple's total net sales in fiscal year 2024 were $391,035 million.",
    },
    {
        "question": "How much did NVIDIA spend on research and development?",
        "reference": (
            "NVIDIA has invested over $76.7 billion in research and development since its "
            "inception."
        ),
    },
    {
        "question": "What are the main risk factors for Tesla?",
        "reference": (
            "Tesla's primary risk factors span several operational, strategic, and financial "
            "categories: 1) Production and scaling complexities, particularly with new "
            "manufacturing technologies and factories. 2) Execution and development delays "
            "regarding highly anticipated AI products, autonomous vehicles (Robotaxi), and "
            "software features. 3) Supply chain and component constraints, along with exposure "
            "to shifting global trade policies and tariffs. 4) Market demand volatility and "
            "intense competition within both the automotive and energy storage sectors. "
            "5) Evolving legal and regulatory challenges surrounding vehicle safety, data "
            "governance, and autonomous driving compliance."
        ),
    },
]


def ragas_scores(rows: list[dict], metric_names: list[str], settings: Settings | None = None):
    """Note des lignes {user_input, response, retrieved_contexts[, reference]}.

    Retourne un DataFrame pandas : une ligne par question, une colonne par métrique.
    """
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_ollama import ChatOllama
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas import metrics

        selected = [getattr(metrics, name) for name in metric_names]

    settings = settings or get_settings()
    judge = LangchainLLMWrapper(
        ChatOllama(model=settings.ollama_model, base_url=settings.ollama_host)
    )
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=settings.embedding_model)
    )
    result = evaluate(
        EvaluationDataset.from_list(rows), metrics=selected, llm=judge, embeddings=embeddings
    )
    return result.to_pandas()


def main() -> None:
    from rag10k.generation.pipeline import RAGPipeline

    pipeline = RAGPipeline()
    rows = []
    for item in EVAL_SET:
        print(f"Question : {item['question']}")
        result = pipeline.answer(item["question"])
        row = {
            "user_input": item["question"],
            "response": result["answer"],
            "retrieved_contexts": result["contexts"],
        }
        if item["reference"]:
            row["reference"] = item["reference"]
        rows.append(row)

    print("\nfaithfulness + answer_relevancy (toutes les questions) :")
    df = ragas_scores(rows, ["faithfulness", "answer_relevancy"])
    print(df[["user_input", "faithfulness", "answer_relevancy"]].to_string(index=False))

    with_reference = [r for r in rows if "reference" in r]
    if with_reference:
        print("\ncontext_precision + context_recall (questions avec référence) :")
        df = ragas_scores(with_reference, ["context_precision", "context_recall"])
        print(df[["user_input", "context_precision", "context_recall"]].to_string(index=False))
