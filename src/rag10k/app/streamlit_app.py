"""Interface Streamlit : chat sur les 10-K indexés.

La barre latérale montre les coulisses de la dernière question : modèle choisi
par le routeur, coût estimé, sources, reformulation, évaluation Ragas à la
demande. Lancement : `uv run rag10k app`.
"""

import os
import time

import streamlit as st

from rag10k.config import get_settings


def _load_openai_key_from_streamlit_secrets() -> None:
    """La clé OpenAI se met dans `.env`. `.streamlit/secrets.toml` reste accepté.

    `st.secrets` lève une erreur s'il n'y a aucun fichier de secrets : on l'ignore.
    """
    if os.environ.get("OPENAI_API_KEY"):
        return
    try:
        key = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        key = None
    if key:
        os.environ["OPENAI_API_KEY"] = key
        get_settings.cache_clear()


st.set_page_config(page_title="RAG 10-K", page_icon="📊", layout="wide")
_load_openai_key_from_streamlit_secrets()


@st.cache_resource(show_spinner="Chargement du pipeline RAG (modèles, index)...")
def load_pipeline():
    """Chargé une seule fois par processus : modèles et index BM25 restent en mémoire."""
    from rag10k.generation.pipeline import RAGPipeline

    return RAGPipeline()


def run_quick_ragas_eval(question: str, answer: str, contexts: list[str]) -> dict:
    """faithfulness + answer_relevancy sur la dernière réponse (quelques secondes)."""
    from rag10k.evaluation.ragas_eval import ragas_scores

    df = ragas_scores(
        [{"user_input": question, "response": answer, "retrieved_contexts": contexts}],
        ["faithfulness", "answer_relevancy"],
    )
    return {
        "faithfulness": float(df["faithfulness"].iloc[0]),
        "answer_relevancy": float(df["answer_relevancy"].iloc[0]),
    }


for key, default in {
    "messages": [],
    "last_routing": None,
    "last_sources": None,
    "last_ragas": None,
    "last_rewritten_query": None,
    "last_qa_for_eval": None,
}.items():
    st.session_state.setdefault(key, default)

pipeline = load_pipeline()
settings = get_settings()

# ============================== BARRE LATÉRALE ==============================
with st.sidebar:
    st.markdown("## 🎛️ Panneau de contrôle")

    with st.container(border=True):
        st.markdown("**⚙️ Paramètres de recherche**")
        col_a, col_b = st.columns(2)
        with col_a:
            force_local = st.toggle(
                "💻 Local only",
                value=False,
                help="Envoie toutes les questions à Llama 3 local, même les complexes.",
            )
        with col_b:
            use_query_rewriting = st.toggle(
                "✏️ Reformulation",
                value=True,
                help="Ajoute du vocabulaire financier probable à la question avant la recherche.",
            )
        if force_local:
            st.caption("💻 Mode forcé : tout tourne en local, gratuit.")
        else:
            st.caption("🔀 Auto : simple → local, complexe → cloud.")
        if not settings.openai_api_key and not force_local:
            st.warning(
                "Pas de clé OpenAI : les questions 'cloud' sont traitées en local.", icon="⚠️"
            )

    with st.container(border=True):
        st.markdown("**🔀 Dernière requête — routeur**")
        if st.session_state.last_routing:
            r = st.session_state.last_routing
            col_model, col_cost = st.columns(2)
            col_model.metric("Modèle", "☁️ Cloud" if r["is_cloud"] else "💻 Local")
            col_cost.metric("Coût estimé", f"${r['estimated_cost_usd']:.5f}")
            method = "🤖 ML" if str(r.get("method", "")).startswith("ml") else "📏 Heuristique"
            st.caption(f"**{r['model_name']}** · complexité : *{r['complexity']}* · {method}")
            st.caption(f"💡 {r['reasoning']}")
        else:
            st.info("Pose une question pour voir le routage ici.", icon="👋")

    with st.expander("📥 Ajouter un document", expanded=False):
        from rag10k.ingestion.live import ingest_company_from_sec, ingest_uploaded_file

        st.markdown("**Depuis SEC EDGAR** (par ticker)")
        new_ticker = st.text_input(
            "Ticker", placeholder="ex : JPM, NFLX...", label_visibility="collapsed"
        )
        if st.button(
            "⬇️ Télécharger le dernier 10-K", use_container_width=True, disabled=not new_ticker
        ):
            with st.spinner(f"Téléchargement et traitement de {new_ticker.upper()}..."):
                try:
                    result = ingest_company_from_sec(new_ticker, pipeline.retriever)
                    if result.get("skipped"):
                        st.info(f"{result['ticker']} est déjà dans la base.", icon="ℹ️")
                    else:
                        st.success(
                            f"{result['ticker']} ajouté ({result['n_chunks']} chunks).", icon="✅"
                        )
                except Exception as e:
                    st.error(f"Échec : {e}")

        st.divider()
        st.markdown("**Depuis un fichier local**")
        uploaded_file = st.file_uploader(
            "Fichier (HTML, TXT ; PDF, DOCX avec l'extra docs)",
            type=["pdf", "html", "htm", "docx", "txt"],
        )
        upload_ticker = st.text_input("Ticker à associer", placeholder="ex : GOOGL")
        if st.button(
            "📤 Ajouter à la base",
            use_container_width=True,
            disabled=not (uploaded_file and upload_ticker),
        ):
            with st.spinner("Traitement du fichier..."):
                try:
                    result = ingest_uploaded_file(
                        uploaded_file.getvalue(),
                        uploaded_file.name,
                        upload_ticker,
                        pipeline.retriever,
                    )
                    st.success(
                        f"{result['filename']} ajouté sous '{result['ticker']}' "
                        f"({result['n_chunks']} chunks).",
                        icon="✅",
                    )
                except Exception as e:
                    st.error(f"Échec : {e}")

    if use_query_rewriting and st.session_state.last_rewritten_query:
        with st.expander("✏️ Question reformulée", expanded=False):
            st.code(st.session_state.last_rewritten_query, language=None)

    with st.expander("📚 Sources utilisées", expanded=False):
        if st.session_state.last_sources:
            for src in st.session_state.last_sources:
                icon = "📊" if src["type"] == "table" else "📄"
                st.markdown(f"{icon} **{src['ticker']}** — {src['section'][:45]}")
        else:
            st.caption("Les sources de la dernière réponse s'afficheront ici.")

    with st.expander("📈 Évaluation Ragas (à la demande)", expanded=False):
        st.caption("Ajoute plusieurs secondes (appel au LLM juge).")
        if st.button(
            "▶️ Évaluer la dernière réponse",
            use_container_width=True,
            disabled=st.session_state.last_qa_for_eval is None,
        ):
            with st.spinner("Évaluation Ragas en cours..."):
                qa = st.session_state.last_qa_for_eval
                st.session_state.last_ragas = run_quick_ragas_eval(
                    qa["question"], qa["answer"], qa["contexts"]
                )
        if st.session_state.last_ragas:
            col1, col2 = st.columns(2)
            col1.metric("Faithfulness", f"{st.session_state.last_ragas['faithfulness']:.2f}")
            col2.metric("Relevancy", f"{st.session_state.last_ragas['answer_relevancy']:.2f}")
            st.caption("⚠️ Juge : Llama 3 local, peu fiable sur les hallucinations chiffrées.")

# ============================== CHAT ==============================
st.title("📊 RAG sur les rapports annuels 10-K")
st.caption(
    "Questions sur les 10-K d'Apple, Microsoft, NVIDIA, Amazon, Tesla, Alphabet et Meta. "
    "Les questions simples vont au modèle local, les complexes au modèle cloud."
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Pose ta question sur les 10-K..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents et génération de la réponse..."):
            start = time.time()
            try:
                result = pipeline.answer(
                    question, force_local=force_local, rewrite=use_query_rewriting
                )
            except Exception as e:
                st.error(f"Erreur pendant la génération : {e}")
                st.stop()
            elapsed = time.time() - start
        st.markdown(result["answer"])
        st.caption(
            f"⏱️ {elapsed:.1f}s · {result['routing']['model_name']} · "
            f"coût estimé ${result['routing']['estimated_cost_usd']:.6f} · "
            f"{len(result['sources'])} source(s)"
        )

    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
    st.session_state.last_routing = result["routing"]
    st.session_state.last_sources = result["sources"]
    st.session_state.last_qa_for_eval = {
        "question": question,
        "answer": result["answer"],
        "contexts": result["contexts"],
    }
    st.session_state.last_ragas = None
    st.session_state.last_rewritten_query = result.get("rewritten_query")
    st.rerun()
