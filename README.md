# RAG 10-K : questions sur les rapports annuels de la SEC

> **English abstract.** A retrieval-augmented QA system over the annual reports (10-K) of seven
> US tech companies. Retrieval is hybrid (dense vectors in Qdrant + BM25, fused with RRF, then a
> cross-encoder reranker) and a small classifier routes each question to a local or a cloud LLM.

On pose une question en langage naturel sur les rapports annuels d'Apple,
Microsoft, NVIDIA, Amazon, Tesla, Alphabet et Meta, et on obtient une réponse
qui cite ses sources. Tout tourne en local et gratuitement (Llama 3 via
Ollama) ; un modèle cloud n'est utilisé que pour les questions jugées
complexes, si une clé OpenAI est fournie.

**Point fort : [14 itérations documentées](docs/JOURNAL.md)** — les bugs, les
fausses pistes et les corrections, dans l'ordre réel.

## Comment ça marche

```mermaid
flowchart LR
    A[SEC EDGAR<br/>10-K en HTML] -->|download| B[data/raw_pdfs]
    B -->|parse<br/>Unstructured| C[data/parsed]
    C -->|chunk<br/>+ résumés de tableaux| D[all_chunks.jsonl]
    D -->|index<br/>bge-small| E[(Qdrant)]
    D --> F[BM25]
    Q[Question] --> G{Filtre<br/>entreprise}
    G --> E & F
    E & F --> H[Fusion RRF]
    H --> I[Reranker<br/>cross-encoder]
    I --> R{Routeur}
    R -->|simple| L[Llama 3 local]
    R -->|complexe| O[Modèle cloud<br/>ou local en secours]
    L & O --> S[Réponse + sources]
```

1. **Téléchargement.** Le dernier 10-K de chaque entreprise est récupéré sur
   SEC EDGAR, en HTML. Une entreprise déjà téléchargée est sautée.
2. **Parsing.** Unstructured découpe le HTML en éléments typés (texte,
   tableau, titre). Les tableaux gardent leur HTML.
3. **Chunking.** Les sections sont repérées par les titres "Item 7." propres
   aux 10-K. Le texte est découpé en morceaux d'environ 1 000 caractères ;
   chaque tableau reste entier et reçoit un résumé en une phrase écrit par
   Llama 3. Un résumé qui contient un chiffre est rejeté, pour ne jamais
   injecter de valeur inventée dans la base.
4. **Indexation.** Chaque chunk est transformé en vecteur (bge-small, 384
   dimensions) et rangé dans Qdrant. Le même fichier de chunks alimente
   l'index BM25, construit en mémoire au démarrage.
5. **Recherche.** Si une seule entreprise est citée, la recherche se limite à
   ses documents. La question est aussi reformulée en mots-clés par Llama 3.
   La recherche dense et BM25 sont fusionnées par RRF, puis un cross-encoder
   reclasse les candidats.
6. **Routage et réponse.** Un classifieur (TF-IDF + régression logistique)
   juge la question simple ou complexe. Simple : Llama 3 local. Complexe : le
   modèle cloud, ou Llama 3 avec une note si la clé manque ou si l'appel
   échoue. La réponse cite l'entreprise et la section de chaque information.

Les termes techniques sont expliqués dans le [glossaire](docs/GLOSSAIRE.md).

## Démarrage rapide

Prérequis : [uv](https://docs.astral.sh/uv/getting-started/installation/),
[Docker](https://docs.docker.com/get-docker/) et
[Ollama](https://ollama.com/download) avec le modèle Llama 3
(`ollama pull llama3`). Les données (environ 30 Mo) ne sont pas dans le dépôt :
`download` les récupère.

**Linux / macOS**

```bash
git clone https://github.com/hamouzIIpseity/Enterprise-Retrieval-Augmented-Generation-RAG-Search-Engine-AI-Agent.git llm-router-rag
cd llm-router-rag
uv sync
cp .env.example .env              # puis renseigner SEC_USER_AGENT dans .env
docker compose up -d              # Qdrant sur http://localhost:6333
uv run rag10k download            # 10-K depuis SEC EDGAR
uv run rag10k parse
uv run rag10k chunk               # long : un appel à Llama 3 par tableau (--no-captions pour sauter)
uv run rag10k index
uv run rag10k train-router
uv run rag10k ask "What was Apple's total net sales in fiscal 2025?"
uv run rag10k app                 # interface sur http://localhost:8501
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/hamouzIIpseity/Enterprise-Retrieval-Augmented-Generation-RAG-Search-Engine-AI-Agent.git llm-router-rag
cd llm-router-rag
uv sync
Copy-Item .env.example .env       # puis renseigner SEC_USER_AGENT dans .env
docker compose up -d
uv run rag10k download
uv run rag10k parse
uv run rag10k chunk
uv run rag10k index
uv run rag10k train-router
uv run rag10k ask "What was Apple's total net sales in fiscal 2025?"
uv run rag10k app
```

Chaque commande saute le travail déjà fait : on peut la relancer sans
risque. `uv run rag10k --help` liste toutes les commandes et leurs options
(`--force`, `--recreate`, `--local`...).

Tous les réglages (modèles, URL, top-k, taille des chunks) sont dans
[`src/rag10k/config.py`](src/rag10k/config.py) et se changent dans `.env`.
La clé OpenAI se met aussi dans `.env` (`OPENAI_API_KEY`) ; sans elle, tout
tourne en local. Pour ajouter des PDF ou DOCX depuis l'interface :
`uv sync --extra docs`.

## Résultats

> **TODO (phase B).** Aucun chiffre pour l'instant. Un jeu d'évaluation vérifié
> et une ablation du retrieval (dense seul, BM25 seul, hybride, avec et sans
> reranker) viendront remplir cette section.

## Limites connues

- La recherche dense classe mal les tableaux de chiffres. BM25 et les
  résumés de tableaux compensent en partie.
- Le reranker, entraîné surtout sur du texte, peut faire passer un paragraphe
  devant le tableau qui contient la réponse.
- Le vocabulaire varie selon l'entreprise ("net sales" chez Apple, "revenue"
  chez NVIDIA). La reformulation aide, sans tout résoudre.
- Le juge Ragas (Llama 3 local) détecte mal les hallucinations chiffrées.
- Le classifieur du routeur est entraîné sur des questions générées par
  Llama 3, pas sur de vraies questions d'utilisateurs.
- Sans clé OpenAI, le coût affiché est une estimation, pas un coût réel.

Le détail de chaque limite, et comment elle a été trouvée, est dans le
[journal](docs/JOURNAL.md).

## Structure du projet

```
.
├── src/rag10k/
│   ├── cli.py              # commande `rag10k`
│   ├── config.py           # tous les réglages (lus depuis .env)
│   ├── companies.py        # détection des entreprises citées
│   ├── store.py            # lecture/écriture des chunks, sans doublons
│   ├── ingestion/          # téléchargement SEC, parsing, ajout depuis l'interface
│   ├── indexing/           # chunking, résumés de tableaux, indexation Qdrant
│   ├── retrieval/          # BM25, fusion RRF, recherche hybride + reranking
│   ├── routing/            # routeur local/cloud et son entraînement
│   ├── generation/         # appels LLM et pipeline de réponse
│   ├── evaluation/         # évaluation Ragas
│   └── app/                # interface Streamlit
├── tests/                  # tests pytest (sans réseau, Ollama ni Qdrant)
├── data/                   # données (ignorées par git, sauf alias et questions du routeur)
├── docs/
│   ├── JOURNAL.md          # 14 itérations : bugs, hypothèses, corrections
│   └── GLOSSAIRE.md        # chaque terme technique expliqué
├── docker-compose.yml      # Qdrant
├── pyproject.toml          # dépendances (gérées par uv)
└── .env.example            # modèle de configuration
```

Lancer les tests : `uv run pytest`.
