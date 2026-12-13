# RAG 10-K : questions sur les rapports annuels de la SEC

> **English abstract.** A retrieval-augmented QA system over the annual reports (10-K) of seven
> US tech companies. Retrieval is hybrid (dense vectors in Qdrant + BM25, fused with RRF, then a
> cross-encoder reranker) and a small classifier routes each question to a local or a cloud LLM.

**Résultats clés** (split test, [`eval/results/`](eval/results/)) :

- **Retrieval** : le bon chunk est dans les 5 premiers pour 73,5 % des 49
  questions (hit@5 0,735), contre 71,4 % pour le pipeline d'origine.
- **Réponses chiffrées** : le RAG avec Llama 3 8B en local donne le bon
  montant dans 63 % des 38 questions, 89 % quand le bon chunk est dans le
  contexte ; l'agent SQL sur les faits XBRL monte à 100 %.
- **Routage** : classifieur + heuristique, 72 % de décisions justes sur 40
  questions écrites à la main, pour 52 % du coût d'un « tout au cloud ».

On pose une question en langage naturel sur les rapports annuels d'Apple,
Microsoft, NVIDIA, Amazon, Tesla, Alphabet et Meta, et on obtient une réponse
qui cite ses sources. Tout tourne en local et gratuitement (Llama 3 via
Ollama) ; un modèle cloud n'est utilisé que pour les questions jugées
complexes, si une clé OpenAI est fournie.

**Point fort : [les itérations documentées](docs/JOURNAL.md)** — les bugs, les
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
    X[XBRL SEC] -->|facts-db| K[(DuckDB<br/>facts)]
    Q -->|option agent| T{Agent<br/>Llama 3}
    T -->|chiffre : SQL validé| K
    T -->|texte ou repli| G
    K --> S
    API[API FastAPI<br/>POST /ask] --> Q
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
6. **Routage et réponse.** Un classifieur (TF-IDF + régression logistique),
   complété par une heuristique par mots-clés, juge la question simple ou
   complexe. Simple : Llama 3 local. Complexe : le
   modèle cloud, ou Llama 3 avec une note si la clé manque ou si l'appel
   échoue. La réponse cite l'entreprise et la section de chaque information.

Les termes techniques sont expliqués dans le [glossaire](docs/GLOSSAIRE.md).

## Démarrage rapide

Prérequis : [uv](https://docs.astral.sh/uv/getting-started/installation/),
[Docker](https://docs.docker.com/get-docker/) et
[Ollama](https://ollama.com/download) avec le modèle Llama 3
(`ollama pull llama3`). Les chunks dédupliqués (`data/chunks/all_chunks.jsonl`)
et la base des faits XBRL (`data/facts.duckdb`) sont versionnés : pas besoin
de télécharger les 10-K pour commencer.

**Linux / macOS**

```bash
git clone https://github.com/hamouzIIpseity/Enterprise-Retrieval-Augmented-Generation-RAG-Search-Engine-AI-Agent.git llm-router-rag
cd llm-router-rag
uv sync
docker compose up -d              # Qdrant sur http://localhost:6333
uv run rag10k index               # embeddings des chunks versionnés
uv run rag10k train-router
uv run rag10k ask "What was Apple's total net sales in fiscal 2025?"
uv run rag10k ask --agent "What was Apple's net income in fiscal 2024?"
uv run rag10k app                 # interface sur http://localhost:8501
uv run rag10k api                 # ou l'API sur http://localhost:8000/docs
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/hamouzIIpseity/Enterprise-Retrieval-Augmented-Generation-RAG-Search-Engine-AI-Agent.git llm-router-rag
cd llm-router-rag
uv sync
docker compose up -d
uv run rag10k index
uv run rag10k train-router
uv run rag10k ask "What was Apple's total net sales in fiscal 2025?"
uv run rag10k ask --agent "What was Apple's net income in fiscal 2024?"
uv run rag10k app
uv run rag10k api
```

### Reconstruire depuis la SEC

Pour repartir des 10-K bruts (environ 30 Mo, non versionnés) ou passer à un
10-K plus récent. **Attention :** rechunker change des identifiants de
chunks, or `eval/text_questions.jsonl` et `eval/questions.jsonl` désignent
leurs chunks or par identifiant. Les chiffres publiés de l'évaluation ne
valent que pour les chunks versionnés.

```bash
cp .env.example .env              # puis renseigner SEC_USER_AGENT (Copy-Item sous PowerShell)
uv run rag10k download            # dernier 10-K de chaque entreprise
uv run rag10k parse
uv run rag10k chunk               # long : un appel à Llama 3 par tableau (--no-captions pour sauter)
uv run rag10k index
uv run rag10k facts-db            # faits XBRL du 10-K chunké, dans DuckDB
```

Un nouveau 10-K remplace dans les chunks le précédent de la même entreprise.

Chaque commande saute le travail déjà fait : on peut la relancer sans
risque. `uv run rag10k --help` liste toutes les commandes et leurs options
(`--force`, `--recreate`, `--local`...).

Tous les réglages (modèles, URL, top-k, taille des chunks) sont dans
[`src/rag10k/config.py`](src/rag10k/config.py) et se changent dans `.env`.
La clé OpenAI se met aussi dans `.env` (`OPENAI_API_KEY`) ; sans elle, tout
tourne en local. Pour ajouter des PDF ou DOCX depuis l'interface :
`uv sync --extra docs`.

## Résultats

Tous les chiffres ci-dessous viennent du split **test**, jamais utilisé pour
régler le pipeline. Fichiers sources : [`eval/results/retrieval_test.md`](eval/results/retrieval_test.md)
et [`eval/results/answers_test.md`](eval/results/answers_test.md) (les mêmes
tableaux sur dev sont à côté).

**Le jeu d'évaluation** ([`eval/questions.jsonl`](eval/questions.jsonl)) compte
102 questions en anglais : 53 en dev, 49 en test, réparties par entreprise et
par type.

- **77 questions chiffrées** (chiffre d'affaires, résultat net, R&D, BPA,
  trésorerie...). La bonne réponse vient des données XBRL que l'entreprise
  dépose avec son 10-K (API `companyfacts` de la SEC), pas d'un LLM. Les
  chunks qui contiennent la réponse sont ceux où la valeur apparaît, au
  format du 10-K ("416,161"), à côté du nom du poste. Aucune question n'a
  été retirée : chaque valeur a été retrouvée dans au moins un chunk.
- **25 questions texte** (segments, effectifs, risques, activité), écrites à
  la main. Chaque chunk qui contient la réponse a été relu.

**Retrieval, étage par étage** (49 questions de test ; hit@5 : la réponse est
dans les 5 chunks donnés au LLM). Aucun LLM juge : on compare aux chunks
attendus.

| Pipeline | hit@1 | hit@5 | hit@10 | MRR@10 | hit@5 chiffrées | hit@5 texte |
|---|---|---|---|---|---|---|
| Dense seul | 0.06 | 0.08 | 0.08 | 0.07 | 0.03 | 0.27 |
| BM25 seul | 0.14 | 0.18 | 0.31 | 0.17 | 0.08 | 0.55 |
| Hybride (dense + BM25, RRF) | 0.08 | 0.14 | 0.20 | 0.11 | 0.05 | 0.45 |
| + filtre entreprise | 0.06 | 0.12 | 0.22 | 0.10 | 0.03 | 0.45 |
| + reranker | 0.24 | 0.51 | 0.61 | 0.35 | 0.39 | 0.91 |
| + reformulation (pipeline d'origine) | 0.37 | 0.71 | 0.84 | 0.52 | 0.68 | 0.82 |
| + correction des préfixes d'embedding | 0.39 | 0.73 | 0.86 | 0.53 | 0.71 | 0.82 |

**Réponses de bout en bout** (38 questions chiffrées de test, Llama 3 8B en
local). Une réponse est juste si son montant est la valeur XBRL, à
l'arrondi près ("$416.2 billion" pour 416 161 M$ compte juste).

| Pipeline | Juste | Faux | Sans réponse | Bon chunk dans le contexte | Juste si bon chunk présent |
|---|---|---|---|---|---|
| D'origine | 61 % | 21 % | 18 % | 68 % | 88 % |
| Préfixes corrigés | 63 % | 18 % | 18 % | 71 % | 89 % |

Ce qu'on en retient :

- **Le retrieval est le goulot.** Quand le bon chunk est dans le contexte,
  Llama 3 donne le bon chiffre presque 9 fois sur 10. Quand il n'y est pas :
  0 % sur test, 21 % sur dev (3 sur 14), grâce à des passages de texte qui
  donnent le montant arrondi en milliards et ne sont pas marqués comme
  chunks or.
- **Le reranker et la reformulation font presque tout le travail.** La
  recherche dense seule ne trouve quasiment aucun chiffre (tableaux mal
  représentés par les embeddings). Le reranker fait passer hit@5 de 0.12 à
  0.51, la reformulation de 0.51 à 0.71.
- **La reformulation aide surtout en élargissant le pool de candidats.**
  Sans elle, mais avec 40 candidats dense + 40 BM25 au lieu de 20 + 20, on
  obtient le même hit@5 (0.71), sans appel au LLM.
- **Le bon chunk est souvent récupéré puis mal classé.** Il est parmi les
  candidats 94 % du temps, mais dans les 5 premiers 73 % du temps : le
  reranker classe mal les tableaux.

Limites de cette mesure :

- 49 questions de test : une question pèse 2 points. Les écarts de moins
  de 5 points ne sont pas significatifs.
- Certaines erreurs viennent d'une question ambiguë plutôt que du modèle.
  Sur les 7 réponses fausses du pipeline corrigé, 4 portent sur les rachats
  d'actions : le modèle cite un autre montant de rachat bien présent dans le
  10-K (tableau des capitaux propres ou commentaire de la direction), alors
  que l'XBRL retient le montant payé. Une autre donne le résultat net de
  Tesla avant intérêts minoritaires (7 153 M$ au lieu de 7 091 M$).
- La note automatique lit le premier montant de la réponse, ou celui de sa
  phrase de conclusion. Elle a été vérifiée à la main sur toutes les
  réponses fausses.
- Les questions texte ne sont pas notées de bout en bout : il faudrait un
  juge fiable, ce que Llama 3 n'est pas (voir le [journal](docs/JOURNAL.md)).

### Agent : SQL pour les chiffres, RAG pour le texte

`uv run rag10k ask --agent "..."` : Llama 3 choisit entre deux outils. Pour
un chiffre, il écrit une requête SQL sur une table DuckDB des faits XBRL du
10-K (`uv run rag10k facts-db` la construit) ; pour le reste, le RAG. La
requête est validée par le parseur de DuckDB (un seul SELECT sur `facts`,
sans fonction de table ; lecture seule, mémoire limitée, 20 lignes max) ; si elle
échoue ou ne renvoie rien, l'agent passe au RAG. Fichiers :
[`eval/results/agent_test.md`](eval/results/agent_test.md) et
[`agent_dev.md`](eval/results/agent_dev.md).

| Système (38 questions chiffrées de test) | Juste | Faux | Sans réponse |
|---|---|---|---|
| RAG (préfixes corrigés) | 63 % | 18 % | 18 % |
| Agent SQL + RAG | 100 % | 0 % | 0 % |

| Choix d'outil | Dev | Test |
|---|---|---|
| Question chiffrée → SQL | 100 % (39) | 100 % (38) |
| Question texte → RAG | 64 % (14) | 82 % (11) |
| Toutes | 91 % (53) | 96 % (49) |

À lire avec prudence :

- **La bonne réponse vient aussi de l'XBRL.** Le score de l'agent mesure
  surtout s'il trouve le bon concept et la bonne année, pas une vérité
  indépendante. Le prompt liste les principaux concepts XBRL, dont ceux du
  jeu d'éval. La comparaison avec les 63 % du RAG reste honnête : c'est la
  même question, posée à deux systèmes qui ont accès aux mêmes chiffres.
- Sur dev, 97 % : "profit" lu comme résultat opérationnel une fois, et deux
  replis sur le RAG (concept de capex absent), tous deux justes.
- Les questions texte mal aiguillées demandent un nombre absent de la table
  (effectifs, date de fin d'exercice). Le SQL ne trouve rien et le repli sur
  le RAG répond quand même.

### Routeur : 40 questions réalistes

Le classifieur obtenait 0.97 sur des questions générées par Llama 3. Sur
40 questions écrites à la main ([`eval/router_questions.jsonl`](eval/router_questions.jsonl) :
faits simples, comparaisons, tendances, "pourquoi"), voici chaque politique
([`eval/results/router.md`](eval/results/router.md)). Coût : tarif
GPT-4o-mini d'un prompt RAG moyen (1 894 tokens d'entrée, 74 de sortie),
soit 0,33 $ pour 1 000 questions tout au cloud.

| Politique | Exactitude | Complexes gardées en local | Simples envoyées au cloud | Coût vs tout cloud |
|---|---|---|---|---|
| Tout au cloud | 60 % | 0 | 16 | 100 % |
| Heuristique (mots-clés, 2+ entreprises) | 70 % | 11 | 1 | 35 % |
| Classifieur seul (ancien défaut) | 50 % | 17 | 3 | 25 % |
| **Classifieur + heuristique (défaut)** | **72 %** | **7** | 4 | 52 % |

- Le classifieur seul fait moins bien que "tout au cloud" : il garde en
  local 7 comparaisons sur 10. Il est maintenant complété par l'heuristique
  (complexe si l'un des deux le dit).
- L'écart avec l'heuristique seule est d'une question : le choix se fait sur
  les questions complexes gardées en local (7 contre 11), au prix d'un coût
  plus élevé.
- Les tendances sur plusieurs années restent mal reconnues par les trois.
- 40 questions écrites par l'auteur du code, qui connaissait la liste de
  mots-clés : un ordre de grandeur, pas une mesure fine.

Pour reproduire (Qdrant lancé ; Ollama n'est nécessaire que si le cache
`eval/cache/` ne couvre pas la question) :

```bash
uv run rag10k eval build                 # reconstruit eval/questions.jsonl (SEC_USER_AGENT requis)
uv run rag10k eval retrieval --split test
uv run rag10k eval answers --split test
uv run rag10k facts-db                   # table DuckDB des faits XBRL
uv run rag10k eval answers --split test --systems agent --name agent_test
uv run rag10k train-router               # le classifieur évalué ci-dessous
uv run rag10k eval router                # sans LLM
```

`eval build` et `facts-db` lisent les dates de dépôt dans les chunks
versionnés et s'arrêtent avec une erreur, sans rien réécrire, s'ils ne
trouvent aucun 10-K ou aucun fait XBRL.

## API

`uv run rag10k api` lance un service FastAPI sur http://localhost:8000
(documentation interactive sur `/docs`). `GET /health` vérifie qu'il répond ;
`POST /ask` renvoie la réponse, les sources, la décision du routeur et le coût
estimé. Options : `agent` (SQL sur les faits XBRL, RAG en repli) et
`local_only` (jamais de modèle cloud).

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What was Apple'"'"'s net income in fiscal 2024?", "agent": true}'
```

```powershell
$body = @{ question = "What was Apple's net income in fiscal 2024?"; agent = $true } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/ask -Method Post -ContentType 'application/json' -Body $body
```

## Intégration continue

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) lance, à chaque push :
ruff, les tests, puis `uv run rag10k eval gate`. Ce garde-fou n'appelle aucun
LLM et n'a besoin d'aucun secret :

- il indexe les chunks versionnés dans un Qdrant vide et mesure le retrieval
  du pipeline corrigé sur le split test, avec les reformulations en cache.
  **Seuil : hit@5 ≥ 0,70.** La valeur actuelle est 0,735 (36 questions sur
  49) : le seuil tolère une question perdue, pas deux ;
- il vérifie que chaque réponse publiée (`eval/results/*_test.json`) vient
  des caches de Llama 3 (`eval/cache/`), la renote contre la valeur XBRL et
  recalcule chaque tableau. Il ne rejoue pas le retrieval des réponses : une
  égalité de score entre deux chunks ne peut pas déclencher d'appel à Ollama.
  Publier de nouveaux chiffres demande toujours de relancer l'évaluation
  avec Ollama.

Le job installe torch en version CPU (`.github/scripts/install-cpu.sh`) :
le lockfile garde la version CUDA pour le poste local (`uv sync --locked`).
Seule la collection Qdrant du pipeline corrigé est indexée.

Durée mesurée en local, toutes les étapes du job (torch CPU, 24 cœurs, Qdrant
et cache Hugging Face vides) : 4 min 48 s, dont 4 min 37 s pour le garde-fou
(indexation comprise). Presque tout le temps va au reranker. Sur un runner
GitHub à 4 cœurs, il faut compter nettement plus : c'est une estimation, ce
workflow n'a encore jamais tourné sur GitHub.

## Limites connues

- La recherche dense classe mal les tableaux de chiffres. BM25 et les
  résumés de tableaux compensent en partie.
- Le reranker, entraîné surtout sur du texte, peut faire passer un paragraphe
  devant le tableau qui contient la réponse.
- Le vocabulaire varie selon l'entreprise ("net sales" chez Apple, "revenue"
  chez NVIDIA). La reformulation aide, sans tout résoudre.
- Le juge Ragas (Llama 3 local) détecte mal les hallucinations chiffrées.
  L'évaluation ci-dessus n'utilise donc aucun LLM juge.
- Le classifieur du routeur est entraîné sur des questions générées par
  Llama 3 : seul, il classe mal les vraies questions (50 %). L'heuristique
  le complète.
- Sans clé OpenAI, le coût affiché est une estimation, pas un coût réel.

Le détail de chaque limite, et comment elle a été trouvée, est dans le
[journal](docs/JOURNAL.md).

## Structure du projet

```
.
├── src/rag10k/
│   ├── cli.py              # commande `rag10k`
│   ├── api.py              # API FastAPI (`rag10k api`)
│   ├── config.py           # tous les réglages (lus depuis .env)
│   ├── companies.py        # détection des entreprises citées
│   ├── store.py            # lecture/écriture des chunks, sans doublons
│   ├── ingestion/          # téléchargement SEC, parsing, ajout depuis l'interface
│   ├── indexing/           # chunking, résumés de tableaux, indexation Qdrant
│   ├── retrieval/          # BM25, fusion RRF, recherche hybride + reranking
│   ├── routing/            # routeur local/cloud et son entraînement
│   ├── generation/         # appels LLM, pipeline de réponse, agent SQL + RAG
│   ├── evaluation/         # jeu d'éval (XBRL), ablation du retrieval, réponses, routeur
│   └── app/                # interface Streamlit
├── eval/                   # questions, cache des appels LLM, résultats
├── tests/                  # tests pytest (sans réseau, Ollama ni Qdrant)
├── data/                   # données (ignorées par git, sauf chunks, faits XBRL, alias, routeur)
├── docs/
│   ├── JOURNAL.md          # les itérations : bugs, hypothèses, corrections
│   └── GLOSSAIRE.md        # chaque terme technique expliqué
├── docker-compose.yml      # Qdrant
├── pyproject.toml          # dépendances (gérées par uv)
└── .env.example            # modèle de configuration
```

Lancer les tests : `uv run pytest`.
