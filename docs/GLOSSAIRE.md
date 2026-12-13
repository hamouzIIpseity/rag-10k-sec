# Glossaire

Chaque terme du projet, expliqué sans prérequis, avec la raison du choix
quand il y en a eu un.

## RAG (Retrieval-Augmented Generation)
Un LLM ne connaît que ce qu'il a vu pendant son entraînement. Il ne sait rien
des documents d'une entreprise précise et invente parfois une réponse
plausible quand il ne sait pas. Le RAG répond en deux temps :
1. **Retrieval** : on cherche les passages utiles dans une base de documents
   (ici, les 10-K).
2. **Generation** : on donne ces passages au LLM et on lui demande de
   répondre à partir d'eux, pas de sa mémoire.

C'est comme remettre à quelqu'un le rapport ouvert à la bonne page avant de
lui poser la question.

## 10-K
Le rapport annuel qu'une entreprise cotée aux États-Unis dépose auprès de la
SEC. Il suit un plan fixe ("Item 1. Business", "Item 7. Management's
Discussion...", "Item 8. Financial Statements"...). On le récupère en HTML
sur SEC EDGAR.

## Unstructured (parsing de documents)
**C'est quoi ?** Une bibliothèque qui découpe un document brut (HTML, PDF,
Word) en éléments typés : titre, paragraphe, tableau, liste.
**Pourquoi ?** Écrire son propre parseur avec BeautifulSoup seul reviendrait
à réinventer la détection de tableaux et de listes. LlamaParse est plus
précis sur les mises en page complexes mais payant au-delà d'un quota.
Unstructured est gratuit et local.

## BeautifulSoup (parsing HTML)
**C'est quoi ?** Une bibliothèque pour parcourir une page HTML comme un arbre
et en extraire le texte.
**Pourquoi ?** Elle sert à convertir le HTML des tableaux (`<table><tr><td>`)
en texte lisible. Embedder du HTML brut noie le sens sous les balises
(journal, itération 2). C'est déjà une dépendance d'Unstructured.

## Chunking (découpage en morceaux)
**C'est quoi ?** Découper un document en petits morceaux ("chunks") avant de
les indexer. Un LLM ne peut pas lire 200 pages à chaque question.
**Pourquoi par structure plutôt que par taille fixe ?** Couper tous les 500
caractères casse les tableaux et perd le titre de section. Ici, une section
donne un ou plusieurs chunks, et un tableau donne toujours un chunk entier.

## Embedding (plongement vectoriel) — BAAI/bge-small-en-v1.5
**C'est quoi ?** Une liste de nombres (un vecteur, 384 ici) qui représente le
sens d'un texte. Deux textes de sens proche ("chien", "chiot") ont des
vecteurs proches, même sans mot commun.
**Pourquoi ce modèle ?** `text-embedding-3-small` d'OpenAI est meilleur en
moyenne mais payant et dépend du réseau. `bge-small` est gratuit, tourne en
local et suffit pour ce projet.

## Base vectorielle — Qdrant
**C'est quoi ?** Une base qui stocke des vecteurs et retrouve vite les plus
proches d'un vecteur donné. Elle garde aussi des métadonnées (ticker,
section) pour filtrer.
**Pourquoi Qdrant ?** ChromaDB est plus simple mais filtre moins bien ;
pgvector a du sens si on a déjà Postgres. Qdrant filtre nativement par
métadonnée (utilisé pour le filtre par entreprise) et tourne en local avec
Docker.

## Recherche dense (sémantique)
On transforme la question en vecteur et on cherche les chunks dont le vecteur
est le plus proche. "Dense" parce que chaque nombre du vecteur porte un peu
de sens, par opposition à BM25 ("sparse").

## BM25 (recherche lexicale)
**C'est quoi ?** Un algorithme de recherche par mots-clés, antérieur à l'IA.
Il compte les mots communs entre la question et un document, en donnant plus
de poids aux mots rares.
**Pourquoi en plus des embeddings ?** Les embeddings comprennent le sens mais
ratent souvent un chiffre ou un terme exact noyé dans un tableau (journal,
itérations 4 et 8). BM25 est bon sur le matching exact : chiffres, jargon,
noms propres.

## Stemming — PorterStemmer
**C'est quoi ?** Ramener un mot à sa racine : "revenues" et "revenue"
deviennent "revenu".
**Pourquoi ?** BM25 compare des tokens exacts. Sans stemming, "revenue" et
"revenues" sont deux mots différents pour lui (journal, itération 14). Le
`PorterStemmer` de `nltk` est standard, léger, et ne demande aucun
téléchargement de données.

## Recherche hybride
La combinaison de la recherche dense et de BM25. Ni l'une ni l'autre ne
suffisait seule sur ce corpus mêlant texte et tableaux financiers (journal,
itération 4).

## Reciprocal Rank Fusion (RRF)
**C'est quoi ?** Une façon de fusionner plusieurs classements en un seul. Pour
chaque liste où un document apparaît, on ajoute `1 / (k + rang)`.
**Pourquoi pas une moyenne des scores ?** Un score cosinus (entre -1 et 1) et
un score BM25 (0 à 30 et plus) ne sont pas sur la même échelle. RRF ignore
les scores et ne garde que le rang. C'est la méthode standard.

## Reranking — cross-encoder BAAI/bge-reranker-base
**C'est quoi ?** Un second tri après la recherche. Un embedding encode la
question et le document séparément puis compare deux vecteurs. Un
cross-encoder lit la paire (question, document) ensemble et donne un score
de pertinence : plus lent, plus précis.
**Pourquoi seulement en deuxième passe ?** Il faudrait une paire par chunk à
chaque question. On ne l'applique donc qu'aux 20 à 40 meilleurs candidats.
Cohere Rerank (payant) a été écarté pour rester gratuit et local.

## Query rewriting (reformulation de la question)
**C'est quoi ?** Avant de chercher, le LLM local réécrit la question en
mots-clés proches du vocabulaire d'un 10-K ("total", "fiscal year"...). On
cherche avec la question d'origine et avec sa reformulation.
**Pourquoi ?** "What was Apple's net sales in 2024?" échouait juste parce que
le mot "total" manquait (journal, itération 8).

## Filtre par entreprise (ticker filter)
Une détection par mots-clés (nom, ticker, produits phares) de l'entreprise
citée. Si une seule entreprise est citée, la recherche est limitée à ses
documents : une question sur NVIDIA ne remonte pas un passage de Microsoft.
Si plusieurs sont citées, chacune est cherchée séparément.

## LLM Router (routeur de modèle)
**C'est quoi ?** Un composant qui choisit le modèle pour chaque question :
local et gratuit pour une question simple, cloud et payant pour une question
complexe.
**Comment ?** Un classifieur TF-IDF + régression logistique, entraîné sur des
questions générées par Llama 3 et étiquetées simple/complexe. Sans
classifieur, une heuristique par mots-clés prend le relais (mots comme
"compare" ou "why", nombre d'entreprises citées, longueur).

## Ollama / Llama 3 (LLM local)
**C'est quoi ?** Ollama fait tourner des LLM open source sur sa propre
machine. Llama 3 (8 milliards de paramètres) est le modèle utilisé.
**Pourquoi ?** Réponses, reformulations et résumés de tableaux tournent
gratuitement. Une API cloud serait plus fiable (journal, itérations 7 et 10)
mais coûterait à chaque appel.

## Hallucination
Un LLM produit une information plausible mais fausse, parce qu'il complète le
texte le plus probable au lieu de vérifier. Même avec le bon contexte, il
peut inventer un chiffre.

## Ragas et ses métriques
**C'est quoi ?** Un framework qui note un système RAG avec un LLM juge :
- **faithfulness** : la réponse s'appuie-t-elle sur le contexte fourni ?
- **answer relevancy** : la réponse répond-elle à la question ?
- **context precision** : quelle part des passages récupérés est utile ?
- **context recall** : le retrieval a-t-il ramené toute l'information utile ?

**Pourquoi Ragas ?** Très utilisé et simple à intégrer (TruLens est une
alternative). Le juge est Llama 3 local pour rester gratuit, au prix d'un
jugement peu fiable sur les cas subtils (journal, itération 7).

## Ground truth (réponse de référence)
Une réponse vérifiée à la main, nécessaire pour context precision et context
recall. Sans elle, on ne mesure que la cohérence interne, pas l'exactitude.

## Streamlit (interface)
**C'est quoi ?** Un framework pour construire une interface web en Python,
sans HTML ni JavaScript.
**Pourquoi ?** Plus souple que Gradio pour la mise en page (barre latérale,
colonnes) qui affiche les coulisses : routage, coût, sources, évaluation.

## Docker (pour Qdrant)
**C'est quoi ?** Un outil qui fait tourner un logiciel dans un conteneur
isolé et reproductible.
**Pourquoi ?** Qdrant fournit une image officielle prête à l'emploi :
`docker compose up -d` suffit.
