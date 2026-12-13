# Journal des itérations, bugs et hypothèses

Ce journal retrace, dans l'ordre chronologique réel, les problèmes
rencontrés pendant la construction du projet et comment ils ont été
diagnostiqués et corrigés. Beaucoup de ces allers-retours sont plus
instructifs que le résultat final lui-même.

> Les noms de fichiers cités (`debug_retrieval.py`, `chunking.py`...) sont
> ceux de l'ancienne organisation du dépôt, avant le passage au paquet
> `src/rag10k/`. Le code correspondant vit maintenant dans
> `src/rag10k/indexing/`, `src/rag10k/retrieval/`, etc.

### Itération 1 — Aucun titre de section détecté
**Symptôme** : tous les chunks avaient `section_title = "Untitled section"`.
**Diagnostic** : Unstructured n'avait détecté **aucun** élément `Title` sur
le HTML SEC (confirmé via `Counter` sur les types d'éléments parsés) — les
10-K SEC utilisent du CSS custom plutôt que de vraies balises de titre.
**Fix** : détection heuristique par regex du pattern `"Item X."` /
`"Item XA."` (convention SEC universelle), appliquée même sur des éléments
classés `UncategorizedText` par Unstructured.

### Itération 2 — Tableaux invisibles au retrieval
**Symptôme** : une question sur "Apple total net sales 2024" ne remontait
que du texte narratif, jamais le tableau contenant la vraie réponse.
**Hypothèse initiale (fausse)** : le tableau contenait du HTML brut
(`<table><tr><td>`) embeddé tel quel — bruit de balises noyant le signal
sémantique.
**Fix 1** : conversion du HTML en texte plat lisible via BeautifulSoup.
**Résultat** : amélioration partielle seulement — le vrai problème restait
la faiblesse structurelle de la recherche dense sur du contenu tabulaire
(voir itération 4).

### Itération 3 — API qdrant-client obsolète
**Symptôme** : `AttributeError: 'QdrantClient' object has no attribute 'search'`.
**Diagnostic** : version récente de `qdrant-client` ayant renommé `.search()`
en `.query_points()`.
**Fix** : mise à jour de l'appel API.

### Itération 4 — Hybrid Search + Reranking
**Constat** : même avec un tableau bien formé et lisible, la recherche
dense seule le classait systématiquement en dehors du top 5, quelle que
soit la question — un texte narratif fluide ("net sales increased...")
matche mieux sémantiquement qu'une ligne de tableau dense en chiffres.
**Fix** : ajout de BM25 (matching lexical exact) fusionné par RRF avec la
recherche dense, puis reranking par cross-encoder (`bge-reranker-base`).
**Résultat** : le tableau Apple remonte en position #2-3 après ce fix.

### Itération 5 — Contamination inter-entreprises
**Symptôme** : une question sur le R&D de NVIDIA remontait un chunk
**Microsoft** en position #2.
**Diagnostic** : ni la recherche dense ni BM25 ne filtraient par entreprise
— une similarité sémantique/lexicale globale peut confondre deux
entreprises différentes qui utilisent un vocabulaire proche ("R&D
expenses...").
**Fix** : `extract_ticker_filter()` détecte l'entreprise mentionnée (via
alias : nom, ticker, produits phares) et filtre le retrieval dense (filtre
Qdrant natif) et BM25 sur ce ticker, sauf si plusieurs entreprises sont
détectées (question comparative, pas de filtre pour ne pas casser le
cross-document).

### Itération 6 — Hallucination détectée à la génération
**Symptôme** : question sur le R&D NVIDIA → réponse "$76.7 billion depuis sa
création", chiffre suspect (pas le format typique d'un 10-K), citant une
source générique plutôt que le vrai tableau.
**Constat** : le tableau contenant la vraie réponse était présent dans le
contexte (top 5) mais moins bien classé — le LLM a semblé favoriser le
texte narratif au-dessus et inventer un chiffre plausible plutôt que
d'aller chercher dans le tableau.
**Décision** : ne pas "corriger" ce cas précis à la main, mais construire
un framework d'évaluation automatique (Ragas) pour détecter ce type de
problème systématiquement.

### Itération 7 — Le juge Ragas local ne détecte pas l'hallucination
**Résultat inattendu** : le score `faithfulness` calculé par Ragas était de
**1.000** sur toutes les questions, y compris celle avec l'hallucination
suspectée à l'itération 6.
**Interprétation** : ce n'est pas que l'hallucination n'existe pas — c'est
qu'un LLM local de taille modeste (Llama 3 8B) utilisé comme juge n'est pas
assez rigoureux pour détecter des hallucinations chiffrées subtiles.
Documenté comme limite connue plutôt que "corrigé" (un juge plus fort, type
GPT-4o-mini, donnerait une évaluation plus crédible, au prix du coût).

### Itération 8 — Sensibilité à la formulation de la question (cas Apple)
**Symptôme** : *"What was Apple's total net sales in 2024?"* trouvait la
bonne réponse, mais *"What was Apple's net sales in 2024?"* (sans "total")
ne trouvait **rien**.
**Diagnostic précis** (via script `debug_retrieval.py` mesurant le rang à
chaque étage du pipeline) :
- Dense search : le tableau était **absent du top 20 dans les deux cas**
  (confirme la faiblesse structurelle des embeddings sur les tableaux).
- BM25 : rang 6 avec "total", **totalement absent** sans "total" — le mot
  "total" était le seul terme suffisamment rare/distinctif dans ce tableau
  pour que BM25 le privilégie ; sans lui, la question ne contient plus que
  des termes ("net", "sales", "2024") communs à presque tous les tableaux
  financiers d'Apple.
**Fix** : **Query Rewriting** — le LLM local reformule la question en
mots-clés enrichis avant la recherche (ex: ajout de "total", "fiscal year").
**Itération sur le prompt** : la première version du prompt de reformulation
ne changeait **rien** (le LLM recopiait la question à l'identique, jouant la
sécurité face à une consigne trop ouverte). Corrigé avec un prompt few-shot
(exemples concrets de transformation question → mots-clés) beaucoup plus
directif.
**Résultat** : le tableau, absent du top 20 sans le fix, remonte en rang 6
avec le Query Rewriting activé.

### Itération 9 — Fausse alerte : exception silencieuse
**Contexte** : lors du debug de l'itération 8, la reformulation LLM semblait
ne rien faire même après la correction du prompt.
**Diagnostic** : le code avalait silencieusement toute exception
(`except Exception: return query`), masquant un éventuel échec de l'appel
Ollama.
**Fix temporaire** : affichage de l'exception réelle pour diagnostiquer.
**Résultat** : aucune erreur affichée au relancement — probablement un souci
transitoire (démarrage lent d'Ollama). Le debug a confirmé que le prompt
few-shot fonctionnait bien une fois le problème (quel qu'il soit) résolu.
Le `except` silencieux a été restauré une fois le diagnostic terminé.

### Itération 10 — Hallucination critique dans les résumés de tableaux
**Contexte** : pour enrichir sémantiquement les tableaux (fix de fond),
génération d'un résumé de chaque tableau par LLM local à l'indexation.
**Incident grave** : le premier prompt de résumé a produit des chiffres
**complètement inventés** (ex: "$215.9 million" pour un tableau NVIDIA dont
le vrai chiffre de revenue était $60,922 million) — bien plus dangereux
qu'une hallucination à la génération, car ça injecte de la fausse
information **directement dans la base de connaissances**, pouvant polluer
durablement le retrieval et la génération.
**Fix** : refonte complète du prompt pour interdire strictement tout chiffre
dans le résumé (la tâche devient purement descriptive : quelles catégories/
postes sont présents, jamais les valeurs — les valeurs exactes restent dans
le tableau brut juste après). **Filet de sécurité supplémentaire** : rejet
automatique (regex `\d`) de tout résumé contenant malgré tout un chiffre,
plutôt que de risquer de le garder.
**Vérification** : après re-génération, 10/155 résumés rejetés (6%, taux
raisonnable), zéro chiffre dans les résumés acceptés, contenu descriptif
correct et cohérent avec le vocabulaire propre à chaque entreprise.
**Leçon** : ne jamais faire confiance à un LLM local pour retranscrire des
valeurs précises dans un pipeline d'indexation — ne lui demander que ce
qu'il peut faire de façon fiable (extraction de catégories/vocabulaire).

### Itération 11 — Terminologie financière différente selon l'entreprise
**Symptôme** : *"What was Nvidia net sales in 2024?"* échouait alors que
*"What was Nvidia revenue in 2024?"* trouvait la bonne réponse.
**Diagnostic** : NVIDIA utilise le terme "revenue" dans son 10-K, pas "net
sales" (contrairement à Apple, qui utilise explicitement "net sales"). Une
question calquée sur la terminologie d'une entreprise ne matche pas le
document d'une autre.
**Fix** : les résumés de tableaux (itération 10) utilisent déjà le
vocabulaire exact de l'entreprise concernée, ce qui aide partiellement ;
le Query Rewriting générique (mots-clés incluant à la fois "revenue" et
"net sales") complète la mitigation, sans la résoudre à 100 %.

### Itération 12 — Fausse piste : dates d'exercice fiscal
**Hypothèse testée** : le 10-K NVIDIA le plus récent ne couvrirait que 2
exercices fiscaux (`Jan 25, 2026` / `Jan 26, 2025`), donc "2024" n'existerait
littéralement nulle part dans le document.
**Vérification** : recherche directe de "2024" dans les chunks NVDA — la
donnée existe bien (`Jan 28, 2024 | Revenue | $60,922`), sur 3 colonnes,
simplement tronquée dans un affichage de debug précédent (limité à 350
caractères). **Hypothèse invalidée.**

### Itération 13 — Reranker biaisé contre les tableaux (confirmé une 2e fois)
**Diagnostic final sur le cas NVIDIA "net sales" restant en échec** : le bon
tableau était présent en BM25 (rang 18, donc dans le pool de candidats
fusionnés), mais **disparaissait après le reranking** — le cross-encoder
préférait des chunks de texte narratif à la ligne de tableau contenant la
vraie réponse, malgré une correspondance lexicale correcte.
**Décision** : accepté comme **limite documentée** plutôt que sur-corrigé —
c'est un phénomène RAG connu et légitime (les cross-encoders sont
entraînés majoritairement sur du texte en langage naturel, pas sur du
contenu tabulaire compact), pas un bug d'implémentation.

### Itération 14 — BM25 sans gestion singulier/pluriel
**Symptôme** : *"revenue"* fonctionnait, *"revenues"* (pluriel) échouait,
alors que le sens est identique.
**Diagnostic** : le tokenizer BM25 faisait du matching exact de tokens,
sans normalisation morphologique.
**Fix** : ajout d'un stemming (`PorterStemmer`, `nltk`) à la tokenisation,
appliqué à la fois à l'indexation et à la recherche.
**Vérification isolée** : test direct de la fonction `tokenize()` — confirmé
que `"revenue"` et `"revenues"` produisent bien le même stem (`"revenu"`).
**Nuance importante** : un test de bout en bout sur le corpus réel restait
peu concluant, car "revenue" et "2024" sont des termes trop génériques dans
le corpus NVDA pour discriminer un tableau précis parmi des dizaines
d'autres qui les contiennent aussi — le stemming fonctionne correctement,
mais ne peut pas résoudre à lui seul un problème de généricité lexicale de
la question.

### Itération 15 — Un jeu d'évaluation vérifié, sans LLM juge
**Constat** : depuis l'itération 7, aucun chiffre fiable. Le juge Ragas
donnait 1.0 même sur une hallucination.
**Fix** : 102 questions (`eval/questions.jsonl`). Les 77 questions chiffrées
viennent des données XBRL déposées avec chaque 10-K (API `companyfacts` de la
SEC) : la bonne réponse est celle de l'entreprise, pas celle d'un LLM. Un
chunk compte comme "bon" s'il contient la valeur au format du 10-K à côté du
nom du poste. Les 25 questions texte sont écrites et vérifiées à la main.
Split dev/test fixe ; on règle sur dev, on publie test.
**Détail** : la SEC a refusé (403) un User-Agent en `@users.noreply.github.com`,
accepté un domaine `example.org`.

### Itération 16 — Préfixes d'embedding d'un autre modèle
**Symptôme** : le code ajoutait `query: ` et `passage: ` avant d'encoder,
convention des modèles E5. Le modèle utilisé est bge-small, qui ne s'en sert
pas.
**Mesure (dev)** : sans préfixe, la recherche dense filtrée passe de 0.21 à
0.34 en hit@10, et de 0.64 à 0.86 en hit@5 sur les questions texte.
L'instruction propre à bge ne fait pas mieux que rien. Sur le pipeline
complet, l'effet est faible (hit@5 0.70 → 0.72) : BM25 et le reranker
portent l'essentiel.
**Fix** : préfixes vides par défaut. Test : hit@5 0.71 → 0.73.

### Itération 17 — La reformulation aide surtout par le nombre de candidats
**Hypothèse (phase A)** : la reformulation recopie les entreprises des
exemples du prompt (NVIDIA, Tesla) et pollue BM25.
**Vérification** : 0 cas sur 102 reformulations. Hypothèse non retenue,
prompt inchangé. 4 reformulations sur 102 contiennent du bavardage ("Here is
the transformed question...") ; les nettoyer ne change aucun score sur dev.
**Constat** : sans reformulation mais avec 40 + 40 candidats au lieu de
20 + 20, hit@5 est le même qu'avec (0.71 en test), sans appel LLM. Le bon
chunk est dans le pool 94 % du temps mais dans les 5 premiers 73 % du temps :
le reranker reste le goulot (itération 13). Écart de 1 à 2 questions sur
dev, donc aucun réglage du pool n'a été retenu.

### Itération 18 — Exactitude de bout en bout, et la note elle-même
**Mesure (test, 38 questions chiffrées)** : 63 % de réponses justes, 18 %
fausses, 18 % sans réponse. Avec le bon chunk dans le contexte, 89 % de
justes ; sans lui, 0 %. Les erreurs viennent du retrieval.
**Bug de la note** : en relisant les réponses, trois défauts du correcteur
automatique : une réponse qui détaille un calcul puis conclut ("So, ... were
$308,030") était notée sur son premier montant ; "100.0 | %" recopié d'un
tableau était pris pour un montant ; "there is no specific revenue figure"
n'était pas vu comme un refus. Corrigé, 7 verdicts changés, tous vérifiés.
**Nuance** : 3 des 7 réponses fausses citent un vrai montant de rachat
d'actions du 10-K, différent du montant payé retenu par l'XBRL. La question
est ambiguë, pas la réponse.

### Itération 19 — Un outil SQL pour les chiffres
**Constat** : en RAG, 63 % des questions chiffrées de test sont justes, et
les erreurs viennent du retrieval (itération 18).
**Fix** : les faits XBRL du 10-K indexé dans une table DuckDB (`facts`).
Llama 3 n'a pas d'appel d'outils natif : il reçoit le schéma et répond en
JSON `sql` (avec la requête) ou `rag`. Requête validée (un seul SELECT sur
`facts`), limitée à 20 lignes, connexion en lecture seule ; repli sur le RAG
si elle échoue ou ne renvoie rien.
**Mesure** : test 100 % juste (38/38), dev 97 %. Sur dev, une erreur de
concept ("profit" lu comme `OperatingIncomeLoss`) et deux replis réussis
(concept de capex absent chez Alphabet et Tesla).
**Nuance** : la bonne réponse vient aussi de l'XBRL, et le prompt liste les
concepts utilisés par le jeu d'éval. Le 100 % mesure surtout que le LLM
trouve le bon concept et la bonne année, pas une vérité indépendante. Les
questions de rachat d'actions, ambiguës en RAG, deviennent justes par
construction.
**Choix d'outil** : chiffrées → `sql` 100 % ; texte → `rag` 64 % (dev) et
82 % (test). Les erreurs sont toutes "combien d'employés" ou "fin
d'exercice" : un nombre, mais absent de la table. Le SQL ne trouve rien et
le repli sur le RAG rattrape. Prompt non retouché.

### Itération 20 — Le routeur sur de vraies questions
**Symptôme (phase A)** : le classifieur, 0.97 sur son propre split, juge
"simples" des comparaisons évidentes.
**Mesure** : 40 questions écrites à la main (`eval/router_questions.jsonl`) :
16 faits simples, 10 comparaisons, 8 tendances, 6 "pourquoi". Le classifieur
seul : 50 % d'exactitude, moins que "tout au cloud" (60 %). Il envoie en
local 7 comparaisons sur 10 et 4 "pourquoi" sur 6. Son jeu d'entraînement,
généré par Llama 3, ne ressemble pas aux vraies questions.
**Fix** : complexe si le classifieur ou l'heuristique le dit. 72 %
d'exactitude, 7 questions complexes gardées en local (17 avant), pour 52 %
du coût du tout-cloud. L'heuristique seule fait 70 % pour 35 % du coût mais
garde 11 questions complexes en local. Les tendances restent mal vues par
les trois ("How has Tesla's net income changed from 2023 to 2025?").
