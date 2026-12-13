# Routeur — questions réalistes

40 questions écrites à la main (`eval/router_questions.jsonl`). Coût cloud d'une question : 1894 tokens d'entrée et 74 de sortie au tarif GPT-4o-mini, soit $0.000328.

| Politique | Exactitude | Complexes envoyées en local | Simples envoyées au cloud | Part cloud | Coût / 1000 questions | vs tout cloud |
|---|---|---|---|---|---|---|
| Tout en local | 40 % | 24 | 0 | 0 % | $0.000 | 0 % |
| Tout au cloud | 60 % | 0 | 16 | 100 % | $0.328 | 100 % |
| Heuristique (mots-clés, 2+ entreprises) | 70 % | 11 | 1 | 35 % | $0.115 | 35 % |
| Classifieur seul (TF-IDF + rég. logistique) | 50 % | 17 | 3 | 25 % | $0.082 | 25 % |
| Classifieur, complexe si l'heuristique le dit | 72 % | 7 | 4 | 52 % | $0.172 | 52 % |

Erreurs par type de question (complexes envoyées en local / simples au cloud) :

| Type | n | Heuristique (mots-clés, 2+ entreprises) | Classifieur seul (TF-IDF + rég. logistique) | Classifieur, complexe si l'heuristique le dit |
|---|---|---|---|---|
| comparison | 10 | 2 | 7 | 2 |
| single_fact | 16 | 1 | 3 | 4 |
| trend | 8 | 6 | 6 | 4 |
| why | 6 | 3 | 4 | 1 |
