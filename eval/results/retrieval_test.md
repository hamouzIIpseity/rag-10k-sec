# Retrieval — retrieval_test

Split `test` : 49 questions (38 chiffrées, 11 texte). hit@k : un chunk or dans les k premiers. Le pipeline passe les 5 premiers au LLM. pool : un chunk or parmi tous les candidats avant coupe. valeur@5 : le chiffre attendu apparaît dans le texte des 5 premiers.

## Toutes les questions

| Variante | hit@1 | hit@5 | hit@10 | MRR@10 | recall@10 | pool |
|---|---|---|---|---|---|---|
| Dense seul | 0.06 | 0.08 | 0.08 | 0.07 | 0.05 | 0.10 |
| BM25 seul | 0.14 | 0.18 | 0.31 | 0.17 | 0.22 | 0.35 |
| Hybride (dense + BM25, RRF) | 0.08 | 0.14 | 0.20 | 0.11 | 0.16 | 0.35 |
| + filtre entreprise | 0.06 | 0.12 | 0.22 | 0.10 | 0.16 | 0.63 |
| + reranker | 0.24 | 0.51 | 0.61 | 0.35 | 0.52 | 0.63 |
| + reformulation (pipeline d'origine) | 0.37 | 0.71 | 0.84 | 0.52 | 0.73 | 0.90 |
| Dense + filtre, préfixes E5 (origine) | 0.06 | 0.08 | 0.08 | 0.07 | 0.05 | 0.14 |
| Dense + filtre, instruction bge | 0.12 | 0.16 | 0.24 | 0.15 | 0.19 | 0.41 |
| Dense + filtre, sans préfixe | 0.12 | 0.14 | 0.22 | 0.14 | 0.18 | 0.43 |
| Pipeline, instruction bge | 0.39 | 0.73 | 0.84 | 0.53 | 0.74 | 0.92 |
| Pipeline, sans préfixe (corrigé) | 0.39 | 0.73 | 0.86 | 0.53 | 0.76 | 0.94 |
| Sans reformulation, 40+40 candidats, sans préfixe | 0.35 | 0.71 | 0.82 | 0.49 | 0.68 | 0.94 |
| Pipeline corrigé, 40+40 candidats | 0.37 | 0.76 | 0.88 | 0.53 | 0.76 | 1.00 |

## Questions chiffrées

| Variante | hit@1 | hit@5 | hit@10 | MRR@10 | recall@10 | pool | valeur@5 |
|---|---|---|---|---|---|---|---|
| Dense seul | 0.00 | 0.03 | 0.03 | 0.01 | 0.01 | 0.03 | 0.03 |
| BM25 seul | 0.08 | 0.08 | 0.16 | 0.09 | 0.08 | 0.18 | 0.08 |
| Hybride (dense + BM25, RRF) | 0.03 | 0.05 | 0.08 | 0.04 | 0.04 | 0.18 | 0.05 |
| + filtre entreprise | 0.03 | 0.03 | 0.13 | 0.04 | 0.07 | 0.53 | 0.03 |
| + reranker | 0.13 | 0.39 | 0.50 | 0.24 | 0.40 | 0.53 | 0.39 |
| + reformulation (pipeline d'origine) | 0.32 | 0.68 | 0.79 | 0.47 | 0.67 | 0.87 | 0.68 |
| Dense + filtre, préfixes E5 (origine) | 0.00 | 0.03 | 0.03 | 0.01 | 0.01 | 0.05 | 0.03 |
| Dense + filtre, instruction bge | 0.00 | 0.03 | 0.11 | 0.02 | 0.05 | 0.29 | 0.03 |
| Dense + filtre, sans préfixe | 0.00 | 0.03 | 0.08 | 0.02 | 0.04 | 0.32 | 0.03 |
| Pipeline, instruction bge | 0.32 | 0.71 | 0.82 | 0.48 | 0.70 | 0.89 | 0.71 |
| Pipeline, sans préfixe (corrigé) | 0.32 | 0.71 | 0.82 | 0.48 | 0.70 | 0.92 | 0.71 |
| Sans reformulation, 40+40 candidats, sans préfixe | 0.29 | 0.68 | 0.79 | 0.44 | 0.64 | 0.92 | 0.68 |
| Pipeline corrigé, 40+40 candidats | 0.32 | 0.74 | 0.87 | 0.49 | 0.74 | 1.00 | 0.74 |

## Questions texte

| Variante | hit@1 | hit@5 | hit@10 | MRR@10 | recall@10 | pool |
|---|---|---|---|---|---|---|
| Dense seul | 0.27 | 0.27 | 0.27 | 0.27 | 0.18 | 0.36 |
| BM25 seul | 0.36 | 0.55 | 0.82 | 0.46 | 0.71 | 0.91 |
| Hybride (dense + BM25, RRF) | 0.27 | 0.45 | 0.64 | 0.34 | 0.58 | 0.91 |
| + filtre entreprise | 0.18 | 0.45 | 0.55 | 0.29 | 0.48 | 1.00 |
| + reranker | 0.64 | 0.91 | 1.00 | 0.75 | 0.92 | 1.00 |
| + reformulation (pipeline d'origine) | 0.55 | 0.82 | 1.00 | 0.68 | 0.95 | 1.00 |
| Dense + filtre, préfixes E5 (origine) | 0.27 | 0.27 | 0.27 | 0.27 | 0.18 | 0.45 |
| Dense + filtre, instruction bge | 0.55 | 0.64 | 0.73 | 0.58 | 0.67 | 0.82 |
| Dense + filtre, sans préfixe | 0.55 | 0.55 | 0.73 | 0.57 | 0.67 | 0.82 |
| Pipeline, instruction bge | 0.64 | 0.82 | 0.91 | 0.73 | 0.86 | 1.00 |
| Pipeline, sans préfixe (corrigé) | 0.64 | 0.82 | 1.00 | 0.73 | 0.95 | 1.00 |
| Sans reformulation, 40+40 candidats, sans préfixe | 0.55 | 0.82 | 0.91 | 0.66 | 0.83 | 1.00 |
| Pipeline corrigé, 40+40 candidats | 0.55 | 0.82 | 0.91 | 0.65 | 0.83 | 1.00 |
