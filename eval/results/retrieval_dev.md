# Retrieval — retrieval_dev

Split `dev` : 53 questions (39 chiffrées, 14 texte). hit@k : un chunk or dans les k premiers. Le pipeline passe les 5 premiers au LLM. pool : un chunk or parmi tous les candidats avant coupe. valeur@5 : le chiffre attendu apparaît dans le texte des 5 premiers.

## Toutes les questions

| Variante | hit@1 | hit@5 | hit@10 | MRR@10 | recall@10 | pool |
|---|---|---|---|---|---|---|
| Dense seul | 0.08 | 0.17 | 0.19 | 0.11 | 0.15 | 0.25 |
| BM25 seul | 0.13 | 0.32 | 0.36 | 0.20 | 0.29 | 0.43 |
| Hybride (dense + BM25, RRF) | 0.11 | 0.25 | 0.34 | 0.16 | 0.28 | 0.47 |
| + filtre entreprise | 0.11 | 0.23 | 0.43 | 0.18 | 0.36 | 0.68 |
| + reranker | 0.40 | 0.57 | 0.62 | 0.48 | 0.54 | 0.68 |
| + reformulation (pipeline d'origine) | 0.45 | 0.70 | 0.79 | 0.56 | 0.66 | 0.85 |
| Dense + filtre, préfixes E5 (origine) | 0.08 | 0.19 | 0.21 | 0.12 | 0.16 | 0.26 |
| Dense + filtre, instruction bge | 0.13 | 0.25 | 0.28 | 0.18 | 0.23 | 0.47 |
| Dense + filtre, sans préfixe | 0.11 | 0.26 | 0.34 | 0.17 | 0.25 | 0.53 |
| Pipeline, instruction bge | 0.42 | 0.70 | 0.79 | 0.54 | 0.66 | 0.85 |
| Pipeline, sans préfixe (corrigé) | 0.42 | 0.72 | 0.83 | 0.55 | 0.70 | 0.87 |
| Sans reformulation, 40+40 candidats, sans préfixe | 0.42 | 0.70 | 0.79 | 0.54 | 0.66 | 0.89 |
| Pipeline corrigé, 40+40 candidats | 0.42 | 0.70 | 0.85 | 0.55 | 0.70 | 0.96 |

## Questions chiffrées

| Variante | hit@1 | hit@5 | hit@10 | MRR@10 | recall@10 | pool | valeur@5 |
|---|---|---|---|---|---|---|---|
| Dense seul | 0.00 | 0.03 | 0.03 | 0.01 | 0.03 | 0.03 | 0.03 |
| BM25 seul | 0.03 | 0.15 | 0.21 | 0.07 | 0.13 | 0.31 | 0.15 |
| Hybride (dense + BM25, RRF) | 0.00 | 0.08 | 0.15 | 0.03 | 0.10 | 0.31 | 0.08 |
| + filtre entreprise | 0.00 | 0.05 | 0.26 | 0.04 | 0.18 | 0.56 | 0.05 |
| + reranker | 0.26 | 0.44 | 0.51 | 0.35 | 0.42 | 0.56 | 0.44 |
| + reformulation (pipeline d'origine) | 0.33 | 0.62 | 0.74 | 0.47 | 0.58 | 0.79 | 0.62 |
| Dense + filtre, préfixes E5 (origine) | 0.00 | 0.03 | 0.05 | 0.01 | 0.03 | 0.05 | 0.03 |
| Dense + filtre, instruction bge | 0.00 | 0.05 | 0.08 | 0.02 | 0.05 | 0.33 | 0.05 |
| Dense + filtre, sans préfixe | 0.00 | 0.05 | 0.15 | 0.03 | 0.08 | 0.41 | 0.05 |
| Pipeline, instruction bge | 0.33 | 0.62 | 0.74 | 0.47 | 0.59 | 0.79 | 0.62 |
| Pipeline, sans préfixe (corrigé) | 0.33 | 0.64 | 0.79 | 0.48 | 0.64 | 0.82 | 0.64 |
| Sans reformulation, 40+40 candidats, sans préfixe | 0.33 | 0.64 | 0.74 | 0.46 | 0.59 | 0.85 | 0.64 |
| Pipeline corrigé, 40+40 candidats | 0.33 | 0.67 | 0.82 | 0.48 | 0.65 | 0.95 | 0.67 |

## Questions texte

| Variante | hit@1 | hit@5 | hit@10 | MRR@10 | recall@10 | pool |
|---|---|---|---|---|---|---|
| Dense seul | 0.29 | 0.57 | 0.64 | 0.42 | 0.49 | 0.86 |
| BM25 seul | 0.43 | 0.79 | 0.79 | 0.58 | 0.71 | 0.79 |
| Hybride (dense + BM25, RRF) | 0.43 | 0.71 | 0.86 | 0.53 | 0.76 | 0.93 |
| + filtre entreprise | 0.43 | 0.71 | 0.93 | 0.56 | 0.89 | 1.00 |
| + reranker | 0.79 | 0.93 | 0.93 | 0.84 | 0.86 | 1.00 |
| + reformulation (pipeline d'origine) | 0.79 | 0.93 | 0.93 | 0.82 | 0.86 | 1.00 |
| Dense + filtre, préfixes E5 (origine) | 0.29 | 0.64 | 0.64 | 0.42 | 0.50 | 0.86 |
| Dense + filtre, instruction bge | 0.50 | 0.79 | 0.86 | 0.62 | 0.73 | 0.86 |
| Dense + filtre, sans préfixe | 0.43 | 0.86 | 0.86 | 0.57 | 0.73 | 0.86 |
| Pipeline, instruction bge | 0.64 | 0.93 | 0.93 | 0.74 | 0.86 | 1.00 |
| Pipeline, sans préfixe (corrigé) | 0.64 | 0.93 | 0.93 | 0.75 | 0.86 | 1.00 |
| Sans reformulation, 40+40 candidats, sans préfixe | 0.64 | 0.86 | 0.93 | 0.74 | 0.86 | 1.00 |
| Pipeline corrigé, 40+40 candidats | 0.64 | 0.79 | 0.93 | 0.72 | 0.86 | 1.00 |
