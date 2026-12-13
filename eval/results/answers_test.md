# Réponses de bout en bout — answers_test

Split `test` : 38 questions chiffrées. Llama 3 8B (Ollama, température 0), 5 chunks de contexte. Juste : le premier montant de la réponse est la valeur XBRL, à l'arrondi affiché près.

| Système | Juste | Faux | Sans réponse | Chunk or dans le contexte | Juste si chunk or présent | Juste si absent |
|---|---|---|---|---|---|---|
| + reformulation (pipeline d'origine) | 61 % | 21 % | 18 % | 68 % | 88 % | 0 % |
| Pipeline, sans préfixe (corrigé) | 63 % | 18 % | 18 % | 71 % | 89 % | 0 % |
