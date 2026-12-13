# Réponses de bout en bout — answers_dev

Split `dev` : 39 questions chiffrées. Llama 3 8B (Ollama, température 0), 5 chunks de contexte. Juste : le premier montant de la réponse est la valeur XBRL, à l'arrondi affiché près.

| Système | Juste | Faux | Sans réponse | Chunk or dans le contexte | Juste si chunk or présent | Juste si absent |
|---|---|---|---|---|---|---|
| + reformulation (pipeline d'origine) | 67 % | 5 % | 28 % | 62 % | 96 % | 20 % |
| Pipeline, sans préfixe (corrigé) | 72 % | 5 % | 23 % | 64 % | 100 % | 21 % |
