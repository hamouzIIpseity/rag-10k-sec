# Réponses de bout en bout — agent_test

Split `test` : 38 questions chiffrées. Llama 3 8B (Ollama, température 0), 5 chunks de contexte. Juste : le premier montant de la réponse est la valeur XBRL, à l'arrondi affiché près.

| Système | Juste | Faux | Sans réponse | Chunk or dans le contexte | Juste si chunk or présent | Juste si absent |
|---|---|---|---|---|---|---|
| Agent : SQL sur les faits XBRL, RAG en repli | 100 % | 0 % | 0 % | – | – | – |

Agent : 100 % des questions chiffrées répondues par SQL, juste dans 100 % de ces cas ; 0 repli(s) sur le RAG.

| Choix d'outil | Questions | Bon outil |
|---|---|---|
| Chiffrées (attendu : sql) | 38 | 100 % |
| Texte (attendu : rag) | 11 | 82 % |
| Toutes | 49 | 96 % |
