# Réponses de bout en bout — agent_dev

Split `dev` : 39 questions chiffrées. Llama 3 8B (Ollama, température 0), 5 chunks de contexte. Juste : le premier montant de la réponse est la valeur XBRL, à l'arrondi affiché près.

| Système | Juste | Faux | Sans réponse | Chunk or dans le contexte | Juste si chunk or présent | Juste si absent |
|---|---|---|---|---|---|---|
| Agent : SQL sur les faits XBRL, RAG en repli | 97 % | 3 % | 0 % | – | – | – |

Agent : 95 % des questions chiffrées répondues par SQL, juste dans 97 % de ces cas ; 2 repli(s) sur le RAG.

| Choix d'outil | Questions | Bon outil |
|---|---|---|
| Chiffrées (attendu : sql) | 39 | 100 % |
| Texte (attendu : rag) | 14 | 64 % |
| Toutes | 53 | 91 % |
