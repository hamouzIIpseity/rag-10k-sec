"""Données et entraînement du classifieur du routeur.

- `generate_dataset()` : demande au LLM local des questions "simples" (un fait,
  une entreprise) et "complexes" (comparaison, calcul, raisonnement).
- `train()` : TF-IDF + régression logistique, évalué sur 20 % des questions.
"""

import csv
import random

from rag10k.config import Settings, get_settings
from rag10k.generation.llm import ollama_chat

N_CALLS_PER_CLASS = 30
COMPANIES = ["Apple", "Microsoft", "NVIDIA", "Amazon", "Tesla", "Google", "Meta"]

SIMPLE_PROMPT = """Génère 10 questions simples et factuelles qu'un utilisateur \
pourrait poser sur le rapport financier (10-K) de {company}. Une question \
simple porte sur UN SEUL chiffre ou fait précis, sur CETTE SEULE entreprise \
({company}), sans comparaison ni calcul.

Exemples de style attendu (à ne PAS recopier, juste illustratifs) :
What was {company}'s revenue last year?
How many employees does {company} have?
What are {company}'s main business segments?

Varie le vocabulaire et l'angle des questions (revenus, effectifs, risques, \
segments, R&D, marges...). Réponds avec UNE question par ligne, sans \
numérotation, sans introduction ni conclusion, juste les 10 questions."""

COMPLEX_PROMPT = """Génère 10 questions complexes impliquant {company} et au \
moins une autre entreprise parmi : {other_companies}. Une question complexe \
nécessite une comparaison entre plusieurs entreprises, un calcul, une \
analyse de tendance sur plusieurs années, ou un raisonnement ("pourquoi",
"comment").

Exemples de style attendu (à ne PAS recopier, juste illustratifs) :
Compare {company}'s R&D spending to another tech company.
Why might {company}'s margins differ from its competitors?
What is {company}'s revenue growth rate compared to the industry?

Varie le vocabulaire et l'angle des questions. Réponds avec UNE question \
par ligne, sans numérotation, sans introduction ni conclusion, juste les \
10 questions."""


def _ask_questions(prompt: str, settings: Settings) -> list[str]:
    text = ollama_chat(
        [{"role": "user", "content": prompt}], options={"temperature": 0.9}, settings=settings
    )
    return [line.strip("-•*123456789. ").strip() for line in text.splitlines() if line.strip()]


def generate_dataset(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    rows = []
    for label in ("simple", "complex"):
        seen = set()
        for i in range(N_CALLS_PER_CLASS):
            company = COMPANIES[i % len(COMPANIES)]
            if label == "simple":
                prompt = SIMPLE_PROMPT.format(company=company)
            else:
                others = random.sample([c for c in COMPANIES if c != company], k=2)
                prompt = COMPLEX_PROMPT.format(company=company, other_companies=", ".join(others))
            print(f"[{label}] appel {i + 1}/{N_CALLS_PER_CLASS} ({company})...")
            try:
                questions = _ask_questions(prompt, settings)
            except Exception as error:
                print(f"  erreur : {error}")
                continue
            for q in questions:
                if len(q) > 10 and "?" in q and q.lower() not in seen:
                    seen.add(q.lower())
                    rows.append({"question": q, "label": label})

    path = settings.router_dataset_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} questions -> {path}")


def train(settings: Settings | None = None) -> None:
    import joblib
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    settings = settings or get_settings()
    df = pd.read_csv(settings.router_dataset_path)
    print(f"{len(df)} questions chargées ({df['label'].value_counts().to_dict()})")

    x_train, x_test, y_train, y_test = train_test_split(
        df["question"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2000, stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    print("\n--- Évaluation sur 20 % des questions ---")
    print(classification_report(y_test, y_pred))
    print("Matrice de confusion (lignes = vrai, colonnes = prédit, ordre simple/complex) :")
    print(confusion_matrix(y_test, y_pred, labels=["simple", "complex"]))

    settings.router_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, settings.router_model_path)
    print(f"\nModèle sauvegardé -> {settings.router_model_path}")
