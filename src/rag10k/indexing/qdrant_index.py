"""Embeddings des chunks et indexation dans Qdrant.

L'identifiant de chaque point Qdrant est dérivé du `chunk_id` (UUID v5) :
réindexer remplace les points au lieu d'en créer de nouveaux. Les points dont
le chunk n'existe plus dans `all_chunks.jsonl` sont supprimés. Relancer
`rag10k index` donne donc toujours le même état.
"""

import uuid

from rag10k.config import Settings, get_settings
from rag10k.store import load_chunks

BATCH_SIZE = 32
_POINT_NAMESPACE = uuid.UUID("5b0f3c1e-6a43-4d55-9a3e-2f1c8f0e7a10")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


def passage_text(chunk: dict, settings: Settings) -> str:
    # Préfixe des documents (EMBEDDING_PASSAGE_PREFIX) ; celui des questions est
    # EMBEDDING_QUERY_PREFIX, ajouté au moment de la recherche.
    return settings.embedding_passage_prefix + chunk["content"]


def ensure_collection(client, settings: Settings, recreate: bool = False) -> None:
    from qdrant_client.models import Distance, VectorParams

    name = settings.qdrant_collection
    exists = client.collection_exists(name)
    if exists and recreate:
        client.delete_collection(name)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=settings.embedding_dim, distance=Distance.COSINE),
        )
        print(f"Collection '{name}' créée.")


def upsert_chunks(chunks: list[dict], embedding_model, client, settings: Settings) -> None:
    from qdrant_client.models import PointStruct

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        vectors = embedding_model.encode(
            [passage_text(c, settings) for c in batch], normalize_embeddings=True
        )
        points = [
            PointStruct(id=point_id(c["chunk_id"]), vector=v.tolist(), payload=c)
            for c, v in zip(batch, vectors, strict=True)
        ]
        client.upsert(collection_name=settings.qdrant_collection, points=points)
        print(f"  indexé {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")


def delete_stale_points(client, wanted_ids: set[str], settings: Settings) -> int:
    from qdrant_client.models import PointIdsList

    stale, offset = [], None
    while True:
        points, offset = client.scroll(
            settings.qdrant_collection,
            limit=1000,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        stale += [p.id for p in points if str(p.id) not in wanted_ids]
        if offset is None:
            break
    if stale:
        client.delete(settings.qdrant_collection, points_selector=PointIdsList(points=stale))
    return len(stale)


def index_all(settings: Settings | None = None, recreate: bool = False) -> None:
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    settings = settings or get_settings()
    chunks = load_chunks(settings.chunks_path)
    print(f"{len(chunks)} chunks uniques à indexer dans {settings.qdrant_url}.")

    client = QdrantClient(url=settings.qdrant_url)
    ensure_collection(client, settings, recreate=recreate)

    print(f"Chargement du modèle d'embeddings ({settings.embedding_model})...")
    model = SentenceTransformer(settings.embedding_model)
    upsert_chunks(chunks, model, client, settings)

    removed = delete_stale_points(client, {point_id(c["chunk_id"]) for c in chunks}, settings)
    count = client.count(settings.qdrant_collection, exact=True).count
    print(
        f"Collection '{settings.qdrant_collection}' : {count} points ({removed} obsolètes retirés)."
    )
