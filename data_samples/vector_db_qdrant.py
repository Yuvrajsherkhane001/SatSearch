
import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models


BASE_DIR = Path(__file__).resolve().parent

EMBEDDINGS_PATH = BASE_DIR / "output" / "embeddings_resnet50_streamed.npy"
METADATA_PATH = BASE_DIR / "output" / "metadata_resnet50_streamed.json"
STORAGE_DIR = BASE_DIR / "qdrant_storage"

COLLECTION_NAME = "satellite_tiles_resnet50"
BATCH_SIZE = 100


def setup_qdrant_vector_db():

    # Load embeddings and metadata
    embeddings = np.load(EMBEDDINGS_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Validate data
    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("Invalid embeddings shape")

    if len(embeddings) != len(metadata):
        raise ValueError("Embeddings and metadata count mismatch")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values found")

    print("Data validation successful")
    print("Total embeddings:", len(embeddings))
    print("Vector dimensions:", embeddings.shape[1])

    # Initialize Qdrant
    client = QdrantClient(path=str(STORAGE_DIR))

    # Create collection if it does not exist
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=embeddings.shape[1],
                distance=models.Distance.COSINE
            )
        )

    # Insert embeddings and metadata in batches
    for start in range(0, len(embeddings), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(embeddings))

        points = [
            models.PointStruct(
                id=int(metadata[i]["index"]),
                vector=embeddings[i].tolist(),
                payload=metadata[i]
            )
            for i in range(start, end)
        ]

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        print(f"Inserted {end}/{len(embeddings)} records")

    count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count

    print("\nDatabase setup successful")
    print("Total stored records:", count)

    return client, embeddings


def search_qdrant(client, embeddings, query_idx=0, top_k=5):

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=embeddings[query_idx].tolist(),
        limit=top_k
    ).points

    print("\nTop Similar Satellite Tiles")
    print("-" * 50)

    for rank, result in enumerate(results, start=1):

        print(f"Rank: {rank}")
        print(f"Similarity: {result.score:.4f}")
        print("Product ID:", result.payload["product_id"])
        print("Grid Cell:", result.payload["grid_cell"])
        print("-" * 50)


if __name__ == "__main__":

    client, embeddings = setup_qdrant_vector_db()

    try:
        search_qdrant(client, embeddings)
    finally:
        client.close()
