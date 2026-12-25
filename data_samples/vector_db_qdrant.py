import os
import json
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models

def setup_qdrant_vector_db(
    embeddings_path,
    metadata_path,
    collection_name="satellite_tiles_resnet50",
    storage_dir="./qdrant_storage"
):
    """
    Ingests extracted RSV embeddings and metadata into a local Qdrant vector database.
    """
    print(f"Loading embeddings from: {embeddings_path}")
    embeddings = np.load(embeddings_path)  # Shape: [N, D]
    
    print(f"Loading metadata from: {metadata_path}")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
        
    num_vectors, dim = embeddings.shape
    print(f"Loaded {num_vectors} vectors with dimension {dim}.")
    
    # Initialize Qdrant client (Local persistent storage mode)
    os.makedirs(storage_dir, exist_ok=True)
    client = QdrantClient(path=storage_dir)
    
    # Recreate collection
    if client.collection_exists(collection_name):
        print(f"Deleting existing collection: {collection_name}")
        client.delete_collection(collection_name)
        
    print(f"Creating Qdrant collection: {collection_name} (Cosine Distance metric)...")
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=dim,
            distance=models.Distance.COSINE
        )
    )
    
    # Prepare points for batch insertion
    points = []
    for i in range(num_vectors):
        vector = embeddings[i].tolist()
        payload = {
            "index": metadata[i]["index"],
            "product_id": metadata[i]["product_id"],
            "grid_cell": metadata[i]["grid_cell"]
        }
        points.append(
            models.PointStruct(
                id=i,
                vector=vector,
                payload=payload
            )
        )
        
    print(f"Upserting {len(points)} vectors into Qdrant...")
    client.upsert(
        collection_name=collection_name,
        points=points
    )
    
    print(f"[DONE] Successfully stored embeddings in Qdrant vector database at '{storage_dir}'!")
    return client


def search_qdrant(client, embeddings_path, collection_name="satellite_tiles_resnet50", query_idx=0, top_k=5):
    """
    Performs similarity search using Qdrant.
    """
    embeddings = np.load(embeddings_path)
    query_vector = embeddings[query_idx].tolist()
    
    print(f"\nSearching Qdrant for top {top_k} similar tiles to index {query_idx}...")
    search_results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k
    ).points
    
    print(f"-------------------------------------------------------")
    for hit in search_results:
        print(f" Score: {hit.score:.4f} | Index: {hit.payload['index']}")
        print(f"   Grid Cell : {hit.payload['grid_cell']}")
        print(f"   Product ID: {hit.payload['product_id']}")
        print(f"-------------------------------------------------------")


if __name__ == "__main__":
    EMB_PATH = r"D:\SatSearch - IIITH internship\data_samples\output\embeddings_resnet50.npy"
    META_PATH = r"D:\SatSearch - IIITH internship\data_samples\output\metadata_resnet50.json"
    QDRANT_DIR = r"D:\SatSearch - IIITH internship\data_samples\qdrant_storage"
    
    if not (os.path.exists(EMB_PATH) and os.path.exists(META_PATH)):
        print(f"[ERROR] Embeddings not found. Please extract embeddings first.")
    else:
        client = setup_qdrant_vector_db(EMB_PATH, META_PATH, storage_dir=QDRANT_DIR)
        search_qdrant(client, EMB_PATH, query_idx=0, top_k=5)
