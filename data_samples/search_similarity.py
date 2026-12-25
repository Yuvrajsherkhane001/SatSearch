import os
import json
import numpy as np


class RSVSimilaritySearch:
    """
    Cosine similarity search engine for Remote-Sensing Vision (RSV) embeddings.
    Allows searching for top-K most visually similar satellite tiles using 
    L2-normalized embedding vectors.
    """
    def __init__(self, embeddings_path, metadata_path):
        print(f"Loading embeddings from: {embeddings_path}")
        self.embeddings = np.load(embeddings_path)  # Shape: [N, D]
        
        print(f"Loading metadata from: {metadata_path}")
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
            
        assert len(self.embeddings) == len(self.metadata), (
            f"Mismatch between embeddings ({len(self.embeddings)}) and metadata ({len(self.metadata)})"
        )
        print(f"Search engine ready with {len(self.embeddings)} tiles (Embedding Dim: {self.embeddings.shape[1]}).")

    def search_by_index(self, query_idx, top_k=5):
        """
        Finds the top-K most similar tiles to the tile at index `query_idx`.
        Because vectors are L2-normalized, cosine similarity = dot product.
        """
        if query_idx < 0 or query_idx >= len(self.embeddings):
            raise IndexError(f"Query index {query_idx} out of range (0..{len(self.embeddings)-1})")

        query_vec = self.embeddings[query_idx]  # Shape: [D]
        
        # Compute cosine similarity against all indexed tiles: dot product
        similarities = np.dot(self.embeddings, query_vec)  # Shape: [N]
        
        # Sort descending
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "rank": len(results) + 1,
                "index": int(idx),
                "similarity_score": float(similarities[idx]),
                "product_id": self.metadata[idx]["product_id"],
                "grid_cell": self.metadata[idx]["grid_cell"]
            })
            
        return results

    def search_by_product_id(self, product_id, top_k=5):
        """Finds top-K similar tiles using product_id."""
        query_idx = None
        for item in self.metadata:
            if item["product_id"] == product_id:
                query_idx = item["index"]
                break
                
        if query_idx is None:
            raise ValueError(f"Product ID '{product_id}' not found in index.")
            
        return self.search_by_index(query_idx, top_k=top_k)


def format_search_results(results):
    """Prints pretty search results."""
    query_item = results[0]
    print(f"\n=======================================================")
    print(f" Query Tile Index: {query_item['index']} | Score: {query_item['similarity_score']:.4f}")
    print(f" Product ID : {query_item['product_id']}")
    print(f" Grid Cell  : {query_item['grid_cell']}")
    print(f"=======================================================")
    print(f" Top-{len(results)-1} Most Similar Satellite Tiles:")
    print(f"-------------------------------------------------------")
    
    for res in results[1:]:
        print(f" Rank #{res['rank'] - 1} | Score: {res['similarity_score']:.4f} | Index: {res['index']}")
        print(f"   Grid Cell : {res['grid_cell']}")
        print(f"   Product ID: {res['product_id']}")
        print(f"-------------------------------------------------------")


if __name__ == "__main__":
    EMB_PATH = r"D:\SatSearch - IIITH internship\data_samples\output\embeddings_resnet50.npy"
    META_PATH = r"D:\SatSearch - IIITH internship\data_samples\output\metadata_resnet50.json"
    
    if not (os.path.exists(EMB_PATH) and os.path.exists(META_PATH)):
        print(f"[ERROR] Embedding or metadata file not found at:\n  {EMB_PATH}\n  {META_PATH}")
        print("Run RSV_model.py first to generate embeddings.")
    else:
        search_engine = RSVSimilaritySearch(EMB_PATH, META_PATH)
        
        # Test search with query index 0
        print("\nTesting Similarity Search for Query Index 0...")
        results = search_engine.search_by_index(query_idx=0, top_k=5)
        format_search_results(results)
