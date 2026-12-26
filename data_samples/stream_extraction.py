import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from datasets import load_dataset
from torchvision import transforms
from tqdm import tqdm

# Import the existing RSV model class
from RSV_model import RSVEmbeddingModel

def stream_and_extract_embeddings(
    output_dir,
    backbone_name="resnet50",
    max_tiles=2500,
    device="cpu"
):
    """
    Streams Sentinel-2 dataset tiles directly from Hugging Face via datasets.load_dataset,
    passes them through the RSV model, and saves embeddings and metadata.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Connecting to Hugging Face stream for 'Major-TOM/Core-S2L2A'...")
    ds = load_dataset(
        "Major-TOM/Core-S2L2A",
        split="train",
        streaming=True,
        columns=["thumbnail", "product_id", "grid_cell", "product_datetime"],
    )
    
    # Initialize Model
    model = RSVEmbeddingModel(backbone_name=backbone_name, pretrained=True)
    model.to(device)
    model.eval()
    
    # Standard image transform for pre-trained torchvision models (ResNet expects 224x224, ImageNet normalization)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    all_embeddings = []
    metadata_records = []
    
    print(f"\nStreaming and extracting up to {max_tiles} tiles on device: {device}...")
    
    with torch.no_grad():
        for i, sample in enumerate(tqdm(ds.take(max_tiles), total=max_tiles)):
            # 1. Load and convert thumbnail
            img = sample["thumbnail"].convert("RGB")
            
            # 2. Apply transforms and batch dimension [1, 3, 224, 224]
            tensor_img = transform(img).unsqueeze(0).to(device)
            
            # 3. Extract embedding
            embedding = model(tensor_img)  # [1, embedding_dim]
            all_embeddings.append(embedding.cpu().numpy())
            
            # 4. Collect metadata
            metadata_records.append({
                "index": i,
                "product_id": str(sample.get("product_id", "unknown")),
                "grid_cell": str(sample.get("grid_cell", "unknown")),
                "product_datetime": str(sample.get("product_datetime", "unknown"))
            })
            
    # Stack all embeddings into matrix [N, embedding_dim]
    embeddings_matrix = np.vstack(all_embeddings)
    
    # 5. Save outputs
    emb_filename = os.path.join(output_dir, f"embeddings_{backbone_name}_streamed.npy")
    meta_filename = os.path.join(output_dir, f"metadata_{backbone_name}_streamed.json")
    
    np.save(emb_filename, embeddings_matrix)
    with open(meta_filename, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2)
        
    print(f"\n[DONE] Successfully streamed and saved:")
    print(f" - Embeddings: {emb_filename} (Shape: {embeddings_matrix.shape})")
    print(f" - Metadata:   {meta_filename} ({len(metadata_records)} entries)")
    
    return embeddings_matrix, metadata_records


if __name__ == "__main__":
    OUTPUT_DIR = r"D:\SatSearch - IIITH internship\data_samples\output"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    embeddings, meta = stream_and_extract_embeddings(
        output_dir=OUTPUT_DIR,
        backbone_name="resnet50",
        max_tiles=2500,  # Adjust as needed (e.g. 500 or 5000)
        device=device
    )
    
    print("\n" + "=" * 60)
    print("STREAMING PIPELINE VERIFICATION")
    print("=" * 60)
    print(f" - Matrix Shape: {embeddings.shape}")
    print(f" - Num Metadata Entries: {len(meta)}")
    print(f" - L2 Norm Check (Row 0): {np.linalg.norm(embeddings[0]):.4f} (Expected: 1.0000)")
    print("=" * 60)
