import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.models as models
import numpy as np

# Import the dataset loader from preprocessing
from preprocessing import Sentinel2ParquetDataset


class RSVEmbeddingModel(nn.Module):
    """
    Remote-Sensing Vision (RSV) feature extractor wrapper around pre-trained backbones.
    Extracts high-dimensional latent representation vectors (embeddings)
    from normalized Sentinel-2 RGB image tensors.
    """
    def __init__(self, backbone_name="resnet50", pretrained=True):
        super().__init__()
        self.backbone_name = backbone_name.lower()
        
        print(f"Loading pre-trained vision model backbone: {self.backbone_name}...")
        if self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base_model = models.resnet50(weights=weights)
            # Remove final linear classification head; keep feature extractor up to avgpool
            self.backbone = nn.Sequential(*list(base_model.children())[:-1])
            self.embedding_dim = base_model.fc.in_features  # 2048
            
        elif self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base_model = models.resnet18(weights=weights)
            self.backbone = nn.Sequential(*list(base_model.children())[:-1])
            self.embedding_dim = base_model.fc.in_features  # 512
            
        elif self.backbone_name == "vit_b_16":
            weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
            base_model = models.vit_b_16(weights=weights)
            # ViT feature representation: heads replaced with Identity
            base_model.heads = nn.Identity()
            self.backbone = base_model
            self.embedding_dim = 768
            
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}. Choose 'resnet50', 'resnet18', or 'vit_b_16'.")
            
        self.eval()

    def forward(self, x):
        """
        Forward pass to extract normalized embeddings.
        Input: [batch_size, 3, 224, 224]
        Output: [batch_size, embedding_dim]
        """
        with torch.no_grad():
            features = self.backbone(x)
            # Flatten to [batch_size, embedding_dim]
            features = torch.flatten(features, 1)
            # L2-normalization for cosine distance / search indexing
            norm_features = nn.functional.normalize(features, p=2, dim=1)
            return norm_features


def extract_embeddings(
    parquet_path,
    output_dir,
    backbone_name="resnet50",
    batch_size=8,
    max_tiles=None,
    use_thumbnail=False,
    device="cpu"
):
    """
    Extracts embeddings for tiles in the parquet file and saves both the
    embedding array (.npy) and associated metadata (.json).
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Initialize dataset and dataloader
    dataset = Sentinel2ParquetDataset(parquet_path, use_thumbnail=use_thumbnail)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 2. Initialize model
    model = RSVEmbeddingModel(backbone_name=backbone_name, pretrained=True)
    model.to(device)
    model.eval()
    
    all_embeddings = []
    metadata_records = []
    
    total_processed = 0
    print(f"\nStarting embedding extraction on device: {device}...")
    
    with torch.no_grad():
        for batch_idx, (tensors, batch_meta) in enumerate(dataloader):
            tensors = tensors.to(device)
            embeddings = model(tensors)  # [batch_size, embedding_dim]
            
            all_embeddings.append(embeddings.cpu().numpy())
            
            # Record per-tile metadata
            curr_batch_size = len(batch_meta["product_id"])
            for i in range(curr_batch_size):
                metadata_records.append({
                    "index": int(batch_meta["index"][i]),
                    "product_id": str(batch_meta["product_id"][i]),
                    "grid_cell": str(batch_meta["grid_cell"][i])
                })
            
            total_processed += curr_batch_size
            print(f"Processed {total_processed}/{len(dataset)} tiles...")
            
            if max_tiles and total_processed >= max_tiles:
                print(f"Reached max limit of {max_tiles} tiles.")
                break
                
    # Stack all embeddings into a single numpy matrix [N, embedding_dim]
    embeddings_matrix = np.vstack(all_embeddings)
    
    # 3. Save outputs
    emb_filename = os.path.join(output_dir, f"embeddings_{backbone_name}.npy")
    meta_filename = os.path.join(output_dir, f"metadata_{backbone_name}.json")
    
    np.save(emb_filename, embeddings_matrix)
    with open(meta_filename, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2)
        
    print(f"\n[DONE] Successfully saved:")
    print(f" - Embeddings: {emb_filename} (Shape: {embeddings_matrix.shape})")
    print(f" - Metadata:   {meta_filename} ({len(metadata_records)} entries)")
    
    return embeddings_matrix, metadata_records


if __name__ == "__main__":
    PARQUET_FILE = r"D:\SatSearch - IIITH internship\data_samples\part_00001.parquet"
    OUTPUT_DIR = r"D:\SatSearch - IIITH internship\data_samples\output"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Extract ALL 500 tiles for RSV embedding database
    print("=" * 60)
    print("Extracting embeddings for ALL 500 tiles...")
    print("=" * 60)
    embeddings, meta = extract_embeddings(
        parquet_path=PARQUET_FILE,
        output_dir=OUTPUT_DIR,
        backbone_name="resnet50",
        batch_size=8,              # Faster batch size
        max_tiles=None,            # None = process all tiles (500)
        use_thumbnail=False,         # Use true 16-bit Sentinel-2 bands composite
        device=device
    )
    
    print("\n" + "=" * 60)
    print("FINAL VERIFICATION")
    print("=" * 60)
    print(f" - Matrix Shape: {embeddings.shape} (Expected: [500, 2048])")
    print(f" - Num Metadata Entries: {len(meta)}")
    print(f" - L2 Norm Check (Row 0): {np.linalg.norm(embeddings[0]):.4f} (Expected: 1.0000)")
    print("=" * 60)
