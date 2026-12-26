# SatSearch - Satellite imagery search

# Remote-Sensing Vision (RSV) Embedding Pipeline

This project provides an end-to-end pipeline to extract high-dimensional embeddings from Sentinel-2 satellite imagery tiles. It processes 16-bit TIFF bands from parquet tiles, generates 2048-dimensional embeddings using a ResNet50 backbone, and indexes them into a Qdrant vector database for efficient similarity search.

## Features
- **Preprocessing**: Reads Sentinel-2 16-bit bands directly from parquet.
- **Embedding Extraction**: ResNet50 backbone (L2-normalized embeddings).
- **Vector Search**: Local Qdrant database integration for fast similarity lookups.

## Prerequisites
- Python 3.x
- `torch`, `torchvision`, `timm`, `pyarrow`, `numpy`, `pandas`, `qdrant-client`

## Setup & Quick Start

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd <repo-folder>
```

### 2. Download Source Data
The original dataset (~4.5 GB) is split into chunks to comply with GitHub file size limits.
1. Download `part_00001_chunk_01.parquet`, `part_00001_chunk_02.parquet`, and `part_00001_chunk_03.parquet` from the [GitHub Releases](<your-release-url>).
2. Place these files into your `data_samples/` directory.
3. Incase: If the user requires more data , they can get further more parquets from HuggingFace Major-TOM-Core-S2 database.
    Download steps : HuggingFace -> search for "Major-TOM/Core-S2L2A" -> Files and versions -> Images -> download the parquet files.

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Build the Pipeline
Run the following scripts in order to build your local environment:

1. **Extract Embeddings**:
   ```bash
   python data_samples/RSV_model.py
   ```
   *This generates `output/embeddings_resnet50.npy` and `output/metadata_resnet50.json`.*

2. **Index into Qdrant**:
   ```bash
   python data_samples/vector_db_qdrant.py
   ```
   *This initializes a local Qdrant database in `data_samples/qdrant_storage/` and ingests all embeddings.*

## File Structure
- `preprocessing.py`: Handles raw Sentinel-2 parquet tile reading.
- `RSV_model.py`: Model inference script.
- `vector_db_qdrant.py`: Qdrant ingestion and search logic.
- `search_similarity.py`: Utility for cosine similarity search.
- `qdrant_storage/`: (Generated) Local vector database.
- `output/`: (Generated) Embeddings and metadata.
## Task 3: Qdrant Vector Database Integration

### Implementation
- Local persistent Qdrant vector database.
- Storage of 500 satellite image embeddings with 2048 dimensions.
- Metadata storage including index, product ID, and grid cell.
- Batch insertion with 100 records per batch.
- Embedding and metadata validation.
- Cosine similarity-based retrieval.
- Portable file paths and non-destructive upsert operations.

### Execution

```bash
python data_samples/vector_db_qdrant.py
```

### Testing Results
- Total stored records: 500
- Database persistence: Passed
- Metadata retrieval: Passed
- Similarity search execution: Passed

### Observation
Among the 500 input embeddings, 191 are unique. Embedding quality requires further verification.