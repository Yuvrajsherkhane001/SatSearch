# SatSearch - Satellite imagery search

# Remote-Sensing Vision (RSV) Embedding Pipeline

This project provides an end-to-end pipeline to extract high-dimensional embeddings from Sentinel-2 satellite imagery tiles (`Major-TOM/Core-S2L2A` dataset). It processes 16-bit multi-spectral TIFF bands or pre-rendered RGB thumbnails, generates 2048-dimensional embeddings using a ResNet50 backbone, and indexes them into a Qdrant vector database for fast similarity search.

---

## Key Features
- **Data Ingestion & Preprocessing**: Reads Sentinel-2 16-bit TIFF bands (B04 Red, B03 Green, B02 Blue) or streams pre-rendered RGB thumbnails directly from Hugging Face.
- **Deep Feature Extraction**: Pre-trained ResNet50 backbone yielding 2048-dimensional L2-normalized feature vectors.
- **Vector Search Engine**: Fast similarity search using cosine distance in a local persistent Qdrant database.
- **Deduplicated Streaming**: Capable of streaming up to 2,500 unique tiles directly from Hugging Face without storing massive dataset files locally.

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd SatSearch
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Project Structure & Core Modules

Below is an overview of all core scripts in `data_samples/` and their respective responsibilities:
Incase: If the user requires more data , they can get further more parquets from HuggingFace Major-TOM-Core-S2 database.
    Download steps : HuggingFace -> search for "Major-TOM/Core-S2L2A" -> Files and versions -> Images -> download the parquet files.


### 1. `data_samples/preprocessing.py`
Custom `Sentinel2ParquetDataset` PyTorch `Dataset` loader for local Parquet files.
- Reads 16-bit Sentinel-2 bands (`B04`, `B03`, `B02`) directly from raw Parquet files using `pyarrow`.
- Constructs an RGB composite, scales ground reflectance values to `[0, 255]`, resizes images to `224x224`, and applies standard ImageNet normalization.
- Supports using the pre-rendered `thumbnail` image for fast debugging.

### 2. `data_samples/RSV_model.py`
Defines the deep learning feature extraction architecture (`RSVEmbeddingModel`).
- Wraps pre-trained vision backbones (`resnet50`, `resnet18`, `vit_b_16`).
- Removes classification heads to output raw feature vectors (e.g., 2048 dimensions for ResNet50).
- Applies L2-normalization on embeddings so cosine similarity can be efficiently calculated via dot product.
- Extracts embeddings for local Parquet datasets and saves outputs (`.npy` matrix and `.json` metadata).

### 3. `data_samples/stream_extraction.py`
Streaming feature extraction script.
- Uses Hugging Face `datasets.load_dataset(..., streaming=True)` to stream tiles directly from `Major-TOM/Core-S2L2A`.
- Deduplicates tiles on-the-fly using `product_id` to ensure unique coverage.
- Extracts embeddings for **2,500 unique tiles** without downloading fullParquet files locally.
- Outputs `output/embeddings_resnet50_streamed.npy` and `output/metadata_resnet50_streamed.json`.

### 4. `data_samples/vector_db_qdrant.py`

Vector database management using Qdrant.

- Loads 2,500 streamed embeddings and their corresponding metadata.
- Validates embedding shape, metadata count, and numerical values.
- Initializes a persistent Qdrant collection (`satellite_tiles_resnet50`) using cosine distance.
- Inserts vectors and metadata in batches of 100.
- Supports similarity search and metadata retrieval.

**Validation and Testing Results**

| Parameter | Result |
|---|---|
| Total embeddings | 2,500 |
| Vector dimensions | 2,048 |
| Metadata records | 2,500 |
| Unique record IDs | 2,500 |
| Unique embedding vectors | 959 |
| Database persistence | Passed |
| Similarity search | Passed |
| Metadata retrieval | Passed |

**Observation:** Although all 2,500 record IDs are unique, only 959 embedding vectors are distinct. All records have been successfully indexed. Embedding duplication requires further investigation.

### 5. `data_samples/search_similarity.py`
Standalone similarity search engine.
- Loads `.npy` embeddings and `.json` metadata into memory.
- Performs exact cosine similarity search using NumPy dot products.
- Supports querying by tile index or `product_id` and formats Top-K visual matches.

---

## Workflow / How to Run

### Option A: Streaming Pipeline (Recommended)
Extract 2,500 unique tile embeddings directly via streaming and ingest into Qdrant:

1. **Stream & Extract Embeddings (2,500 unique tiles)**:
   ```bash
   python data_samples/stream_extraction.py
   ```
   *Generates `output/embeddings_resnet50_streamed.npy` and `output/metadata_resnet50_streamed.json`.*

2. **Ingest into Qdrant Vector DB**:
   ```bash
   python data_samples/vector_db_qdrant.py
   ```
   *Ingests all streamed vectors into `data_samples/qdrant_storage/`.*

---

### Option B: Local Parquet File Pipeline
If working with a local `.parquet` file:

1. **Verify Preprocessing**:
   ```bash
   python data_samples/preprocessing.py
   ```

2. **Extract Local Embeddings**:
   ```bash
   python data_samples/RSV_model.py
   ```

3. **Run Cosine Similarity Search directly**:
   ```bash
   python data_samples/search_similarity.py
   ```
