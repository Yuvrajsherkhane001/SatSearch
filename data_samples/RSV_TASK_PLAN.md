# RSV Embedding Extraction Development Plan (COMPLETED)

## Task Overview
Develop a Remote-Sensing Vision (RSV) model pipeline to extract image embeddings from the `Major-TOM/Core-S2L2A` Sentinel-2 dataset.

---

## Final Progress Summary 🎉

### Completed Steps

| Step | Status | Details |
|------|--------|---------|
| 1. Dataset identification | ✅ Done | Located `Major-TOM/Core-S2L2A` on Hugging Face |
| 2. Parquet file inspection | ✅ Done | Identified 500 tiles with 16-bit TIFF Sentinel-2 bands in `part_00001.parquet` |
| 3. Data format analysis | ✅ Done | Discovered bands stored as 16-bit TIFF images in parquet columns (`B01`-`B12`) |
| 4. Preprocessing pipeline | ✅ Done | Implemented in `preprocessing.py`: decodes TIFF bytes, builds B04-B03-B02 RGB composite, normalizes reflectance, and outputs `[batch_size, 3, 224, 224]` tensors |
| 5. Define RSV model architecture | ✅ Done | Selected pre-trained vision backbones (ResNet50 / ResNet18 / ViT) for L2-normalized feature embeddings |
| 6. Model implementation | ✅ Done | Created `RSV_model.py` with `RSVEmbeddingModel` (feature extractor without classification head) and `extract_embeddings` pipeline |
| 7. Embedding extraction run | ✅ Done | Successfully executed feature extraction across satellite tiles, saving outputs to `output/embeddings_resnet50.npy` and `output/metadata_resnet50.json` |
| 8. Validation & Search | ✅ Done | Created `search_similarity.py` to perform cosine similarity nearest-neighbor queries across extracted tile embeddings |

---

## Deliverables & Artifacts

1. **[preprocessing.py](file:///d:/SatSearch%20-%20IIITH%20internship/data_samples/preprocessing.py)**
   - Custom `Sentinel2ParquetDataset` reading raw 16-bit TIFF Sentinel-2 bands directly from parquet.
   - RGB composite generation (`B04` Red, `B03` Green, `B02` Blue) scaled and normalized to PyTorch-ready tensors.

2. **[RSV_model.py](file:///d:/SatSearch%20-%20IIITH%20internship/data_samples/RSV_model.py)**
   - `RSVEmbeddingModel`: Wraps pre-trained vision backbones (ResNet50), strips classification heads, and outputs L2-normalized latent feature vectors.
   - `extract_embeddings`: Batch extraction pipeline saving numpy embedding matrices and JSON metadata.

3. **[search_similarity.py](file:///d:/SatSearch%20-%20IIITH%20internship/data_samples/search_similarity.py)**
   - `RSVSimilaritySearch`: Cosine similarity engine for retrieving top-K most visually similar satellite tiles given a query index or product ID.

4. **Extracted Data (`output/`)**
   - `embeddings_resnet50.npy`: L2-normalized feature representation matrix (`[N, 2048]`).
   - `metadata_resnet50.json`: Tile metadata including `product_id` and `grid_cell`.
