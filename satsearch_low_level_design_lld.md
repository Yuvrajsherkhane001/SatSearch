# SatSearch — Low-Level Design (LLD)

**Scope:** 1-Month Sprint | 3-Member Team  
**Stack:** React + Leaflet | FastAPI | Qdrant + PostgreSQL/PostGIS | RemoteCLIP / Major TOM | Groq LLM

---

## 1. Scope & Targets
* **In Scope:** Plain-English search (LLM JSON parser), hybrid Qdrant vector + spatial/time retrieval, Rocchio 👍/👎 refinement (+ `must_not` exclusion + MMR diversity), and a 200-query benchmark.
* **Out of Scope:** Custom VLM training, user auth, live satellite downlinks.
* **Targets:** Single pilot region (e.g., Telangana), CRS `EPSG:4326`, `< 1.5s` search latency, `< 150ms` feedback latency.

---

## 2. Module Structure
```text
satsearch/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI app entrypoint & CORS/router registration
│   │   ├── core/
│   │   │   ├── config.py                # Env settings (Qdrant URL, Postgres DSN, LLM keys, model name)
│   │   │   └── logging.py               # Structured logging setup
│   │   ├── api/
│   │   │   └── routes/
│   │   │       ├── search.py            # POST /search
│   │   │       ├── feedback.py          # POST /feedback
│   │   │       └── tiles.py             # GET /tiles/{tile_id}
│   │   ├── schemas/
│   │   │   ├── search.py                # SearchRequest, ParsedQuery, SearchResponse
│   │   │   ├── feedback.py              # FeedbackRequest, FeedbackResponse
│   │   │   └── tile.py                  # TileMetadata, TileResult
│   │   ├── services/
│   │   │   ├── query_parser.py          # LLM plain-English → structured JSON filters
│   │   │   ├── encoder.py               # RemoteCLIP text/image encoder wrapper
│   │   │   ├── search_service.py        # Orchestrates hybrid search (Qdrant + PostGIS)
│   │   │   └── rerankers/
│   │   │       ├── base.py              # Abstract Base Class (ABC) for re-rankers
│   │   │       ├── rocchio.py           # Rocchio Vector Re-ranking + must_not exclusion
│   │   │       └── mmr.py               # Maximal Marginal Relevance (diversity re-ranking)
│   │   └── repositories/
│   │       ├── qdrant_repo.py           # Vector search, payload filters, retrieve by ID
│   │       └── postgres_repo.py         # PostGIS spatial joins, OSM tags, tile metadata
│   ├── tests/
│   │   ├── test_query_parser.py
│   │   ├── test_rocchio.py
│   │   └── test_search_api.py
│   ├── Dockerfile
│   └── requirements.txt
├── ingestion/
│   ├── download_majortom.py             # Fetch Major TOM Core-S2 / Sentinel-2 tiles
│   ├── tile_preprocess.py               # GDAL/Rasterio tiling, EPSG:4326 reprojection, cloud filter
│   ├── encode_tiles.py                  # Batch RemoteCLIP embedding generation
│   └── index_db.py                      # Upsert vectors to Qdrant & metadata to PostGIS
├── benchmark/
│   ├── queries_200.json                 # 200 ground-truth evaluation queries
│   ├── run_benchmark.py                 # Runs baseline vs. hybrid vs. Rocchio
│   └── report.py                        # Computes Precision@5, Precision@10, avg latency
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── SearchBar.jsx            # Plain-English query input + filter chips
│   │   │   ├── MapViewport.jsx          # Leaflet map with tile bounding-box overlays
│   │   │   └── TileCard.jsx             # Thumbnail preview + 👍/👎 feedback buttons
│   │   ├── api/
│   │   │   └── client.js                # Axios/fetch wrapper for FastAPI endpoints
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── docker-compose.yml                   # Qdrant + PostGIS + FastAPI
└── README.md
```

---

## 3. Core Classes & Ownership
| Class / Interface | Key Methods | Owner |
| :--- | :--- | :--- |
| `QueryParserService` | `parse(raw_query) -> ParsedQuery` | Member 2 |
| `TextEncoderService` | `encode(text) -> list[float]` | Member 1 / 2 |
| `RefinerStrategy` (ABC) | `refine(q_vec, pos_vecs, neg_vecs) -> list[float]` | Member 2 |
| `RocchioRefiner` | Implements `RefinerStrategy` $(\alpha, \beta, \gamma)$ | Member 2 |
| `MMRReRanker` | `rerank(q_vec, candidates, top_k, lambda_div)` | Member 2 |
| `SearchService` | `search(req)`, `apply_feedback(req)` | Member 2 |
| `QdrantRepository` | `search_hybrid(...)`, `get_vectors(ids)`, `upsert_batch(...)` | Member 1 |
| `PostgresRepository` | `get_tile(tile_id)`, `save_session(...)`, `log_feedback(...)` | Member 1 / 2 |

---

## 4. Storage Schema

### 4.1 Qdrant (`satsearch_tiles`)
* **Config:** `Cosine` distance, `HNSW` index, dim `512` (RemoteCLIP) or Major TOM dim.
* **Payload Indexes:** `year`, `region`, `near_river_m`, `near_road_m`.
```json
{
  "id": 10482,
  "vector": [0.0124, -0.0441, "..."],
  "payload": {
    "tile_id": "s2_1742_7835_2024",
    "lat": 17.4215, "lon": 78.3541,
    "bbox": [78.34, 17.41, 78.36, 17.43],
    "year": 2024, "region": "telangana",
    "near_river_m": 850, "near_road_m": 320,
    "image_url": "/static/tiles/s2_1742_7835_2024.png"
  }
}
```

### 4.2 PostgreSQL / PostGIS
```sql
CREATE TABLE tiles_metadata (
    tile_id VARCHAR(64) PRIMARY KEY,
    qdrant_point_id BIGINT UNIQUE NOT NULL,
    region VARCHAR(64) NOT NULL,
    captured_date DATE NOT NULL,
    cloud_cover_pct REAL,
    bbox GEOMETRY(Polygon, 4326) NOT NULL,
    osm_tags TEXT[] DEFAULT '{}',
    image_url TEXT NOT NULL
);

CREATE TABLE search_sessions (
    query_id UUID PRIMARY KEY,
    raw_query TEXT NOT NULL,
    parsed_json JSONB NOT NULL,
    query_vector REAL[] NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE feedback_logs (
    id SERIAL PRIMARY KEY,
    query_id UUID REFERENCES search_sessions(query_id) ON DELETE CASCADE,
    tile_id VARCHAR(64) REFERENCES tiles_metadata(tile_id),
    label SMALLINT CHECK (label IN (-1, 1)),
    round_num INT DEFAULT 1
);

CREATE TABLE benchmark_runs (
    run_id SERIAL PRIMARY KEY,
    mode VARCHAR(32) NOT NULL, -- 'baseline_vec' | 'hybrid' | 'hybrid_rocchio'
    precision_at_5 REAL, precision_at_10 REAL, avg_latency_ms REAL
);
```

---

## 5. API Contracts
| Endpoint | Request | Response (`200 OK`) |
| :--- | :--- | :--- |
| `POST /api/v1/search` | `{query, top_k, region, use_mmr}` | `{query_id, parsed, latency_ms, results[]}` |
| `POST /api/v1/feedback` | `{query_id, relevant_tile_ids[], irrelevant_tile_ids[], top_k}` | `{query_id, round, latency_ms, results[]}` |
| `GET /api/v1/tiles/{tile_id}` | Path param `tile_id` | Full `tiles_metadata` record |

**Errors:** `400` invalid schema, `404` missing `tile_id`/`query_id`, `502` LLM timeout.

---

## 6. Core Flow & Algorithm
1. **Search:** `POST /search` → `QueryParserService` (JSON filters) → `TextEncoderService` (vector) → `QdrantRepository.search_hybrid` (`top_k * 3`) → `MMRReRanker` → save session → return Top-K.
2. **Feedback (Rocchio):**
$$\vec{q}_{\text{new}} = \text{normalize}\!\left(\alpha \vec{q}_0 + \beta \frac{1}{|D_r|} \sum_{\vec{d}_j \in D_r} \vec{d}_j - \gamma \frac{1}{|D_{nr}|} \sum_{\vec{d}_k \in D_{nr}} \vec{d}_k\right)$$
   Defaults: $\alpha = 1.0, \beta = 0.75, \gamma = 0.30$. Re-query Qdrant with `must_not: irrelevant_tile_ids`.

---

## 7. Design Patterns & Guardrails
* **Repository Pattern:** Abstracts Qdrant/Postgres from services.
* **Strategy Pattern:** `RefinerStrategy` allows swapping Rocchio / Softmax-Rocchio / Linear SVM during benchmarking.
* **Fallbacks:** On LLM JSON failure/timeout, fall back to `visual_concept = raw_query` (no spatial filters) with `fallback_used: true`. Filter out tiles with `cloud_cover_pct > 25%` offline. Cap $\gamma \le 0.35$.

---

## 8. Verification Plan
* **Unit Tests:** `test_query_parser.py` (JSON parsing + fallback), `test_rocchio.py` (unit norm + directional shift).
* **200-Query Benchmark:** Compare `baseline_vec` vs. `hybrid` vs. `hybrid_rocchio` across `Visual-only (60)`, `Visual + Spatial (80)`, and `Visual + Temporal (60)` queries on `Precision@5`, `Precision@10`, and `avg_latency_ms`.