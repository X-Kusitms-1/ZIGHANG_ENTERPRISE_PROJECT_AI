import json, glob
from pathlib import Path
import numpy as np

OUT_DIR = Path("../clovaEmbedding/embedding/output")
INDEX_NAME = "ilhaeng-embeddings"

def main():
    npy_files = sorted(glob.glob(str(OUT_DIR / "*.npy")))
    if not npy_files:
        print("No .npy found in ./jobReasoning/output")
        return

    # 차원 추출
    sample = np.load(npy_files[0])
    if sample.ndim != 1:
        raise ValueError("Embedding must be 1-D vector")
    dim = int(sample.shape[0])
    print(f"Embedding dimension = {dim}")

    # 매핑 파일 생성
    mapping = {
        "settings": {"index": {"knn": True}},
        "mappings": {
            "properties": {
                "doc_id":   {"type": "keyword"},
                "jobReasoning": {
                    "type": "knn_vector",
                    "dimension": dim,
                    "method": {
                        "name": "hnsw",
                        "engine": "nmslib",
                        "space_type": "cosinesimil",
                        "parameters": {"ef_construction": 256, "m": 16}
                    }
                }
            }
        }
    }
    Path("opensearch_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    # Bulk NDJSON 생성
    with open("embeddings_bulk.ndjson", "w", encoding="utf-8") as f:
        for fp in npy_files:
            p = Path(fp)
            doc_id = p.stem  # '1000.npy' -> '1000'
            vec = np.load(fp).astype(float).tolist()

            f.write(json.dumps({"index": {"_index": INDEX_NAME, "_id": doc_id}}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"doc_id": doc_id, "jobReasoning": vec}, ensure_ascii=False) + "\n")

    print("Wrote: opensearch_mapping.json, embeddings_bulk.ndjson")

if __name__ == "__main__":
    main()
