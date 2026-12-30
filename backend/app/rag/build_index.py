
import json
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "knowledge.json"

ARTIFACT_DIR = BASE_DIR / "artifacts"

INDEX_PATH = ARTIFACT_DIR / "vector.index"

METADATA_PATH = ARTIFACT_DIR / "knowledge_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def build_index():

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load knowledge base
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    if not documents:
        raise ValueError("Knowledge base is empty")

    texts = [
        document["text"]
        for document in documents
    ]

    # Load embedding model
    print("Loading Sentence Transformer...")

    model = SentenceTransformer(MODEL_NAME)

    # Generate embeddings
    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    # Create FAISS index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # Save index
    faiss.write_index(
        index,
        str(INDEX_PATH)
    )

    # Save metadata
    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            documents,
            file,
            indent=4
        )

    print("\nVector database created successfully!")

    print("Total documents:", index.ntotal)

    print("Embedding dimensions:", dimension)


if __name__ == "__main__":
    build_index()
