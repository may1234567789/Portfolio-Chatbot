
import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parents[2]

INDEX_PATH = BASE_DIR / "artifacts" / "vector.index"
METADATA_PATH = BASE_DIR / "artifacts" / "knowledge_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class KnowledgeRetriever:

    def __init__(self):
        print("Loading RAG retriever...")

        self.model = SentenceTransformer(MODEL_NAME)

        self.index = faiss.read_index(str(INDEX_PATH))

        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            self.documents = json.load(file)

        print("Retriever loaded successfully!")

    def search(self, question, top_k=3):

        if not question or not question.strip():
            return []

        top_k = min(max(1, top_k), self.index.ntotal)

        # Convert question into embedding
        query_embedding = self.model.encode(
            [question],
            normalize_embeddings=True
        )

        # FAISS requires float32
        query_embedding = query_embedding.astype("float32")

        # Search similar documents
        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            results.append({
                "id": self.documents[idx]["id"],
                "category": self.documents[idx]["category"],
                "text": self.documents[idx]["text"],
                "score": float(score)
            })

        return results


if __name__ == "__main__":

    retriever = KnowledgeRetriever()

    while True:

        question = input("\nAsk something (type exit to quit): ")

        if question.lower() == "exit":
            break

        results = retriever.search(question)

        print("\nRelevant Knowledge:")

        for result in results:
            print("\nCategory:", result["category"])
            print("Score:", round(result["score"], 4))
            print("Text:", result["text"])
