"""
RAG (Retrieval-Augmented Generation) Tool
Uses ChromaDB as a local vector database mock for Pinecone/Weaviate.
Indexes the knowledge base FAQ and retrieves relevant passages.
"""
import os
import json
from typing import Type, List
from pathlib import Path

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class RAGQueryInput(BaseModel):
    query: str = Field(description="The customer query to search for in the knowledge base")
    n_results: int = Field(default=3, description="Number of relevant documents to retrieve")


class RAGKnowledgeBaseTool(BaseTool):
    name: str = "Knowledge Base RAG Search"
    description: str = (
        "Searches the company knowledge base using semantic similarity. "
        "Retrieves the most relevant FAQ entries and documentation for a given customer query. "
        "Use this to find accurate answers before drafting a response."
    )
    args_schema: Type[BaseModel] = RAGQueryInput
    _collection: object = None
    _initialized: bool = False

    def model_post_init(self, __context):
        self._setup_vector_db()

    def _setup_vector_db(self):
        """Initialize ChromaDB with the knowledge base documents."""
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            # Use persistent local storage
            db_path = Path(__file__).parent.parent.parent.parent.parent / "vector_db"
            db_path.mkdir(exist_ok=True)

            client = chromadb.PersistentClient(path=str(db_path))

            # Use default embedding function (all-MiniLM-L6-v2)
            ef = embedding_functions.DefaultEmbeddingFunction()

            # Get or create collection
            collection_name = "customer_support_kb"
            try:
                self._collection = client.get_collection(
                    name=collection_name,
                    embedding_function=ef
                )
            except Exception:
                self._collection = client.create_collection(
                    name=collection_name,
                    embedding_function=ef,
                    metadata={"hnsw:space": "cosine"}
                )
                self._seed_knowledge_base()

            self._initialized = True
        except Exception as e:
            print(f"[RAG] ChromaDB init failed: {e}. Using keyword fallback.")
            self._initialized = False

    def _seed_knowledge_base(self):
        """Load FAQ document into the vector database."""
        faq_path = Path(__file__).parent.parent.parent.parent.parent / "knowledge_base" / "faq.txt"

        if not faq_path.exists():
            print(f"[RAG] FAQ file not found at {faq_path}")
            return

        with open(faq_path, "r") as f:
            content = f.read()

        # Split into Q&A chunks
        chunks = []
        current_chunk = []
        for line in content.split("\n"):
            if line.startswith("Q:"):
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = [line]
            elif line.startswith("A:") or (current_chunk and line.strip()):
                current_chunk.append(line)
            elif current_chunk and not line.strip():
                if len(current_chunk) > 1:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = []

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        # Filter valid chunks
        valid_chunks = [c for c in chunks if len(c) > 30]

        if valid_chunks:
            self._collection.add(
                documents=valid_chunks,
                ids=[f"faq_{i}" for i in range(len(valid_chunks))]
            )
            print(f"[RAG] Seeded {len(valid_chunks)} FAQ entries into vector DB.")

    def _run(self, query: str, n_results: int = 3) -> str:
        if self._initialized and self._collection:
            return self._vector_search(query, n_results)
        else:
            return self._keyword_fallback(query, n_results)

    def _vector_search(self, query: str, n_results: int) -> str:
        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=min(n_results, 5)
            )
            docs = results.get("documents", [[]])[0]
            distances = results.get("distances", [[]])[0]

            retrieved = []
            for i, (doc, dist) in enumerate(zip(docs, distances)):
                similarity = round(1 - dist, 4)
                retrieved.append({
                    "rank": i + 1,
                    "content": doc,
                    "similarity_score": similarity,
                    "source": "knowledge_base/faq.txt"
                })

            has_answer = len(retrieved) > 0 and retrieved[0]["similarity_score"] > 0.5

            return json.dumps({
                "retrieved_documents": retrieved,
                "total_found": len(retrieved),
                "has_direct_answer": has_answer,
                "search_method": "vector_similarity",
                "confidence": "HIGH" if has_answer else "LOW"
            }, indent=2)

        except Exception as e:
            return self._keyword_fallback(query, n_results)

    def _keyword_fallback(self, query: str, n_results: int) -> str:
        """Simple keyword search fallback when ChromaDB is unavailable."""
        faq_path = Path(__file__).parent.parent.parent.parent.parent / "knowledge_base" / "faq.txt"

        if not faq_path.exists():
            return json.dumps({"error": "Knowledge base not found", "retrieved_documents": []})

        with open(faq_path, "r") as f:
            content = f.read()

        query_words = set(query.lower().split())
        sections = content.split("Q:")
        scored = []

        for section in sections[1:]:  # skip header
            lines = section.strip().split("\n")
            question = "Q: " + lines[0] if lines else ""
            answer = " ".join(lines[1:]) if len(lines) > 1 else ""
            full = (question + " " + answer).lower()
            score = sum(1 for w in query_words if w in full)
            if score > 0:
                scored.append((score, question + "\n" + answer))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:n_results]

        retrieved = [
            {"rank": i+1, "content": doc, "similarity_score": round(score/10, 2), "source": "faq.txt"}
            for i, (score, doc) in enumerate(top)
        ]

        return json.dumps({
            "retrieved_documents": retrieved,
            "total_found": len(retrieved),
            "has_direct_answer": len(retrieved) > 0,
            "search_method": "keyword_fallback",
            "confidence": "MEDIUM" if retrieved else "LOW"
        }, indent=2)
